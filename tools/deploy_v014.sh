#!/usr/bin/env bash
# tools/deploy_v014.sh — atomic v014 cutover + systemd cgroup v2 规范化 + 失败自动回滚。
#
# 用法（远端执行，需 root）:
#   ssh -t pc@100.85.109.39 'sudo bash /home/pc/strata-qwen4/tools/deploy_v014.sh'
# 前置: tools/release_v014.sh 已产出 releases/v014-agentic387-m1-fix29（本脚本会校验其 MANIFEST.json）。
#
# 规范化内容（任务红线: 绝不对 user.slice/system.slice 设 AllowedCPUs=20,23）:
#   - strata-swift.service / strata-experiment.service: 经 drop-in 重置 ExecStart，去掉手工
#     `taskset -c 0-19`；绑核改由 qwen4.slice（AllowedCPUs=0-19 + CPUWeight=10000）与 unit
#     （AllowedCPUs=0-19 + CPUWeight=10000 + Nice=-5）统一管控；swift 的 --profile 指向
#     外置配置 /etc/strata/production.json（L1，全绝对路径断言）。
#   - 移除 strata-headless-sched.sh enter/leave 钩子（它们曾以 set-property --runtime 把
#     system.slice/user.slice 限到 20,23 —— 即 SSH 只剩两核的根因），并把两 slice 的运行时
#     掩码恢复为完整在线核集合（当前 0-23）。
#   - 断言 user.slice.d/system.slice.d 无静态 AllowedCPUs=20,23 残留。
#
# 流程: preflight → 备份(/var/lib/strata-prod/pre-v014-<ts>) → 配置 → drop-in → 钩子移除 →
#       掩码恢复 → daemon-reload → 停服 → ln -sfn（原子）→ 启服 → 校验（is-active、/health、
#       M1 7 项自证、学习专家 profile 加载）→ 任一步失败（stage>=2）自动调用 rollback_v013.sh。
set -uo pipefail

REL=v014-agentic387-m1-fix29
PREV=v013-agentic387-c1-vision
PROD_ROOT=/opt/strata/production
REPO=${REPO:-/home/pc/strata-qwen4}
LINK=$PROD_ROOT/current
REL_DIR=$PROD_ROOT/releases/$REL
PREV_DIR=$PROD_ROOT/releases/$PREV
CFG=/etc/strata/production.json
SERVICE=strata-swift.service
HEALTH=http://127.0.0.1:8080/health
TS=$(date +%Y%m%d-%H%M%S)
BK=/var/lib/strata-prod/pre-v014-$TS
STAGE=0

# M1 已封板开关与自证行（来源: c2-b2b3 实测；deploy_m1_prod.sh 同口径）
M1_SWITCHES=(STRATA_HC_SM86_FOLD STRATA_FUSE_ROUTE_DOORBELL STRATA_QSA_TOPK_FAST STRATA_QSA_RESOLVE_FAST STRATA_QSA_MERGE_FUSE STRATA_GDN_FUSE_STEP STRATA_GDN_PAIR_PROJ)
M1_SELFTEST=(
  "STRATA_HC_SM86_FOLD=1 active"
  "STRATA_FUSE_ROUTE_DOORBELL=1 active"
  "STRATA_QSA_TOPK_FAST=1"
  "STRATA_QSA_RESOLVE_FAST=1"
  "STRATA_QSA_MERGE_FUSE=1"
  "STRATA_GDN_FUSE_STEP=1 active"
  "STRATA_GDN_PAIR_PROJ=1 active"
)

log()  { echo "[deploy-v014] $*"; }
fail() {
  log "FAIL: $*"
  if [ "$STAGE" -ge 2 ]; then
    log "auto-rollback (stage=$STAGE) via tools/rollback_v013.sh --backup $BK ..."
    bash "$REPO/tools/rollback_v013.sh" --backup "$BK" || log "auto-rollback reported issues — inspect: journalctl -u $SERVICE -n 50"
  fi
  exit 1
}

# ---- 0. preflight -------------------------------------------------------------
[ "$(id -u)" = 0 ] || fail "must run as root (ssh -t ... 'sudo bash $0')"
[ -f "$REL_DIR/MANIFEST.json" ] || fail "release not packaged — run tools/release_v014.sh first: $REL_DIR"
[ -d "$PREV_DIR" ] || fail "previous release missing: $PREV_DIR"
command -v systemctl >/dev/null || fail "no systemctl"
CUR_TARGET=$(readlink -f "$LINK" 2>/dev/null || echo none)
if [ "$CUR_TARGET" = "$(readlink -f "$REL_DIR")" ]; then
  log "current already points at $REL — nothing to do (rollback first to redeploy)"
  exit 0
fi
systemctl cat "$SERVICE" >/dev/null 2>&1 || fail "unit $SERVICE not found"
# MANIFEST 校验: 二进制 sha256 与打包时一致
MAN_SHA=$(python3 -c "import json;print(json.load(open('$REL_DIR/MANIFEST.json'))['files']['build-cuda13-sm86/strata'])" 2>/dev/null) \
  || fail "MANIFEST.json unreadable"
ACT_SHA=$(sha256sum "$REL_DIR/build-cuda13-sm86/strata" | awk '{print $1}')
[ "$MAN_SHA" = "$ACT_SHA" ] || fail "strata sha256 mismatch vs MANIFEST (packaged=$MAN_SHA actual=$ACT_SHA)"
# 配置基线校验: L2 路径全部 v014-scoped 且绝对; L4 状态路径全部在 /var/lib/strata-prod 下
python3 - "$REL_DIR/data/run-production.json" "$REL" <<'PY' || fail "release config invalid"
import json, os, sys
cfg = json.load(open(sys.argv[1])); rel = sys.argv[2]
rel_paths = [cfg["exe"], cfg["cwd"], cfg["tokenizer"], cfg["data_dir"]] + [a for a in cfg["args"] if a.startswith("/")]
state_paths = [cfg["log"], cfg["expert_profile_save"], cfg["slot_save_path"]]
for p in rel_paths + state_paths:
    assert os.path.isabs(p), f"not absolute: {p}"
for p in rel_paths:
    assert f"releases/{rel}" in p, f"release path not v014-scoped: {p}"
for p in state_paths:
    assert p.startswith("/var/lib/strata-prod/"), f"state path not under /var/lib/strata-prod: {p}"
print("release config ok:", len(rel_paths), "release-scoped +", len(state_paths), "L4 state paths")
PY
# 拓扑提示（不阻断）: 期望 24 核 0-23（8P+16E）
ONLINE=$(cat /sys/devices/system/cpu/online 2>/dev/null || echo unknown)
log "preflight ok: rel_sha=${ACT_SHA:0:12}… current=$CUR_TARGET online=$ONLINE"

# ---- 1. backup everything we are about to touch --------------------------------
STAGE=1
log "backup -> $BK"
mkdir -p "$BK/etc-systemd" "$BK/etc" || fail "cannot create $BK"
for f in /etc/systemd/system/strata-swift.service \
         /etc/systemd/system/strata-experiment.service \
         /etc/systemd/system/strata-qwen4.service.d/90-gyro-aligned.conf \
         /etc/systemd/system/strata.service.d/zz-cpu-headless-sched.conf; do
  [ -f "$f" ] && cp -a "$f" "$BK/etc-systemd/$(echo "$f" | tr / _)"
done
[ -d /etc/systemd/system/qwen4.slice.d ] && cp -a /etc/systemd/system/qwen4.slice.d "$BK/etc-systemd/qwen4.slice.d"
[ -f "$CFG" ] && cp -a "$CFG" "$BK/etc/production.json"
readlink "$LINK" > "$BK/current.target" 2>/dev/null || true
systemctl show -p AllowedCPUs system.slice user.slice qwen4.slice > "$BK/slice-state.txt" 2>&1 || true

# ---- 2. L1 config: /etc/strata/production.json ---------------------------------
STAGE=2
log "writing $CFG (absolute-path + M1-env + state-path assertions)"
mkdir -p /etc/strata || fail "cannot create /etc/strata"
python3 - "$REL_DIR/data/run-production.json" "$CFG" "${M1_SWITCHES[@]}" <<'PY' || fail "config generation failed"
import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
switches = sys.argv[3:]
cfg = json.load(open(src))
env = cfg.get("env", {})
for sw in switches:
    assert env.get(sw) == "1", f"M1 switch missing/not-1 in release config: {sw}"
assert cfg["expert_profile_save"].startswith("/var/lib/strata-prod/"), "expert_profile_save must be /var/lib/strata-prod"
assert cfg["slot_save_path"].startswith("/var/lib/strata-prod/"), "slot_save_path must be /var/lib/strata-prod"
assert "agentic387-qwen4" in cfg["expert_profile_save"] and "agentic387-qwen4" in cfg["slot_save_path"], \
    "state paths must use model-level stable names (release-decoupled)"
paths = [cfg["exe"], cfg["cwd"], cfg["tokenizer"], cfg["data_dir"], cfg["log"],
         cfg["expert_profile_save"], cfg["slot_save_path"]] + [a for a in cfg["args"] if a.startswith("/")]
for p in paths:
    assert os.path.isabs(p), f"not absolute: {p}"
tmp = dst + ".new"
with open(tmp, "w") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
    f.write("\n")
os.replace(tmp, dst)
json.load(open(dst))  # re-read what we wrote
print("config ok:", len(env), "env keys,", len(paths), "absolute paths")
PY
chmod 0644 "$CFG"

# ---- 2b. 持久化状态继承（模型级稳定名；绝不删旧文件 = v013 回滚面） ----------------
# release 配置已指向稳定名（expert-profile-agentic387-qwen4.bin / sessions-agentic387-qwen4）；
# v013 用发版号名。若新路径不存在而 v013 旧文件存在 → cp -a 继承（保留 strata-prod 属主），
# 使 v014 续接已学习状态而非冷启动；旧文件原地不动，rollback_v013.sh 无缝可用。
mapfile -t OLD_PATHS < <(python3 -c '
import json
cfg = json.load(open("'"$PREV_DIR"'/data/run-production.json"))
print(cfg.get("expert_profile_save", ""))
print(cfg.get("slot_save_path", ""))
')
OLD_SAVE=${OLD_PATHS[0]:-}
OLD_SAVE_DIR=${OLD_PATHS[1]:-}
SAVE_NEW=$(python3 -c 'import json; print(json.load(open("'"$CFG"'"))["expert_profile_save"])')
SAVE_DIR_NEW=$(python3 -c 'import json; print(json.load(open("'"$CFG"'"))["slot_save_path"])')
if [ -n "$OLD_SAVE" ] && [ ! -e "$SAVE_NEW" ] && [ -e "$OLD_SAVE" ]; then
  cp -a "$OLD_SAVE" "$SAVE_NEW"
  chown --reference="$OLD_SAVE" "$SAVE_NEW"
  log "inherited expert profile: $OLD_SAVE -> $SAVE_NEW (owner $(stat -c '%U:%G' "$SAVE_NEW"))"
fi
if [ -n "$OLD_SAVE_DIR" ] && [ ! -e "$SAVE_DIR_NEW" ] && [ -d "$OLD_SAVE_DIR" ]; then
  cp -a "$OLD_SAVE_DIR" "$SAVE_DIR_NEW"
  chown -R --reference="$OLD_SAVE_DIR" "$SAVE_DIR_NEW"
  log "inherited session state: $OLD_SAVE_DIR -> $SAVE_DIR_NEW"
fi
if [ -e "$SAVE_NEW" ]; then log "expert profile state: $SAVE_NEW"; else log "no expert profile state yet (fresh start)"; fi

# ---- 3. systemd cgroup v2 规范化 ------------------------------------------------
log "systemd drop-ins (no taskset; qwen4.slice + unit own the cpuset)"
mkdir -p /etc/systemd/system/strata-swift.service.d \
         /etc/systemd/system/strata-experiment.service.d \
         /etc/systemd/system/qwen4.slice.d || fail "cannot create drop-in dirs"

cat > /etc/systemd/system/strata-swift.service.d/10-v014-cpuset.conf <<'UNIT'
# v014: 去掉手工 taskset —— 绑核由 qwen4.slice(AllowedCPUs=0-19) + 本 unit 统一管控 (cgroup v2)。
# ExecStart= 空值重置主 unit 的 ExecStart 列表, 随后是不带 taskset 的新命令; --profile 指向外置 L1 配置。
[Service]
ExecStart=
ExecStart=/opt/strata/production/current/terminal/.venv/bin/python /opt/strata/production/current/terminal/strata.py serve --profile /etc/strata/production.json --host 0.0.0.0 --port 8080 --offline
AllowedCPUs=0-19
CPUWeight=10000
Nice=-5
UNIT

cat > /etc/systemd/system/strata-experiment.service.d/10-v014-cpuset.conf <<'UNIT'
# v014: 去掉手工 taskset —— 继承 qwen4.slice 的 AllowedCPUs=0-19。
[Service]
ExecStart=
ExecStart=/opt/strata/production/current/terminal/.venv/bin/python -IBu /opt/strata/controller/engine_worker.py
UNIT

cat > /etc/systemd/system/qwen4.slice.d/10-cpuset.conf <<'UNIT'
# v014: 推理 slice 的正规绑核 —— 引擎核 0-19 (8P+E 前 12), 20-23 留给 OS/IRQ/构建。
[Slice]
AllowedCPUs=0-19
CPUWeight=10000
UNIT

# 移除 strata-headless-sched.sh enter/leave 钩子（20,23 限制的来源；文件已备份）
for f in /etc/systemd/system/strata-qwen4.service.d/90-gyro-aligned.conf \
         /etc/systemd/system/strata.service.d/zz-cpu-headless-sched.conf; do
  if [ -f "$f" ] && grep -q 'strata-headless-sched\.sh' "$f"; then
    sed -i.bak-v014 '/strata-headless-sched\.sh/d' "$f"
    log "sched hooks removed from $f (.bak-v014 kept)"
  fi
done

# 断言: user.slice/system.slice 无静态 20,23 掩码残留（红线）
if grep -rq 'AllowedCPUs.*20,23\|AllowedCPUs.*20-23' /etc/systemd/system/user.slice.d /etc/systemd/system/system.slice.d 2>/dev/null; then
  fail "static AllowedCPUs=20,23 found under user.slice.d/system.slice.d — red line violated; fix manually"
fi

# 恢复两 slice 的运行时掩码为完整在线核集合（当前 20,23 的 --runtime 限制即源于被移除的钩子）
FULL=$(cat /sys/devices/system/cpu/online)
log "restoring runtime masks: system.slice/user.slice AllowedCPUs=$FULL (never 20,23)"
systemctl set-property --runtime system.slice "AllowedCPUs=$FULL" || fail "set-property system.slice failed"
systemctl set-property --runtime user.slice "AllowedCPUs=$FULL" || fail "set-property user.slice failed"
systemctl daemon-reload || fail "daemon-reload failed"

# ---- 4. stop → atomic symlink switch → start ------------------------------------
log "stopping $SERVICE"
systemctl stop "$SERVICE" || fail "systemctl stop failed"

LOGON=$(python3 -c "import json;print(json.load(open('$CFG')).get('log') or '')" 2>/dev/null || true)
LOGSIZE_BEFORE=0
[ -n "$LOGON" ] && [ -f "$LOGON" ] && LOGSIZE_BEFORE=$(stat -c %s "$LOGON")

log "switching $LINK -> releases/$REL (atomic ln -sfn)"
ln -sfn "$REL_DIR" "$LINK" || fail "symlink switch failed"
[ "$(readlink -f "$LINK")" = "$(readlink -f "$REL_DIR")" ] || fail "symlink verification failed"

log "starting $SERVICE"
systemctl start "$SERVICE" || fail "systemctl start failed"

# ---- 5. verify ------------------------------------------------------------------
log "verifying: is-active + /health (up to 180 s)"
ok=0
for i in $(seq 1 60); do
  sleep 3
  if systemctl is-active --quiet "$SERVICE" && curl -sf "$HEALTH" >/dev/null 2>&1; then ok=1; break; fi
done
[ "$ok" = 1 ] || fail "service not healthy within 180 s (is-active=$(systemctl is-active "$SERVICE" 2>/dev/null))"
log "service active + /health OK after ~$((i * 3))s"

# cpuset 落地核验: 引擎进程应跑在 0-19, 且 user/system.slice 为全核
MAIN_PID=$(systemctl show -p MainPID --value "$SERVICE" 2>/dev/null || echo 0)
if [ "$MAIN_PID" != 0 ]; then
  ENGINE_CPUS=$(grep Cpus_allowed_list "/proc/$MAIN_PID/status" 2>/dev/null | awk '{print $2}')
  [ "$ENGINE_CPUS" = "0-19" ] && log "engine cpuset OK: $ENGINE_CPUS" || log "WARN: engine cpuset=$ENGINE_CPUS (expected 0-19)"
fi
SSH_CPUS=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')
log "deploy-shell cpuset: $SSH_CPUS (expect full $FULL)"

# M1 7 项自证 + 学习专家 profile 加载（journal + 重启后新增日志字节; PENDING 容忍, 同 deploy_m1 口径）
JOURNAL=$(journalctl -u "$SERVICE" --since "-10 min" --no-pager 2>/dev/null || true)
LOGNEW=""
if [ -n "$LOGON" ] && [ -f "$LOGON" ]; then LOGNEW=$(tail -c +$((LOGSIZE_BEFORE + 1)) "$LOGON" 2>/dev/null || true); fi
for pat in "${M1_SELFTEST[@]}"; do
  if printf '%s\n%s\n' "$JOURNAL" "$LOGNEW" | grep -q "$pat"; then
    log "SELFTEST OK: $pat"
  else
    log "SELFTEST PENDING (需首个 n>=2 窗口/稍后复查): $pat"
  fi
done
if printf '%s\n%s\n' "$JOURNAL" "$LOGNEW" | grep -qiE 'expert.?profile.*(load|read|restore)|load.*expert.?profile'; then
  log "PROFILE LOAD OK (学习专家 profile 已加载)"
else
  log "PROFILE LOAD PENDING (日志未见 expert-profile 加载行 — 稍后复查: grep -i 'expert.profile' $LOGON)"
fi

log "DONE — v014 deployed. Rollback: sudo bash $REPO/tools/rollback_v013.sh --backup $BK"