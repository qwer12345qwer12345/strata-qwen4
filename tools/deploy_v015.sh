#!/usr/bin/env bash
# tools/deploy_v015.sh — atomic v015 cutover (config + symlink + restart) with auto-rollback.
#
# 用法（远端执行，需 root）:
#   ssh -t pc@100.85.109.39 'sudo bash /home/pc/strata-qwen4/tools/deploy_v015.sh'
# 前置: tools/release_v015.sh 已产出 releases/v015-agentic387-m1-q6k（本脚本会校验其 MANIFEST.json）。
#
# 范围（比 deploy_v014 小得多 —— v014 已完成 systemd/cgroup v2 规范化）:
#   - 零 systemd unit/drop-in 改动: v014 的 drop-in ExecStart 指向 current/ 软链 +
#     /etc/strata/production.json 外置 L1 配置，随原子软链切换自动生效。
#   - 只触碰: /etc/strata/production.json（重写为 v015 路径 + "STRATA_SM86_Q6K_FAST": "1"，
#     7 个 M1 开关断言 ==1，L4 稳定状态路径原样）+ current 软链；两者事先备份。
#   - cgroup v2 软优先复核（只读）: qwen4.slice 0-19、system/user.slice 完整在线核集。
#   - Q6K_FAST 自证行触发时机（源码核查结论）: 打印位于 sm86_q6k_resident() 内的一次性
#     static lambda（moe_q6k_sm86.cuh:351），调用点 verify.cpp:4064（窗口 dispatch 的
#     grouped lambda，门控 vram && gy==0 && K==8 && resident 成功）→ **仅首次推理窗口打印，
#     无启动预热 dispatch 路径**。故 /health 通过后: 先断言引擎进程 environ 含
#     STRATA_SM86_Q6K_FAST=1（硬断言，配置正确性），再发一个最小 max_tokens=1 的本地
#     /v1/chat/completions 请求触发首次推理，然后 grep journal+log 自证行 —— 未命中仅
#     PENDING，绝不自动回滚（防假失败误回滚）。
#   - 停服后任一步失败（stage>=2）自动调用 tools/rollback_v014.sh --backup <BK>。
set -uo pipefail

REL=v015-agentic387-m1-q6k
TARGET=v014-agentic387-m1-fix29
PROD_ROOT=/opt/strata/production
REPO=${REPO:-/home/pc/strata-qwen4}
LINK=$PROD_ROOT/current
REL_DIR=$PROD_ROOT/releases/$REL
TARGET_DIR=$PROD_ROOT/releases/$TARGET
CFG=/etc/strata/production.json
SERVICE=strata-swift.service
HEALTH=http://127.0.0.1:8080/health
TS=$(date +%Y%m%d-%H%M%S)
BK=/var/lib/strata-prod/pre-v015-$TS
STAGE=0

# M1 已封板开关与自证行（与 deploy_v014 同口径）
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
Q6K_SELFTEST="STRATA_SM86_Q6K_FAST=1 selected resident Q6_K"

log()  { echo "[deploy-v015] $*"; }
fail() {
  log "FAIL: $*"
  if [ "$STAGE" -ge 2 ]; then
    log "auto-rollback (stage=$STAGE) via tools/rollback_v014.sh --backup $BK ..."
    bash "$REPO/tools/rollback_v014.sh" --backup "$BK" || log "auto-rollback reported issues — inspect: journalctl -u $SERVICE -n 50"
  fi
  exit 1
}

# ---- 0. preflight -------------------------------------------------------------
[ "$(id -u)" = 0 ] || fail "must run as root (ssh -t ... 'sudo bash $0')"
[ -f "$REL_DIR/MANIFEST.json" ] || fail "release not packaged — run tools/release_v015.sh first: $REL_DIR"
[ -d "$TARGET_DIR" ] || fail "rollback target missing: $TARGET_DIR"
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
# 配置基线校验: 全绝对路径; 运行路径 v015-scoped; L4 稳定状态名; env 含 Q6K_FAST=1 + 7 M1
python3 - "$REL_DIR/data/run-production.json" "$REL" "${M1_SWITCHES[@]}" <<'PY' || fail "release config invalid"
import json, os, sys
cfg = json.load(open(sys.argv[1])); rel = sys.argv[2]; switches = sys.argv[3:]
env = cfg.get("env", {})
for sw in switches:
    assert env.get(sw) == "1", f"M1 switch missing/not-1: {sw}"
assert env.get("STRATA_SM86_Q6K_FAST") == "1", "STRATA_SM86_Q6K_FAST != 1 in release config"
assert cfg["expert_profile_save"] == "/var/lib/strata-prod/expert-profile-agentic387-qwen4.bin"
assert cfg["slot_save_path"] == "/var/lib/strata-prod/sessions-agentic387-qwen4"
paths = [cfg["exe"], cfg["cwd"], cfg["tokenizer"], cfg["data_dir"], cfg["log"],
         cfg["expert_profile_save"], cfg["slot_save_path"]] + [a for a in cfg["args"] if a.startswith("/")]
for p in paths:
    assert os.path.isabs(p), f"not absolute: {p}"
for p in paths[:4]:
    assert f"releases/{rel}" in p, f"path not release-scoped: {p}"
assert cfg["log"].startswith("/var/lib/strata-prod/")
print("release config ok:", len(env), "env keys incl STRATA_SM86_Q6K_FAST=1 +", len(paths), "absolute paths")
PY
# cgroup v2 软优先复核（只读 —— v014 已规范化; 仅告警不阻断, deploy 不改动 cgroup）
QS=$(systemctl show -p AllowedCPUs --value qwen4.slice 2>/dev/null || echo unknown)
SS=$(systemctl show -p AllowedCPUs --value system.slice 2>/dev/null || echo unknown)
US=$(systemctl show -p AllowedCPUs --value user.slice 2>/dev/null || echo unknown)
ONLINE=$(cat /sys/devices/system/cpu/online 2>/dev/null || echo unknown)
[ "$QS" = "0-19" ] && log "cgroup ok: qwen4.slice AllowedCPUs=$QS" || log "WARN: qwen4.slice AllowedCPUs=$QS (expect 0-19)"
if [ "$SS" = "$ONLINE" ] && [ "$US" = "$ONLINE" ]; then
  log "cgroup ok: system/user.slice AllowedCPUs=$SS/$US (online=$ONLINE)"
else
  log "WARN: system.slice=$SS user.slice=$US (expect online=$ONLINE — 复核 v014 规范化是否仍生效)"
fi
log "preflight ok: rel_sha=${ACT_SHA:0:12}… current=$CUR_TARGET"

# ---- 1. backup everything we are about to touch --------------------------------
STAGE=1
log "backup -> $BK"
mkdir -p "$BK/etc" || fail "cannot create $BK"
[ -f "$CFG" ] && cp -a "$CFG" "$BK/etc/production.json"
readlink "$LINK" > "$BK/current.target" 2>/dev/null || true
systemctl show -p AllowedCPUs system.slice user.slice qwen4.slice > "$BK/slice-state.txt" 2>&1 || true

# ---- 2. L1 config: /etc/strata/production.json ---------------------------------
STAGE=2
log "writing $CFG (v015 paths + STRATA_SM86_Q6K_FAST=1 + 7 M1 assertions; stable state names kept)"
python3 - "$REL_DIR/data/run-production.json" "$CFG" "${M1_SWITCHES[@]}" <<'PY' || fail "config generation failed"
import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
switches = sys.argv[3:]
cfg = json.load(open(src))
env = cfg.get("env", {})
for sw in switches:
    assert env.get(sw) == "1", f"M1 switch missing/not-1: {sw}"
assert env.get("STRATA_SM86_Q6K_FAST") == "1", "STRATA_SM86_Q6K_FAST != 1"
assert cfg["expert_profile_save"] == "/var/lib/strata-prod/expert-profile-agentic387-qwen4.bin"
assert cfg["slot_save_path"] == "/var/lib/strata-prod/sessions-agentic387-qwen4"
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

# ---- 3. stop → atomic symlink switch → start ------------------------------------
STAGE=3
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

# ---- 4. verify ------------------------------------------------------------------
log "verifying: is-active + /health (up to 180 s)"
ok=0
for i in $(seq 1 60); do
  sleep 3
  if systemctl is-active --quiet "$SERVICE" && curl -sf "$HEALTH" >/dev/null 2>&1; then ok=1; break; fi
done
[ "$ok" = 1 ] || fail "service not healthy within 180 s (is-active=$(systemctl is-active "$SERVICE" 2>/dev/null))"
log "service active + /health OK after ~$((i * 3))s"

MAIN_PID=$(systemctl show -p MainPID --value "$SERVICE" 2>/dev/null || echo 0)
if [ "$MAIN_PID" != 0 ]; then
  ENGINE_CPUS=$(grep Cpus_allowed_list "/proc/$MAIN_PID/status" 2>/dev/null | awk '{print $2}')
  [ "$ENGINE_CPUS" = "0-19" ] && log "engine cpuset OK: $ENGINE_CPUS" || log "WARN: engine cpuset=$ENGINE_CPUS (expected 0-19)"
  # Q6K_FAST env 硬断言: env 由 server 的 child_env() 注入引擎子进程 —— server 本体与子进程都查
  Q6K_ENV_OK=0
  for pid in "$MAIN_PID" $(pgrep -P "$MAIN_PID" 2>/dev/null); do
    if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx 'STRATA_SM86_Q6K_FAST=1'; then
      Q6K_ENV_OK=1; log "ENV OK: pid $pid environ has STRATA_SM86_Q6K_FAST=1"; break
    fi
  done
  [ "$Q6K_ENV_OK" = 1 ] || fail "STRATA_SM86_Q6K_FAST=1 not found in engine process environ — config not picked up"
fi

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

# Q6K_FAST 自证行仅首次推理窗口打印（见头部源码核查结论）→ 主动用 1-token 请求触发;
# 未命中仅 PENDING, 绝不自动回滚（防假失败误回滚）。
MODEL=$(curl -sf "$HEALTH" 2>/dev/null | python3 -c "import json,sys;print(json.load(sys.stdin).get('model',''))" 2>/dev/null || true)
if [ -n "$MODEL" ]; then
  log "smoke: minimal max_tokens=1 /v1/chat/completions (model=$MODEL) — triggers first-inference resident selection"
  HTTP=$(curl -s -o /tmp/deploy_v015_smoke.json -w '%{http_code}' --max-time 300 \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":1,\"stream\":false}" \
    http://127.0.0.1:8080/v1/chat/completions 2>/dev/null || echo 000)
  log "smoke HTTP=$HTTP (首次推理含图捕获, 最长 300 s)"
  JOURNAL=$(journalctl -u "$SERVICE" --since "-10 min" --no-pager 2>/dev/null || true)
  LOGNEW=""
  if [ -n "$LOGON" ] && [ -f "$LOGON" ]; then LOGNEW=$(tail -c +$((LOGSIZE_BEFORE + 1)) "$LOGON" 2>/dev/null || true); fi
else
  log "WARN: model name unavailable from /health — smoke request skipped (自证行稍后人工复查)"
fi
if printf '%s\n%s\n' "$JOURNAL" "$LOGNEW" | grep -q "$Q6K_SELFTEST"; then
  log "Q6K SELFTEST OK: $Q6K_SELFTEST (resident Q6_K kernel active)"
else
  log "Q6K SELFTEST PENDING (自证行尚未打印 — 稍后复查: grep '$Q6K_SELFTEST' $LOGON; 不触发回滚)"
fi

log "DONE — v015 deployed. Rollback: sudo bash $REPO/tools/rollback_v014.sh --backup $BK"
