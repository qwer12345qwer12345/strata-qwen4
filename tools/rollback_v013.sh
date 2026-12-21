#!/usr/bin/env bash
# tools/rollback_v013.sh — 原子切回纯净 v013-agentic387-c1-vision 与原配置。
#
# 用法（远端执行，需 root）:
#   ssh -t pc@100.85.109.39 'sudo bash /home/pc/strata-qwen4/tools/rollback_v013.sh'
#   ssh -t pc@100.85.109.39 'sudo bash /home/pc/strata-qwen4/tools/rollback_v013.sh --backup /var/lib/strata-prod/pre-v014-<ts>'
# （缺省取最新的 /var/lib/strata-prod/pre-v014-* 备份目录）
#
# 做什么:
#   1. 停 strata-swift.service。
#   2. 原子切链: current -> releases/v013-agentic387-c1-vision（ln -sfn）。
#   3. 校验 v013 纯净: manifest.c1.sha256 4/4 PASS；若 strata 非纯净（如 release 未跑过）则用
#      strata.prev 恢复，run-production.json 非纯净则用 .prev 恢复（M1 热换的自愈路径）。
#   4. 还原 deploy 前的备份: strata-swift/strata-experiment unit、两个 sched drop-in、
#      /etc/strata/production.json（备份时不存在则删除 —— 回到"unit 直读 v013 data/run-production.json"的原状）。
#   5. 移除 v014 的 drop-in（swift/experiment 的 10-v014-cpuset.conf、qwen4.slice.d/10-cpuset.conf）。
#   6. system/user.slice 运行时掩码恢复为完整在线核集合（保持 24 核；引擎由还原后的 taskset 0-19 约束）。
#   7. daemon-reload → 启服 → 校验 is-active + /health（180 s）。
#
# 注意: 还原 unit 即还原其原始形态（含手工 taskset 与旧 --profile 路径）—— 这是"原配置"的忠实语义；
#       规范化（qwen4.slice 绑核、外置配置、去钩子）是 deploy_v014.sh 的增量，可之后重新执行。
# 持久化状态: release/deploy 对 v013 的 expert-profile-v013-*.bin / sessions-v013-* 只读不删
#       （deploy 的迁移仅 cp -a 复制到模型级稳定名，绝不动旧文件），故 v013 切回后无缝续用其
#       原路径，已学习状态零损坏。本脚本不迁移、不删除任何 /var/lib/strata-prod 文件。
set -uo pipefail

REL=v014-agentic387-m1-fix29
PREV=v013-agentic387-c1-vision
PROD_ROOT=/opt/strata/production
REPO=${REPO:-/home/pc/strata-qwen4}
LINK=$PROD_ROOT/current
PREV_DIR=$PROD_ROOT/releases/$PREV
CFG=/etc/strata/production.json
SERVICE=strata-swift.service
HEALTH=http://127.0.0.1:8080/health
BK=""

while [ $# -gt 0 ]; do
  case "$1" in
    --backup) BK="${2:-}"; shift 2 ;;
    *) echo "usage: rollback_v013.sh [--backup <pre-v014 dir>]"; exit 2 ;;
  esac
done

log() { echo "[rollback-v013] $*"; }
[ "$(id -u)" = 0 ] || { log "must run as root (ssh -t ... 'sudo bash $0')"; exit 1; }
[ -d "$PREV_DIR" ] || { log "previous release missing: $PREV_DIR"; exit 1; }

if [ -z "$BK" ]; then
  BK=$(ls -1dt /var/lib/strata-prod/pre-v014-* 2>/dev/null | head -1 || true)
fi
if [ -n "$BK" ] && [ -d "$BK" ]; then
  log "backup dir: $BK"
else
  BK=""; log "WARN: no backup dir — restoring unit files from live copies is impossible; continuing with symlink+config only"
fi

log "stopping $SERVICE"
systemctl stop "$SERVICE" || log "WARN: stop reported failure (continuing)"

# ---- atomic switch back to v013 -------------------------------------------------
log "switching $LINK -> releases/$PREV (atomic ln -sfn)"
ln -sfn "$PREV_DIR" "$LINK" || { log "ERROR: symlink switch failed"; exit 1; }
[ "$(readlink -f "$LINK")" = "$(readlink -f "$PREV_DIR")" ] || { log "ERROR: symlink verification failed"; exit 1; }

# ---- v013 purity (manifest.c1.sha256), self-healing ------------------------------
cd "$PREV_DIR" || exit 1
if sha256sum -c manifest.c1.sha256 --quiet 2>/dev/null; then
  log "v013 pure: manifest.c1.sha256 4/4 PASS"
else
  log "v013 NOT pure — self-healing from .prev backups"
  MAN_STRATA=$(awk '$2=="build-cuda13-sm86/strata"{print $1}' manifest.c1.sha256)
  if [ "$(sha256sum build-cuda13-sm86/strata 2>/dev/null | awk '{print $1}')" != "$MAN_STRATA" ]; then
    [ -f build-cuda13-sm86/strata.prev ] || { log "ERROR: strata.prev missing — binary NOT restored"; }
    cp -a build-cuda13-sm86/strata.prev build-cuda13-sm86/strata.new \
      && mv -f build-cuda13-sm86/strata.new build-cuda13-sm86/strata \
      && log "strata restored from strata.prev"
  fi
  MAN_CFG=$(awk '$2=="data/run-production.json"{print $1}' manifest.c1.sha256)
  if [ "$(sha256sum data/run-production.json 2>/dev/null | awk '{print $1}')" != "$MAN_CFG" ]; then
    [ -f data/run-production.json.prev ] || { log "ERROR: run-production.json.prev missing — config NOT restored"; }
    rm -f data/run-production.json
    cp -a data/run-production.json.prev data/run-production.json \
      && log "config restored from run-production.json.prev (M1 env removed)"
  fi
  sha256sum -c manifest.c1.sha256 && log "v013 pure after self-heal" || log "WARN: manifest.c1 still failing — inspect $PREV_DIR"
fi

# ---- restore pre-deploy unit/config state ----------------------------------------
if [ -n "$BK" ]; then
  for pair in "strata-swift.service:/etc/systemd/system/strata-swift.service" \
              "strata-experiment.service:/etc/systemd/system/strata-experiment.service" \
              "strata-qwen4.service.d_90-gyro-aligned.conf:/etc/systemd/system/strata-qwen4.service.d/90-gyro-aligned.conf" \
              "strata.service.d_zz-cpu-headless-sched.conf:/etc/systemd/system/strata.service.d/zz-cpu-headless-sched.conf"; do
    src="$BK/etc-systemd/${pair%%:*}"; dst="${pair##*:}"
    if [ -f "$src" ]; then cp -a "$src" "$dst" && log "restored $dst"; fi
  done
  if [ -d "$BK/etc-systemd/qwen4.slice.d" ]; then
    rm -rf /etc/systemd/system/qwen4.slice.d
    cp -a "$BK/etc-systemd/qwen4.slice.d" /etc/systemd/system/qwen4.slice.d && log "restored qwen4.slice.d"
  fi
  if [ -f "$BK/etc/production.json" ]; then
    mkdir -p /etc/strata && cp -a "$BK/etc/production.json" "$CFG" && log "restored $CFG"
  else
    rm -f "$CFG" && log "removed $CFG (did not exist pre-deploy — unit reads v013 data/run-production.json again)"
  fi
fi

# ---- remove v014 drop-ins ---------------------------------------------------------
rm -f /etc/systemd/system/strata-swift.service.d/10-v014-cpuset.conf \
      /etc/systemd/system/strata-experiment.service.d/10-v014-cpuset.conf \
      /etc/systemd/system/qwen4.slice.d/10-cpuset.conf
log "v014 drop-ins removed"

# ---- runtime masks: keep the full online set (engine is taskset-pinned by the restored unit) --
FULL=$(cat /sys/devices/system/cpu/online 2>/dev/null || echo 0-23)
systemctl set-property --runtime system.slice "AllowedCPUs=$FULL" 2>/dev/null || true
systemctl set-property --runtime user.slice "AllowedCPUs=$FULL" 2>/dev/null || true
systemctl daemon-reload || log "WARN: daemon-reload failed"

# ---- start + verify ----------------------------------------------------------------
log "starting $SERVICE"
systemctl start "$SERVICE" || log "WARN: start reported failure"
for i in $(seq 1 60); do
  sleep 3
  if systemctl is-active --quiet "$SERVICE" && curl -sf "$HEALTH" >/dev/null 2>&1; then
    log "health OK after ~$((i * 3))s — rollback complete (v013 pure, pre-deploy config)"
    exit 0
  fi
done
log "WARN: service active=$(systemctl is-active "$SERVICE" 2>/dev/null); /health not confirmed within 180s — check: journalctl -u $SERVICE -n 50"
exit 1