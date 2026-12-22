#!/usr/bin/env bash
# tools/rollback_v014.sh — 原子切回 v014-agentic387-m1-fix29 并还原备份的 /etc/strata/production.json。
#
# 用法（远端执行，需 root）:
#   ssh -t pc@100.85.109.39 'sudo bash /home/pc/strata-qwen4/tools/rollback_v014.sh'
#   ssh -t pc@100.85.109.39 'sudo bash /home/pc/strata-qwen4/tools/rollback_v014.sh --backup /var/lib/strata-prod/pre-v015-<ts>'
# （缺省取最新的 /var/lib/strata-prod/pre-v015-* 备份目录）
#
# 做什么:
#   1. 停 strata-swift.service。
#   2. 原子切链: current -> releases/v014-agentic387-m1-fix29（ln -sfn）。
#   3. 还原 /etc/strata/production.json: 优先用备份; 备份缺失则用
#      v014/data/run-production.json 重建（deploy_v014 写入的正是该文件内容 —— M1 env +
#      稳定状态路径 + v014 路径, 语义等价）。
#   4. 启服 → 校验 is-active + /health（180 s）。
#   5. v015 release 目录原地保留（取证）; systemd unit/drop-in 零改动（deploy_v015 未写,
#      其 drop-in 经 current/ 软链自动跟随）; /var/lib/strata-prod/ 状态文件零触碰
#      （expert-profile / sessions 只读不迁不删, 仅读取备份目录）。
set -uo pipefail

TARGET=v014-agentic387-m1-fix29
PROD_ROOT=/opt/strata/production
REPO=${REPO:-/home/pc/strata-qwen4}
LINK=$PROD_ROOT/current
TARGET_DIR=$PROD_ROOT/releases/$TARGET
CFG=/etc/strata/production.json
SERVICE=strata-swift.service
HEALTH=http://127.0.0.1:8080/health
BK=""

while [ $# -gt 0 ]; do
  case "$1" in
    --backup) BK="${2:-}"; shift 2 ;;
    *) echo "usage: rollback_v014.sh [--backup <pre-v015 dir>]"; exit 2 ;;
  esac
done

log() { echo "[rollback-v014] $*"; }
[ "$(id -u)" = 0 ] || { log "must run as root (ssh -t ... 'sudo bash $0')"; exit 1; }
[ -d "$TARGET_DIR" ] || { log "target release missing: $TARGET_DIR"; exit 1; }

if [ -z "$BK" ]; then
  BK=$(ls -1dt /var/lib/strata-prod/pre-v015-* 2>/dev/null | head -1 || true)
fi
# 无需回滚门: current 已指 v014 且无 pre-v015 备份 → deploy_v015 从未落地, 服务不动
if [ "$(readlink -f "$LINK" 2>/dev/null)" = "$(readlink -f "$TARGET_DIR")" ] && [ -z "$BK" ]; then
  log "nothing to roll back: current already -> releases/$TARGET, no pre-v015 backup — service untouched"
  exit 0
fi
if [ -n "$BK" ] && [ -d "$BK" ]; then
  log "backup dir: $BK"
else
  log "WARN: no backup dir — will reconstruct $CFG from $TARGET/data/run-production.json"
fi

log "stopping $SERVICE"
systemctl stop "$SERVICE" || log "WARN: stop reported failure (continuing)"

# ---- atomic switch back to v014 -------------------------------------------------
log "switching $LINK -> releases/$TARGET (atomic ln -sfn)"
ln -sfn "$TARGET_DIR" "$LINK" || { log "ERROR: symlink switch failed"; exit 1; }
[ "$(readlink -f "$LINK")" = "$(readlink -f "$TARGET_DIR")" ] || { log "ERROR: symlink verification failed"; exit 1; }

# ---- restore /etc/strata/production.json ----------------------------------------
if [ -n "$BK" ] && [ -f "$BK/etc/production.json" ]; then
  mkdir -p /etc/strata && cp -a "$BK/etc/production.json" "$CFG" && log "restored $CFG from backup"
elif [ -f "$TARGET_DIR/data/run-production.json" ]; then
  mkdir -p /etc/strata && cp -a "$TARGET_DIR/data/run-production.json" "$CFG" \
    && log "reconstructed $CFG from $TARGET/data/run-production.json (equivalent content: M1 env + stable state paths)"
else
  log "ERROR: no backup config and no v014 release config — cannot restore $CFG"
  exit 1
fi
chmod 0644 "$CFG" 2>/dev/null || true

# ---- start + verify ----------------------------------------------------------------
log "starting $SERVICE"
systemctl start "$SERVICE" || log "WARN: start reported failure"
for i in $(seq 1 60); do
  sleep 3
  if systemctl is-active --quiet "$SERVICE" && curl -sf "$HEALTH" >/dev/null 2>&1; then
    log "health OK after ~$((i * 3))s — rollback complete (current -> $TARGET, config restored)"
    exit 0
  fi
done
log "WARN: service active=$(systemctl is-active "$SERVICE" 2>/dev/null); /health not confirmed within 180s — check: journalctl -u $SERVICE -n 50"
exit 1
