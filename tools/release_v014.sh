#!/usr/bin/env bash
# tools/release_v014.sh — build + package the v014-agentic387-m1-fix29 release (FHS L2), and restore
# v013-agentic387-c1-vision to its pure c1-vision state.
#
# 用法（远端执行，需 root —— /opt/strata/production 为 root 所有）:
#   ssh -t pc@100.85.109.39 'sudo bash /home/pc/strata-qwen4/tools/release_v014.sh'
#
# 做什么:
#   1. 从干净 Git 树构建 strata（engine/CMakePresets.json 的 prod-sm86 preset；构建经 taskset 20-23 +
#      nice 19 与生产核 0-19 隔离；ccache 加速）。
#   2. 打包 $PROD_ROOT/releases/v014-agentic387-m1-fix29/（结束时 chmod -R a-w 冻结）:
#        build-cuda13-sm86/strata   新二进制（不注入 Git SHA —— CMakeLists.txt:37 —— 源 SHA 只记录在
#                                   MANIFEST.json，那是唯一的真相来源）
#        build-vision-cpu/          自 v013 cp -al（bin/strata-vision，与 manifest.c1 对齐）
#        python/                    自 v013 cp -al 的便携 CPython 3.12 —— venv 底座（见下）
#        data/                      自 v013 `cp -al` 硬链（models/mmproj 共享 inode，零额外磁盘），
#                                   run-production.json 先 unlink 再重写为 v014 路径（绝不动 v013 的 inode）；
#                                   持久化状态（expert_profile_save/slot_save_path）用模型级稳定名，
#                                   与发版号解耦，deploy 负责从 v013 迁移已学习文件
#        terminal/                  仓库版同步 + 原地重建 .venv（底座 = 本 release 自带 python3.12，
#                                   chmod -R a+rX 保证 strata-prod 可执行）
#        MANIFEST.json              git SHA + 工具链版本 + 产物 sha256
#   3. 还原 v013-agentic387-c1-vision/ 为纯净 c1-vision:
#        build-cuda13-sm86/strata    := strata.prev（manifest.c1 的 48824a06…）；M1 热换二进制备档为
#                                     strata.m1-<sha8>（若当前 strata 非纯净）
#        data/run-production.json    := run-production.json.prev（manifest.c1 的 f7ef60c0…，无 M1 env）
#      然后断言 `sha256sum -c manifest.c1.sha256` 4/4 全 PASS。
#
# 红线: 不触碰运行中的服务（切换是 deploy_v014.sh 的事）、不写 /etc、不写 /var/lib/strata-prod。
# 注意: data/ 与 python/ 为硬链，chmod -R a-w 会同时去掉共享 inode 的写位（root 仍可写回；运行时
#       只读这些文件，无影响）。
# venv 底座约束: /home/pc 为 700 pc:pc —— strata-prod(uid 953) 无法穿透，绝不能用
#       /home/pc/.local/bin/python3.12；/opt/strata/production/... 全程 root 755（namei 实测），
#       故用 release 自带 python/（v013 的 venv 底座指向 v012 的拷贝，v014 改为自包含）。
# 可重跑: staging 目录已存在时报错（--force 可先删再建）。
set -euo pipefail

REL=v014-agentic387-m1-fix29
PREV=v013-agentic387-c1-vision
PROD_ROOT=/opt/strata/production
REPO=${REPO:-/home/pc/strata-qwen4}
ENGINE=$REPO/upstream/strata-v0.2.29/engine
REL_DIR=$PROD_ROOT/releases/$REL
PREV_DIR=$PROD_ROOT/releases/$PREV
FORCE=${FORCE:-0}

log() { echo "[release-v014] $*"; }
fail() { log "FAIL: $*"; exit 1; }

# ---- 0. preflight -----------------------------------------------------------
[ "$(id -u)" = 0 ] || fail "must run as root (ssh -t ... 'sudo bash $0')"
[ -d "$REPO/.git" ] || fail "git repo missing: $REPO"
BRANCH=$(git -C "$REPO" branch --show-current)
COMMIT=$(git -C "$REPO" rev-parse HEAD)
DIRTY=$(git -C "$REPO" status --porcelain | head -5)
[ -z "$DIRTY" ] || fail "git tree not clean (commit or stash first):
$DIRTY"
[ -d "$PREV_DIR" ] || fail "previous release missing: $PREV_DIR"
[ -f "$PREV_DIR/manifest.c1.sha256" ] || fail "manifest.c1.sha256 missing in $PREV_DIR"
command -v cmake >/dev/null || fail "cmake missing"
command -v ninja >/dev/null || fail "ninja missing"
[ -x /opt/cuda/bin/nvcc ] || fail "/opt/cuda/bin/nvcc missing"
command -v ccache >/dev/null || log "WARN: ccache missing — preset launcher keys would fail; install it or edit the preset"
[ ! -e "$REL_DIR" ] || { [ "$FORCE" = 1 ] || fail "staging exists: $REL_DIR (FORCE=1 to replace)"; rm -rf "$REL_DIR"; }

# ---- 1. build (clean tree, prod-sm86 preset, isolated from production cores) --
log "building from $REPO @ $COMMIT ($BRANCH) — prod-sm86, taskset 20-23, nice 19"
cd "$ENGINE"
cmake --preset prod-sm86 > /tmp/release_v014_configure.log 2>&1 || { tail -20 /tmp/release_v014_configure.log; fail "cmake configure failed"; }
taskset -c 20-23 nice -n 19 cmake --build build/prod-sm86 --target strata --parallel 4 > /tmp/release_v014_build.log 2>&1 \
  || { tail -30 /tmp/release_v014_build.log; fail "build failed (see /tmp/release_v014_build.log)"; }
[ -x build/prod-sm86/strata ] || fail "build produced no strata binary"
log "build ok: $(stat -c %s build/prod-sm86/strata) bytes"

# ---- 2. stage the immutable release directory ---------------------------------
log "staging $REL_DIR"
mkdir -p "$REL_DIR/build-cuda13-sm86"
install -m 0755 -o root -g root "$ENGINE/build/prod-sm86/strata" "$REL_DIR/build-cuda13-sm86/strata"

# data/: hardlink from v013 (zero-copy), then rewrite the config WITHOUT touching v013's inodes
cp -al "$PREV_DIR/data" "$REL_DIR/data"

# build-vision-cpu/: hardlink from v013 (bin/strata-vision — manifest.c1 parity)
cp -al "$PREV_DIR/build-vision-cpu" "$REL_DIR/build-vision-cpu"

# python/: hardlink the portable CPython 3.12 from v013 — the venv base must be a globally
# executable interpreter for strata-prod (uid 953): /home/pc is 700 pc:pc (unpenetrable),
# while /opt/... is root 755 all the way down (namei-verified). Self-contained release.
cp -al "$PREV_DIR/python" "$REL_DIR/python"
[ -x "$REL_DIR/python/bin/python3.12" ] || fail "release python missing: $REL_DIR/python/bin/python3.12"
python3 - "$REL_DIR/data/run-production.json" "$PREV" "$REL" <<'PY'
import json, sys
path, prev, rel = sys.argv[1], sys.argv[2], sys.argv[3]
with open(path) as f:
    text = f.read()
assert prev in text, "previous release name not found in config — wrong base?"
text = text.replace(prev, rel)
cfg = json.loads(text)
# persistent state uses MODEL-LEVEL stable names (decoupled from the release number, so future
# releases inherit the learned expert profile); deploy_v014.sh migrates the v013 files into
# these paths and never deletes the old ones (v013 rollback surface). The v013->v014 string
# substitution above produced release-scoped names; override them here.
cfg["expert_profile_save"] = "/var/lib/strata-prod/expert-profile-agentic387-qwen4.bin"
cfg["slot_save_path"] = "/var/lib/strata-prod/sessions-agentic387-qwen4"
# state stays under /var/lib/strata-prod (L4); log stays release-scoped for per-release diagnostics
for k in ("expert_profile_save", "slot_save_path"):
    assert cfg.get(k, "").startswith("/var/lib/strata-prod/"), f"{k} must live in /var/lib/strata-prod"
assert cfg["log"].startswith("/var/lib/strata-prod/"), "log must live in /var/lib/strata-prod"
# unlink first: the staged file is a HARDLINK to v013's — writing through it would corrupt v013
import os
os.unlink(path)
with open(path, "w") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
    f.write("\n")
print("config rewritten:", cfg["exe"])
PY
[ -f "$REL_DIR/data/run-production.json" ] || fail "config rewrite failed"

# terminal/: repo version + fresh venv on the release's OWN portable python3.12
# (/home/pc is 700 — strata-prod cannot traverse it; never use /home/pc/.local/bin/python3.12)
rsync -a --delete --exclude '.venv' --exclude '__pycache__' "$REPO/upstream/strata-v0.2.29/terminal/" "$REL_DIR/terminal/"
PY_BIN="$REL_DIR/python/bin/python3.12"
log "venv base: $PY_BIN ($($PY_BIN --version 2>&1))"
"$PY_BIN" -m venv "$REL_DIR/terminal/.venv"
"$REL_DIR/terminal/.venv/bin/pip" install --no-input --disable-pip-version-check -r "$REL_DIR/terminal/requirements.txt" \
  > /tmp/release_v014_pip.log 2>&1 || { tail -20 /tmp/release_v014_pip.log; fail "pip install failed (see /tmp/release_v014_pip.log)"; }
# the venv must be world-readable/executable for strata-prod (uid 953) before freezing
chmod -R a+rX "$REL_DIR/terminal/.venv"
BAD=$(find "$REL_DIR/terminal/.venv" \( -type d ! -perm -u+x -o -type d ! -perm -g+x -o -type d ! -perm -o+x \) -print -quit 2>/dev/null || true)
[ -z "$BAD" ] || fail "venv dir not a+rX: $BAD"
"$REL_DIR/terminal/.venv/bin/python" -m py_compile "$REL_DIR/terminal/serve/server.py" || fail "server.py py_compile failed"

# MANIFEST.json — the binary carries no git SHA; this file is the only source of truth
log "writing MANIFEST.json"
python3 - "$REL_DIR" "$REPO" "$BRANCH" "$COMMIT" <<'PY'
import hashlib, json, os, platform, subprocess, sys, datetime
rel_dir, repo, branch, commit = sys.argv[1:5]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
def ver(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:
        return "unknown"
files = {}
for rel in ("build-cuda13-sm86/strata", "build-vision-cpu/bin/strata-vision",
            "data/run-production.json", "terminal/serve/server.py", "python/bin/python3.12"):
    p = os.path.join(rel_dir, rel)
    if os.path.exists(p):
        files[rel] = sha(p)
    else:
        files[rel] = "MISSING"
manifest = {
    "release": os.path.basename(rel_dir),
    "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "git": {"repo": repo, "branch": branch, "commit": commit},
    "build": {
        "preset": "prod-sm86",
        "host": platform.node(),
        "cmake": ver("cmake", "--version"),
        "ninja": ver("ninja", "--version"),
        "ccache": ver("ccache", "--version"),
        "venv_python": ver(os.path.join(rel_dir, "terminal/.venv/bin/python"), "--version"),
    },
    "files": files,
    "notes": "binary embeds no git SHA (CMakeLists.txt STRATA_VERSION only); this manifest is authoritative",
}
with open(os.path.join(rel_dir, "MANIFEST.json"), "w") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)
    f.write("\n")
print(json.dumps(files, indent=2))
PY

# ---- 3. restore v013 to the pure c1-vision state ------------------------------
log "restoring $PREV to pure c1-vision"
cd "$PREV_DIR"
MAN_STRATA=$(awk '$2=="build-cuda13-sm86/strata"{print $1}' manifest.c1.sha256)
CUR=$(sha256sum build-cuda13-sm86/strata | awk '{print $1}')
if [ "$CUR" != "$MAN_STRATA" ]; then
  mv "build-cuda13-sm86/strata" "build-cuda13-sm86/strata.m1-${CUR:0:8}"
  log "archived non-pure binary as strata.m1-${CUR:0:8}"
fi
if [ "$(sha256sum build-cuda13-sm86/strata | awk '{print $1}')" != "$MAN_STRATA" ]; then
  [ -f build-cuda13-sm86/strata.prev ] || fail "strata.prev missing — cannot restore pure binary"
  cp -a build-cuda13-sm86/strata.prev build-cuda13-sm86/strata.new
  mv -f build-cuda13-sm86/strata.new build-cuda13-sm86/strata
  log "strata restored from strata.prev (owner/mode preserved via cp -a + atomic mv)"
fi
MAN_CFG=$(awk '$2=="data/run-production.json"{print $1}' manifest.c1.sha256)
if [ "$(sha256sum data/run-production.json | awk '{print $1}')" != "$MAN_CFG" ]; then
  [ -f data/run-production.json.prev ] || fail "run-production.json.prev missing — cannot restore pure config"
  rm -f data/run-production.json   # unlink: it is a hardlink source for v014's data/ — never write through
  cp -a data/run-production.json.prev data/run-production.json
  log "config restored from run-production.json.prev (M1 env removed)"
fi
log "manifest.c1.sha256 verification:"
cd "$PREV_DIR"
sha256sum -c manifest.c1.sha256 || fail "manifest.c1.sha256 NOT 100% PASS — v013 is not pure; inspect before deploying"

# ---- 4. freeze ----------------------------------------------------------------
chmod -R a-w "$REL_DIR"
log "frozen: $REL_DIR (chmod -R a-w)"
log "DONE. Deploy with: sudo bash $REPO/tools/deploy_v014.sh"