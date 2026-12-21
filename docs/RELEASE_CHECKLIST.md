# Strata 生产 FHS 四层解耦发版清单(草案 v0.1,2026-12-21)

> 目标:把现有生产无损切到 **FHS 四层解耦**——
> **L1 配置** `/etc/strata/production.json`(外置) ·
> **L2 代码** `/opt/strata/production/releases/{v013-…(还原纯净只读), v014-agentic387-m1(新建不可变)}` ·
> **L3 指针** `/opt/strata/production/current` 软链 ·
> **L4 状态** `/var/lib/strata-prod/`(运行时产物,永不入 release)。
> 配套 `tools/release.sh`(构建+staging+哈希+切链)与 `tools/deploy.sh`(回滚)。
> 本清单所有事实均为 2026-12-21 远端只读审计结果;红线:无 sudo、不动 `/etc`、`/var/lib/strata-prod`、不启停 `strata-swift.service`、不占 GPU——以下所有写操作均为 **operator 执行项**,脚本只到"生成与校验"为止。

---

## 0. 审计基线(现状事实)

### 0.1 目录与指针
- `/opt/strata/production/current` → `releases/v013-agentic387-c1-vision`(软链)。
- `releases/`:v009、v010、v010-agentic387-{df2,k2,mtp2}、v010-fb70、v011-agentic387-mtp2、v012-agentic387-mtp3、v013-agentic387-c1-vision。
- v013 内容:`build-cuda13-sm86/{strata, strata.prev, strata.prev-20261221-211649}`、`build-vision-cpu/bin/strata-vision`、`data/`、`engine/{cmake/strata_symbols.cmake, third_party/stb/stb_image.h}`、`manifest.c1.sha256`(4 条目)、`python/`、`terminal/`(含 `.venv`,部分文件 nlink=4)。

### 0.2 ⚠ v013 已不纯净(manifest 校验 2/4 FAILED)
`sha256sum -c manifest.c1.sha256` 实测:

| 条目 | 结果 | 说明 |
|---|---|---|
| `build-cuda13-sm86/strata` | **FAILED** | Dec 21 21:16 战役换入 c2-clean 构建(306,104,104 B);原件留存 `strata.prev` 与 `strata.prev-20261221-211649`(各 85,327,304 B,sha256=`48824a06…` = manifest 要求 ✓) |
| `data/run-production.json` | **FAILED** | 同刻改动;`.prev` 与 `.prev-20261221-211649`(各 4,670 B,sha256=`f7ef60c0…` = manifest 要求 ✓) |
| `build-vision-cpu/bin/strata-vision` | OK | |
| `data/vision/mmproj-BF16.gguf` | OK | |

**还原纯净 v013 是可行的**:`cp strata.prev → strata`、`cp run-production.json.prev → run-production.json`,再 `sha256sum -c` 应 4/4 OK。`.prev-20261221-211649` 重复副本建议移入归档目录留证,不删除。

### 0.3 Dec 21 21:16 配置改动内容(还原时必须剥离)
当前 `run-production.json` 相对 `.prev` 仅多 **7 个 M1 env**:`STRATA_HC_SM86_FOLD=1`、`STRATA_FUSE_ROUTE_DOORBELL=1`、`STRATA_QSA_TOPK_FAST=1`、`STRATA_QSA_RESOLVE_FAST=1`、`STRATA_QSA_MERGE_FUSE=1`、`STRATA_GDN_FUSE_STEP=1`、`STRATA_GDN_PAIR_PROJ=1`(与本地仓 `8bf7a2c perf(m1): seal c2-clean` 对应)。这 7 项只属于 v014(M1 二进制);还原 v013 用 `.prev` 即自动剥离。

### 0.4 硬链接拓扑(48G 模型零容量增量的关键)
`/opt`、`/var/lib`、`/home` 同一文件系统 `/dev/nvme0n1p5`(631G,已用 512G,**余 116G / 82%**)→ 跨 release 硬链接有效,`cp -al` / `rsync -aH` 可用。

| 文件 | 大小 | inode | nlink | 共享方 |
|---|---|---|---|---|
| `data/models/agentic387-…/trunk40.gguf` | 29,535,837,312 B | 1137110 | 4 | v010-agentic387-mtp2、v011、v012、v013 |
| `data/expert-profile.bin` | 84 KB | 1137112 | 4 | v011、v012、v013 **+ 1 处非 release 位置**(需 `find / -xdev -samefile` 逐一确认,勿盲改) |
| `data/dflash2/*`(draft_vocab.bin、qwen4-…-dflash2.q4_0-selq4.pack) | 213 M | — | 4 | 多 release |
| `data/vision/mmproj-BF16.gguf` | 902,822,144 B | — | 4 | 多 release;**mode 444 只读** |
| `terminal/` 部分文件 | — | — | 4 | 多 release |

独立副本(nlink=1,勿动):v010-df2 与 v010-k2 各自的 `trunk40.gguf`(inode 1126432 / 1147792)。

### 0.5 systemd 与配置面
- `strata-swift.service`:`Type=notify`、`NotifyAccess=main`、`User/Group=strata-prod`、`Slice=qwen4.slice`、`WorkingDirectory=/opt/strata/production/current/terminal`、`StateDirectory=strata-prod`(0700)、`HOME=/var/lib/strata-prod`、`ProtectSystem=strict`、`ProtectHome=yes`、`PrivateTmp/IPC`、`UMask=0077`、`ExecStart=/usr/bin/taskset -c 0-19 current/terminal/.venv/bin/python current/terminal/strata.py serve --profile current/data/run-production.json --host 0.0.0.0 --port 8080 --offline`、`Restart=always`、`Timeout{Start,Stop}=infinity`、`Conflicts=strata-experiment.service`。
- unit `Environment=`(10):`HOME`、`PYTHONUNBUFFERED=1`、`PYTHONDONTWRITEBYTECODE=1`、`PYTHONNOUSERSITE=1`、`STRATA_EXP_MODE=8`、`STRATA_SM86_Q6K_DOWN_CLEAN=1`、`STRATA_SH_FORK_LATE=0`、`STRATA_DECODE_TIMING=1`、`STRATA_HC_DOWN_Q4=1`、`STRATA_GDN_FIXED_K=1`;drop-in `90-force-xhigh.conf`:`STRATA_FORCE_EFFORT=xhigh`。**合计 unit 层 11 env** ✓(43 JSON + 11 unit = 生产 43+11 env 口径)。
- drop-in 与生产 `terminal/serve/server.py` 的 force-xhigh 补丁(+1,503 B,见 §1 差异审计)配套:剥离客户端 thinking 预算、强制 `reasoning_effort=xhigh`、near-limit 自动关思考被跳过、管理端点 403、ready 时向 `NOTIFY_SOCKET` 发 AF_UNIX datagram(Type=notify 配套)。
- `/etc/strata/` 现存:`boot-launch.sh`、`looped-prod-previous.json`、`server.json`(旧,slot 指 `/home/pc/.local/share/…`)、`server.json.before-workers-19-…`——**均未被 unit 引用**,外置 `production.json` 落地此目录无冲突,但需 root 写入(红线内 operator 操作)。
- `/var/lib/strata-prod/` 无 sudo 不可列(红线)→ `expert-profile-v013-*.bin`、`sessions-v013-*` 的现存文件名/大小需 operator 确认(§3 校验项 V7)。

---

## 1. terminal/ 差异审计结论(发版前置知识)

远端 `current/terminal/` vs 本地 `upstream/strata-v0.2.29/terminal/` 全目录 diff(5,696 文件):**唯一实质代码差异 = `serve/server.py`(+1,503 B:686,415→687,918)**;其余仅远端多 `__pycache__`/`.venv`(运行时产物)。`server.py` 战役期改动(发 v014 必须携带,否则 force-xhigh drop-in 失效):

1. `force_xhigh()`:env `STRATA_FORCE_EFFORT=="xhigh"` 判定;
2. `force_xhigh_request(req, api)`:剥离客户端 thinking 预算键,按 dialect 强制 openai `reasoning_effort=xhigh` + `chat_template_kwargs(enable_thinking=True)` / anthropic `output_config.effort` / responses `reasoning.effort`;
3. `effort_default()` 强制返回 xhigh;`with_shared()` 套用;预算解析器强制时清空 req;
4. qwen4 dialect 非 xhigh / `enable_thinking=False` → `ValueError`;
5. `_responses_prepare` 套用;
6. near-limit 自动关思考被跳过;
7. 管理端点 `/load /unload /v1/load /v1/unload /v1/vram /config /settings` → 403 "Managed by Strata Manager" + close_connection;
8. ready 生命周期向 `NOTIFY_SOCKET` 发 AF_UNIX datagram(systemd Type=notify 配套)。

**发版规则**:v014 的 `terminal/` 必须基于"含此补丁的生产树"复制,不得用本地 upstream 快照覆盖;补丁本身应入库(建议 `patches/force-xhigh-server.py.patch`)。

---

## 2. 精确路径映射(v013 → v014 / 外置配置)

**规则:profile JSON 内所有路径保持绝对、钉死到不可变 release 目录**(`releases/v014-agentic387-m1/…`)。引擎不展开 `${VAR}`、不按 `current` 软链解析;`current` 只服务 systemd 的 `WorkingDirectory` 与 `ExecStart` 相对前缀。**外置到 `/etc/strata/production.json` 的只是"这份 JSON 的存放位置",内容仍是全绝对路径**——这是防相对路径踩坑的第一原则(§3 清单 C1)。

`run-production.json`(43 env + 全字段)→ v014 映射:

| JSON 键 | v013 现值(前缀 `/opt/strata/production/releases/v013-agentic387-c1-vision`) | v014 值(前缀 `…/releases/v014-agentic387-m1`) | 备注 |
|---|---|---|---|
| `exe` | `build-cuda13-sm86/strata` | 同结构 | c2-clean 构建产物,记录源 SHA |
| `cwd` | `terminal` | 同结构 | 相对 cwd 仅影响日志落盘等;JSON 内无相对路径依赖 |
| `tokenizer` | `data/packs/agentic387-…/tokenizer` | 同结构 | 硬链接复制 |
| `data_dir` | `data` | 同结构 | |
| `args --pack` | `data/packs/agentic387-qwen4-35b-a3b-ud-q6_k_xl` | 同结构 | 782M(dense.bin/index.txt/conversions.json/compat-bf16.json/native_experts.txt/tokenizer) |
| `args --native` / `--native-dense-gguf` / `native` / `native_dense_gguf` | `data/models/agentic387-…/trunk40.gguf` | 同结构 | **29.5G,inode 1137110 nlink=4 → 必须 `cp -al`,禁止 `cp` 复制实体** |
| `args --ple-gguf` / `ple_gguf` | `data/models/agentic387-…/ple.gguf` | 同结构 | |
| `args --expert-profile` | `data/expert-profile.bin` | 同结构 | **只读输入;inode 1137112 nlink=4,写入必须走 `expert_profile_save`,绝不可写本文件**(硬链接会污染 v011/v012/v013) |
| `args --mtp` | `data/mtp/rt` | 同结构 | 881M(dense.bin/dense.txt/experts.bin/experts.txt/draft_vocab.bin) |
| `args --spec 3` / `--mtp-window 32768` | — | 原样 | user_args 同步 |
| `expert_profile_save` | `/var/lib/strata-prod/expert-profile-v013-agentic387-c1-vision.bin` | `/var/lib/strata-prod/expert-profile-v014-agentic387-m1.bin` | **L4 状态,跨 release 迁移:切链前 `cp`(非 mv)v013 文件 → v014 名,保留自适应画像;回滚面不破坏** |
| `slot_save_path` | `/var/lib/strata-prod/sessions-v013-agentic387-c1-vision` | `/var/lib/strata-prod/sessions-v014-agentic387-m1` | 会话槽状态;迁移策略同上(cp 目录或明确弃用旧槽,二选一并记录) |
| `log` | `/var/lib/strata-prod/v013-agentic387-c1-vision.log` | `/var/lib/strata-prod/v014-agentic387-m1.log` | |
| `vision.exe` | `build-vision-cpu/bin/strata-vision` | 同结构 | manifest 条目,sha256=`1887dd38…` |
| `vision.mmproj` | `data/vision/mmproj-BF16.gguf` | 同结构 | 902M,**mode 444 + nlink=4,硬链接复制后保持 444** |
| `vision.model` | `trunk40.gguf` | 同结构 | 与 `--native` 同一 inode |
| `model_name` / `arch` / `backend` / `port` / `host` / `drafting` / `mtp` / effort 系 / `reasoning_*` / `undeclared_tool_calls` | — | **原样继承,逐键 diff 零丢失** | `host=127.0.0.1` 被 unit `--host 0.0.0.0` 覆盖,属既有事实 |
| `env`(43 键) | 含 7 个 M1 键 | v014:43 键全保留;v013 还原:剥离 7 个 M1 键(用 `.prev`) | 见 §0.3 |

**dflash2 注**:`data/dflash2/*`(213M)在 v013 `data/` 内但未被当前 profile 显式引用(draft 词表/打包权重,引擎按 `--pack`+`--mtp` 派生查找或预留);v014 用 `cp -al data/` 整目录硬链接即自动携带,无需单独映射——但**必须整目录复制而非挑选文件**,防止引擎内部相对派生路径断链。

---

## 3. 相对路径防踩坑清单(外置后 100% 兼容 `data/` 与 `/var/lib/strata-prod/`)

- **C1 变量不展开**:引擎/`strata.py` 不对 profile 值做 `${}`/`~` 展开 → `/etc/strata/production.json` 必须由 `deploy.sh` 从模板**生成全绝对路径**,禁止手工编辑引入相对值。生成后 `python3 -c "import json,os; …"` 断言所有路径字段 `os.path.isabs` 且 `os.path.exists`(存在性对 L4 路径放宽为"父目录存在或可创建")。
- **C2 venv 不可搬移**:`terminal/.venv` 的 `pyvenv.cfg` 与 `bin/` 脚本内嵌绝对路径(指向 v013 的 terminal)→ **硬链接 `.venv` 到 v014 必然断裂**。v014 staging 必须**原地重建**:`python3 -m venv terminal/.venv && pip install -r …`(或 `uv venv`);`ExecStart` 经 `current/terminal/.venv/bin/python` 走软链,per-release venv 天然兼容。
- **C3 硬链接保 inode**:`data/` 用 `cp -al`(同 fs 已验证)或 `rsync -aH`;复制后抽查 `stat -c '%i %h'` 与源一致(trunk40=1137110/4、expert-profile=1137112/4、mmproj nlink+1)。**禁止**对硬链接文件做原地写入(任何 release 写 `data/` 内文件 = 污染全部共享方);`data/` 内除 `run-production.json`(已外置)外一律视为只读,v014 staging 后 `chmod -R a-w data/`。
- **C4 状态读写分离**:`--expert-profile`(读,release 内)与 `expert_profile_save`(写,L4)必须保持两个不同路径;`slot_save_path`、`log` 同理只落 L4。`/var/lib/strata-prod` 属 `strata-prod:0700`(StateDirectory)→ 迁移文件须以 strata-prod 身份或 root `cp` 后 `chown strata-prod`。
- **C5 `current` 软链不是路径解析锚点**:profile 钉死 `releases/v014-…` 绝对路径后,切 `current` 软链**不会**改变引擎读的文件;回滚 = 改软链 + 重写 `/etc/strata/production.json` 指回旧 release + operator 重启服务,三步缺一不可(只切软链 = 配置仍指 v014,半切状态必炸)。
- **C6 cwd 与 ProtectSystem**:`WorkingDirectory=current/terminal` + `ProtectSystem=strict` → 服务视角 `/opt` 只读是既有保护;战役期写入均为 root 外部操作。v014 的 `data/` 只读化(C3)与之同向,无冲突。
- **C7 NOTIFY_SOCKET**:server.py 补丁在 ready 时向 `NOTIFY_SOCKET` 发 datagram → unit 必须保持 `Type=notify` + `NotifyAccess=main`;外置配置不得改变 ExecStart 的 argv 顺序(`--profile` 路径换成 `/etc/strata/production.json` 即可,其余原样)。
- **C8 env 对账**:切换前后 `systemctl show strata-swift -p Environment` + 新 profile `env` 键 + drop-in 三方对账,总数必须 = 43+11(v014)或 36+11(v013 还原,剥离 7 个 M1 键);任何一边多/少即 FAIL。
- **C9 不可列目录的盲区**:`/var/lib/strata-prod` 需 operator 确认 V7 项后才算校验完成;脚本不得以"目录空"作为通过条件。

---

## 4. 校验项(release.sh / deploy.sh 的 gate 清单)

| # | 校验 | 命令/方法 | 通过标准 |
|---|---|---|---|
| V1 | 源 SHA 记录 | 二进制无 Git SHA(仅 `STRATA_VERSION="0.1.77"`,CMakeLists.txt:37)→ manifest 记录构建源 `git rev-parse HEAD`(战役树 `dafcac4` / 本地仓 `8e2bfaf` 对应关系)+ `BUILD.json`(build_cuda_linux.sh:88 同机制) | manifest 含源 SHA 字段 |
| V2 | 二进制哈希 | `sha256sum build-cuda13-sm86/strata` 写入 `manifest.v014.sha256`;`sha256sum -c` | 4/4 OK(strata、strata-vision、mmproj、production.json 模板) |
| V3 | 构建参数对账 | `ninja -v`/`compile_commands.json` 与 `docs/CMakePresets.prod-sm86.json` 描述比对:`-DSTRATA_VERIFY_MAX_T=8`、`sm_86`、q4_lite defines 全量 | defines 集合一致 |
| V4 | 几何自检 | `strata --version` / 启动日志 geometry 行 | `q4_lite`、`arch=qwen4exp_q4_lite`、CUDA backend |
| V5 | 硬链接完整性 | `stat -c '%i %h %s'` 抽查 §2 表 | inode/nlink/size 与源一致 |
| V6 | venv 可用 | `current/terminal/.venv/bin/python -c "import sys; print(sys.prefix)"` | prefix 指向 v014 自身 terminal |
| V7 | L4 状态迁移 | operator:`/bin/ls -la /var/lib/strata-prod/` 确认 `expert-profile-v013-*.bin`、`sessions-v013-*` 存在且已 cp 为 v014 名 | 文件存在、属主 strata-prod、大小一致 |
| V8 | 服务健康 | 切链+重启后(操作红线内由 operator 执行):`curl -sf http://127.0.0.1:8080/health`;journal 无 ValueError/force-xhigh 拒绝;PP 行出现 `reading the prompt (batched)` | 200 + 日志正常 |
| V9 | 回滚演练 | `deploy.sh --to v013` 干跑(只生成配置与软链计划,不执行) | 计划正确 |
| V10 | 磁盘余量 | staging 前 `df -h /opt`(硬链接方案增量应 <1G;若退化为实体复制需 ≥50G,当前 116G 勉强但禁止) | 余量 > 5G |

---

## 5. tools/release.sh / tools/deploy.sh 草案要点

**release.sh**(operator 执行;本清单只定义步骤,不代跑):
1. 前置:工具链检查(git/cmake/ninja/nvcc/**ccache**——远端当前缺 ccache,`~/.local` 用户级安装一次即可,无需 sudo)、`df` 余量、源树 `git status` 干净、记录源 SHA(V1)。
2. 构建:`cmake --preset prod-sm86 && cmake --build --preset prod-sm86`(SSH cpuset 下 -j2;完整核经 `systemd-run -p Slice=qwen4.slice`)。
3. Staging:`releases/v014-agentic387-m1/` ← `cp -al` v013 的 `data/`(排除 `run-production.json`)、`engine/`、`python/`、`terminal/`(**排除 `.venv` 与 `__pycache__`**);换入新 `strata` 二进制与 `strata-vision`;**原地重建 venv**(C2);`chmod -R a-w data/`。
4. 配置生成:从模板渲染 `/etc/strata/production.json`(§2 映射,全绝对路径,C1/C8 断言);旧文件备份为 `/etc/strata/production.json.bak-<ts>`。
5. manifest:`manifest.v014.sha256` + 源 SHA + 构建参数摘要(V1–V3)。
6. 切链:`ln -sfn releases/v014-agentic387-m1 current`(原子);**脚本到此为止,不重启服务**(红线)。
7. 提示 operator:重启 + V8 校验。

**deploy.sh**(回滚):
1. 入参:目标 release 名(v013 或任意历史版)。
2. 还原对应 profile(从该 release 的 `data/run-production.json` 或 `/etc/strata/production.json.bak-*`)→ 写 `/etc/strata/production.json`。
3. `ln -sfn <目标> current`;提示 operator 重启;V9 干跑校验。
4. 若 v013 处于污染态(§0.2),先执行还原:`cp strata.prev strata && cp run-production.json.prev data/run-production.json && sha256sum -c manifest.c1.sha256`(4/4 OK 才允许回滚指向它)。

**v014 不可变约束**:发布后 `releases/v014-agentic387-m1/` 整树 `chmod -R a-w`(operator);任何修复 = 发 v015,禁止原地改。

---

## 6. 执行顺序总览

```
① 还原纯净 v013(.prev 回名,manifest 4/4)          [operator, 可立即]
② 远端装 ccache(用户级) + clone strata-qwen4        [operator]
③ 本地仓补:force-xhigh server.py 补丁入库 patches/   [本机, 暂不 push]
④ v014 构建(preset prod-sm86)→ staging → manifest    [operator, qwen4.slice]
⑤ /etc/strata/production.json 生成 + 断言(C1/C8)     [operator, root]
⑥ L4 状态迁移(V7)→ 切 current 软链 → operator 重启   [operator]
⑦ V8 健康校验 → 宣布 v014 上线;v013 转只读归档       [operator]
```
