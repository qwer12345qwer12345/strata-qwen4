# OPTIMIZATION_BACKLOG — strata-qwen4 优化作战图（单源）

> 更新：2026-12-21 · 里程碑 M1（tag `m1-c2-gdn-qsa`）· 本文档是长期维护的唯一入口：只记结论与锚点，不堆历史日志。证据原文见 `history` 与 `patches/perf/`。
>
> **v0.14.0 记账（2026-12-22）**：`#29 ExpertPool::drain()` ↔ `wait_parked()` 活锁根治（`host_mu_` 18 行最小修复，25,000+ 轮双 host 并发压测通过）与规范化 FHS/cgroup v2 软优先发版基建（`tools/release_v014.sh` / `deploy_v014.sh` / `rollback_v013.sh` + `prod-sm86` preset + `/etc/strata/production.json` 外置）已合入 `main`，tag `v0.14.0`；生产切换待操作员手动执行 deploy。
>
> **v0.15.0 记账（2026-12-22）**：合入 `STRATA_SM86_Q6K_FAST=1`（默认关闭）—— v12-B 常驻 MoE `UD-Q6_K_XL` 直读核（`moe_q6k_sm86.cuh` 新文件 + `iq_kernels.cu/.hpp`/`verify.cpp:4064` 共 13 行守卫增量）：GU `gu_stream_q6k<256,32,64,true,2>`(T=1, 64r)/`<256,16,64,true,4>`(T≥2, 64r) + down `direct_q6<128,16,true,48,true,2>`(48r) `REG_MAX_N=2` 全寄存器 RegAct 缓存（顺序累加防 FMA 收缩，与 `Split<14>::apply` 比特等价）；`g_arrivals[64*16]` 4 KB 自复位原子计数（后到 CTA 清零，resident 去 per-launch memset）；0 新增常驻 VRAM（复用 mode-8 scratch 分区）。20E NCU：GU 49.22 µs（纯读 45.57 的 92.6%）、down 26.40 µs（纯读 25.57 的 96.8%），全核 0 spill / STACK=0 / LOCAL=0。4-Turn CUDA Graph ABBA（`b51abce`，生产 43+11 env，`answer_room=False` 长答案口径）：T2+T3 wall −7.0%（−0.416 s，4/4 成对全胜）、decTPS 194.1→210.6（+8.5%）、GPU-reach 5.96→5.70 ms/w（−0.26，4/4 分离；T2+T3 子集 −0.31）、hit% −0.45pp、PeakVRAM +2 MiB。冠军存档 `exp/moe-q6k-v12` @ `b51abce`；探针分支 v11/v13/v14 均证伪（§5 锚点）。发版基建：`tools/release_v015.sh` / `deploy_v015.sh` / `rollback_v014.sh`（tag `v0.15.0`，生产切换待操作员手动执行）。

## 0. 基线锚点

- 硬件/系统：RTX 3080 12GB（SM86 · 70 SM · 912 GB/s · 6 MB L2）· 270K 上下文 · DDR5-6000 · CUDA 13.5
- 模型：`agentic387-qwen4-35b-a3b-ud-q6_k_xl` · 2,772 专家槽（6.66 GiB）· n_embd 2048 · n_ff 512（hb=16）
- Turn 1 基线（`c2-b2b3/runs/b2b3_all`，M1 全开关生效）：**12.37 ms/w** = GPU-reach 5.99 + host 4.38 [CPU 3.80] + draft 1.21 [GPU 0.88 + host 0.33] + stage/adapt/commit 0.20

## 1. 已封板 M1

| 组件 | 内容 | 实测 | 生效开关（精确名） |
|---|---|---|---|
| HC fold | T=3/4 并入 T≤2 折叠路径 | ~130 µs/w | `STRATA_HC_SM86_FOLD=1` |
| 2B-1 | Route/Plan/Doorbell | ~240 µs/w | `STRATA_FUSE_ROUTE_DOORBELL=1` |
| 2B-2 | QSA 10 层 | 200 µs/w；T=8 307–388 µs/w | `STRATA_QSA_TOPK_FAST=1` `STRATA_QSA_RESOLVE_FAST=1` `STRATA_QSA_MERGE_FUSE=1` |
| 2B-3R | GDN 30 层 3A+3B | 209–233 µs/w；T=8 744.5 µs/w | `STRATA_GDN_FUSE_STEP=1` `STRATA_GDN_PAIR_PROJ=1` |

- 封板锚点：2B-2 = `fe1672b6b3f688af654dccb820e6c9955b973c37214b4f16abe1f48490b92a82`（`patches/perf/0042-c2-2b2-qsa-ten-layer.patch`）；2B-3R = `a67cfdff31a3c49aadfca4980f696659afbbd660327041e868ef31321cbaad44`（`patches/perf/0043-c2-2b3r-gdn-pair-proj.patch`）。远端封板记录：`/home/pc/v013tmp/c2-clean/SEALED_BASE.txt`（M1 seal 2026-12-21T20:57:26+08:00）。
- 生效层结论：`run-production.json` 的 `env` **覆盖** systemd 单元 `Environment=`（`serve/server.py` `child_env()`：先 `dict(os.environ)` 再 cfg env 覆盖；offline 策略最后、不可被配置移除）。M1 开关一律写入 JSON env 层。**2026-12-21 核实（纠偏①）**：JSON env 实为 **43 键**，systemd 单元+drop-in 实为 **11 键**（含 `HOME`；bench 子进程丢 `HOME` → 10 键），**两层零重叠** —— "覆盖"语义只在两层出现同名键时才发生，当前生产不存在同名键。（config sha `dafb8172…` 全窗口未变。）
- 生产开关自证行（stderr，供部署校验 grep）：`STRATA_HC_SM86_FOLD=1 active`（fused_gr.cu:4723）、`STRATA_FUSE_ROUTE_DOORBELL=1 active`（verify.cpp:3821）、`STRATA_QSA_TOPK_FAST=1`（qsa_select.cu:4251）、`STRATA_QSA_RESOLVE_FAST=1`（kv_stream.cu:560）、`STRATA_QSA_MERGE_FUSE=1`（verify.cpp:3633）、`STRATA_GDN_FUSE_STEP=1 active`（verify.cpp:2853）、`STRATA_GDN_PAIR_PROJ=1 active`（verify.cpp:2576）。
- 部署/回滚脚本（仅手动执行）：`/home/pc/v013tmp/c2-clean/deploy_m1_prod.sh`、`rollback_m1_prod.sh`（755，`bash -n` 通过；`SKIP_SWITCHES="STRATA_X"` 单开关二分）。

## 2. Tier 0 — 零写核 / 低成本速查（均已有源码结论）

| # | 项 | 结论 / 入口 |
|---|---|---|
| ① | `--pool-workers` 19→13/P-core 扫参 | 生产 args `--pool-workers 19`（run-production.json）；纯参数扫描，零代码。**2026-12-21 ABBA 已测（单变量，M1 生产同款）**：13 = +0.36 ms/w（负收益）；10 = +0.07 ms/w（噪声内中性，hit% 85.4 最高）→ **保持 19**。拓扑核实：`lscpu -e` = 8 P-core（CPU 0-7，5.4-5.5 GHz）+ 16 E-core（8-23，4.7 GHz）无 SMT；`taskset 0-19` = 8P+12E；20-23 已被 system/user.slice cpuset 生产预留排除。"纯 P-core"（taskset 0-7 + 8 workers）超出单变量范围（改动生产 CPU 绑定），未测 |
| ② | `STRATA_DMA_BATCH=2` vs adaptive overlap 互斥 | **互斥真实且有意**：`generate.cpp:16248`（`dma_batch_mode()!=0` → "not with STRATA_DMA_BATCH"）。DMA_BATCH 覆盖专家 blob 上传（`verify.cpp:6170-6190`：mode0 逐专家 `cudaMemcpyAsync` vs mode≠0 单次 `cudaMemcpyBatchAsync`，midhatn #807/F12；批量提交失败即 abort，flag B 不得放行未拷贝权重）；overlap 覆盖 adapt 换槽副本落位（`STRATA_ADAPT_OVERLAP=1`，`generate.cpp:2365`，#2010 opt-in）。二者重排同一 copy/flag 流水线，互斥是 flag-B 序保证下的保守设计 → **保持互斥**；两开关本就独立，可分别 A/B（生产已 `STRATA_DMA_BATCH=2`）。**2026-12-21 实测（纠偏⑤下半 + 新门）**：DMA_BATCH=0 单变量 = −0.39 ms/w（负收益）；DMA_BATCH=0+OVERLAP=1（显式 LAG=1/NOWAIT=0）与 +RESIDENT=1 均被拒，自证行 `STRATA_ADAPT_OVERLAP=1 is off: the device-planned layers (STRATA_VERIFY_DEVICE_PLAN) are on` —— **生产二进制门链 = dma_batch → adapt_lag/nowait（二进制默认 ≠1，比 12-19 本地镜像新）→ device-plan（生产=1）→ resident**，overlap 在当前生产构建**双重不可达**（除非关 `STRATA_VERIFY_DEVICE_PLAN`，非单变量）。ovl 臂 aw=0.68-0.76 ms/w（base 0.033）= 无批量+无 overlap 时 adapt-wait 爆炸 → **维持 DMA_BATCH=2，overlap 结案不再试** |
| ③ | `vhead_bitplane_argmax` 状态核查 | 定义 `vhead_bitplane.cu:1034`，调用 `verify.cpp:4497/4517`。**生产未启用**：自动路径要求 `STRATA_BW_Q4` 激活且 VRAM≥28 GiB（`vhead_bitplane.cu:922-943`），3080 12GB 不满足；`STRATA_VHEAD_BITPLANE=1` 可强开（cc86≥80）。启用条件 `verify.cpp:4405`：`bitplane() && T≤16 && (type==8∨type==14∨T≥4) && !STRATA_LOGITS_DUMP`。**额外复制而非原地**：原权重保留（`raw_w` 引用），另分配 hi=`n_out*n_in/2` + d=`n_out*n_in/16` + rho=`n_out*8*2`（注释 3.8 MiB）→ 515 MiB Q8_0 头约 **+277 MiB**（hi 243 + d 30.4 + rho 3.8） |
| ④ | `--kv-resident 16384→8192/4096` + `--kv k8v4` 腾显存换槽 | +33~65 槽；参数均在 run-production.json（现 `--kv int8 --kv-resident 16384`）。**2026-12-21 ABBA 已测**：8192 → slots 2806（**+34，与预测 +33 吻合**），4096 → 2823（**+51，与 +50 吻合**）；但 KV 流式命中 96.8%→91.3%/83-85%，RAM 读 3.5→9.8/17.8 GiB（累计），ms/w +0.59/+0.28 → **槽位收益被 KV miss 吃掉，净负，保持 16384**。（kv-resident 仅 argv，无 env 等价；clamped ≥4096 非 Metal，三档均生效） |

## 3. Tier 1 — Codex 架构 + `kernel-iter` 扫核（大鱼）

### 3.1 GPU 常驻 MoE `UD-Q6_K_XL` 核：2.82 ms/w = `native_gu_fused` 1,833 µs/w + `native_down_lds` 989 µs/w

病历（`src/kernels/cuda/iq_kernels.cu`；**14 = Q6_K** 核实：`kTypeQ6_K=14`（`fused_tile_rule.hpp:130` 等），dispatch `case 14` 受 `#ifdef STRATA_Q6K_EXPERTS`（构建 `-DSTRATA_Q6K_EXPERTS=1`）；生产几何 n_embd 2048 / n_ff 512）：

| 核 | 定义 | grid / block | 动态 SMEM | 寄存器（ptxas, sm_86） |
|---|---|---|---|---|
| `native_gu_fused_kernel<TG,NT,SKIP_HOT,NV64_SUB16,SUB16_64,STRIDED>` | iq_kernels.cu:7329（group 7149） | `(n_ff/32, cap_groups)` / 256（NT512 仅 cc12.0/8.9 默认开，3080=256） | `LDS_NT(4)*(n_embd/32)*sizeof(block_q8_1)`=9216 B（静态另有 1024 B `res[LDS_NT][64]`） | 标准 80；SUB16_64 120；STRIDED 80；NT512 64 |
| `native_down_lds_kernel<TD,NT,SKIP_HOT,NV16_SUB8,HALO_SUB512,STRIDED>` | iq_kernels.cu:7095（group 6841） | `((n_embd+LDS_RB-1)/LDS_RB, groups)`，LDS_RB=64 / 256 | `LDS_NT*(n_ff/32)*36`=2304 B | 64（HALO_SUB512/STRIDED 变体带 16–20 B spill） |

- 调度器 `native_expert_grouped`（iq_kernels.cu:7838，sh9 变体 7781）；调用方 `q36_engine.cu:2978/3000/3180/3276`。门控：`em0==8`（`STRATA_EXP_MODE=8`）∧ `!nib_layout` ∧ `had_block==0` ∧ `n_embd≤4096` ∧ `n_ff%32==0`；`strided_q6 = compact ∧ exp_mode==8 ∧ gu_type==14 ∧ sm86_q6k_down_clean_ok`（Q6_K 专属 grid-stride）。
- 激活流：`xq_`（Q8_1）→ gu_fused → `hq_`（Q8_1 中间）→ down_lds；PDL 启动（`launch_pdl`/`pdl_trigger`/`pdl_wait`）；`LDS_NT=4` 条目同时驻留 LDS。
- **与 `STRATA_SM86_Q6K_DOWN_CLEAN` 关系**（Audit W7，iq_kernels.cu:4844-4875）：模式 1=16 个 q8_1 块经 SMEM staging（默认回退）/ 2=直读 / 0=关；3、4=phase-2 视作关；`STRATA_SM86_Q6K_DOWN_SWAR`=`__vsubss4`→`q6_sub32_exact` 实验（E05）。**2026-12-21 核实（纠偏②上半）**：生产 Q6_K down 路径 = **mode-8 LDS**（engine.log 自证 `strata Q6_K: selected native_down_lds_kernel mode=8 groups=8`，print iq_kernels.cu:8232；`lds_down_ok` 门 ~8218）；`sm86_down_q6k_clean_kernel`（iq_kernels.cu:4881，clean_ok 门 4975-5003）**只在 mode-8 不合格时拦截**（注释 8307："Even an inherited CLEAN=1 must leave an eligible mode-8 launch intact"）→ **`CLEAN=1` 是回退核而非生产路径**；历史 Q6_K 优化在 M1 生产路径上 **100% 在位**。
- **2026-12-21 核实（纠偏②下半，sh9）**：`native_expert_sh9_enabled()` 仅在桌面 sm_120/#8211 部件自动开（iq_kernels.cu:7724-7757）→ **`gu_fused_sh9<14>` 的 48 B spill store / 76 B spill load 在 SM86 为死码**，勿修。
- **2026-12-21 核实（纠偏③，W64 TC 与 Q6_K）**：`moe_tc_kq_w64.cuh` **已支持 Q6_K** —— `moe_w64_tc_type_ok` 含 `kW64TcQ6K`（702-708，`#ifdef STRATA_Q6K_EXPERTS` 下）；但整文件受 `STRATA_VERIFY_MAX_T > 8` 门控（moe_tc_kq_w64.cuh:17；**生产构建 =8 → 死码**），且 `launch_moe_w64_tc_kq` 要求 `cap_entries∈[256,4096]`（modes 2/4/6 需 ≥384）、n_embd/n_ff %256==0、T≥32/48 阈值；sm_86 自动派发关闭（mode 5 自动仅桌面 sm_120；需显式 `STRATA_MOE_W64_TC=1..7`）。**Q6_K TC 路径"已存在但被三重门控"，非"缺失"** —— Codex 出架构方案前先解门（VERIFY_MAX_T / cap_entries / sm86 显式派发）。
- **2026-12-21 生产两核 NCU 病历（expdec_bench q6k14，EXP_MODE=8 CLEAN=0，NCU 2026.4，SM86）**：`native_gu_fused_kernel<14,256,0,0,0>` grid(16,20,1)×256：**59.0-63.6 µs**，DRAM R 34.51 MB + W 1.8-1.9 MB，有效 **584-615 GB/s**（830 持续上限的 70-74% / 912 峰值的 64-67%），lts 35.5 MB，warps_active 41.6-44.0%（理论 50%，**regs 80 → 3 blk/SM 限制**，smem 限 5/block 限 16），waves 1.52，stalls long_scoreboard 5.73-5.76 ≫ math 0.59 > barrier 0.32 > mio 0.15。`native_down_lds_kernel<14,256,0,0,0>` grid(32,20,1)×256：**32.3-35.2 µs**，DRAM R 17.25 MB + W 1.9 MB，有效 **547-592 GB/s**，lts 19.3-19.9 MB，warps_active 56.4-58.8%（理论 67%，**regs 64 → 4 blk/SM**），waves 2.29，stalls long 3.47-3.58 + math_pipe 1.14-1.15 > mio 0.48 > barrier 0.27-0.29。**两核同为寄存器限制占用 + long-scoreboard 访存延迟受限**；gu+down DRAM 合计 51.75 MB ≈ bench 自记账 51.6 MB/call ✓；T3 与 T4 DRAM 字节相同 → **跨 launch L2 权重复用成立**（T 增大不增 DRAM）；`l1tex__data_bank_conflicts` 计数器 NCU 2026.4 对本度量集/SM86 不提供。
- **2026-12-21 路由统计（STRATA_ROUTE_DUMP，base 臂 40 层 × ~427 窗 × 4 turn = 68,280 行；sum(rows)=n_tok×8 全类精确校验）**：真实 T3 窗（91% 窗 n_tok=3）唯一专家/层窗 **17.43**（max 24，每层均值 16.2-22.9），窗内重复抽取 6.57 次/窗（= iid 期望的 **6.8×** → 路由有强时域局部性）；cnt 直方图 **1: 70.5% / 2: 21.2% / 3: 8.3% / 4+: 0.0%**；resident/miss 份额 78.8%/21.2%；专家流行度：256/256 全观测，top10 = 6.78%、top100 = 50.13%（中度偏斜）。T=8 模拟（流行度 bootstrap + 按真实 T3 碰撞率 q=0.25 校准）：唯一 **43.7**，**cnt=1 72.1%** / 2: 17.9% / 3: 5.8% / 4+: 4.2%（iid 下界：唯一 57.4，cnt=1 89.2%）。**结论：T=3..8 全程 cnt=1 主导（70-89%），窗内复用（cnt≥2）11-30% 且不随 T 上升 → 小窗走高占用 DP4A 流式（吃 L2 跨 launch 复用）；Hot/Cold 分裂 INT8 TC 只对跨窗常驻热集（top100=50% 命中、resident 78.8%）有意义，对窗内路径不划算。**
- 与 `STRATA_EXP_MODE=8` 关系：`moe_w64_tc_mode`（`moe_tc_kq_w64.cuh:708-770`）仅在 `exp_mode()==8`（默认/自动）时自动派发 W64 TC 家族；显式 `STRATA_EXP_MODE≠8` 禁自动。EM8 同时是 native gu_fused/down_lds 的门控值。
- **瓶颈诊断**：Q6_K 解码为**纯 DP4A、无 INT8 TC**（`__vsubss4(vil|vih,0x20202020)` 解包 + 每子块 2×dp4a，lane 映射 `iqs=lane, k=lane+32*kbx`，warp_sum 蝶形 16..1；TC 只存在于独立 w64_tc 家族，sm80+ opt-in）。W5 NCU（3080）：`down_multi<14>` T=1 28.51 µs vs `down<13>` 14.21 µs，Block Limit Registers 3 vs 6，占用 45.6% vs 85.45%，DRAM SOL 34.15% vs 55.49% —— **+19% 字节（420 vs 352/行）不是主因，寄存器预算才是**。`gu_fused_sh9<14>` 变体有 48 B spill store / 76 B spill load（需修）。
- **结构级升级空间（ninfer 思路）**：宽列合并、多行复用输入、降寄存器提占用、INT8 TC 路径（对齐 w64_tc 家族或新 TC 核）。**分流**：骨架/TC 路径 → Codex；block/SMEM/LDS_NT/行数纯扫参 → `kernel-iter` 快筛。

### 3.2 GDN 尾矿两分收割

- O 段 `pair_dp<1/2>`（695–700 GB/s）：已接近带宽墙附近，接 `kernel-iter` 纯扫参榨最后几个百分点。
- O/F 段 `pair_tc`（T=3,4,8）：warps 30%、barrier 25–32%、T=8 1,023 次 bank 冲突 → 等 Codex 额度恢复出架构方案（重排/分块消 barrier 与冲突）。

### 3.3 `dense_i8_tc`（1.93 ms/w）与 HC Q4 对（~1.0 ms/w）

NCU 摸底（占用/DRAM SOL/寄存器）后再定优化方向；生产已有 `STRATA_DENSE_I8_TC=1`（MIN_T=3, MIN_OUT=1024）与 `STRATA_HC_Q8_Q4=1` 基线。

### 3.4 `lm_head`（515 MiB Q8_0）原地 Bit-Plane 无损剪枝 + L2 持久化上界表

- 原地剪枝（区别于 §2③ 的 +277 MiB 额外复制方案）：严禁双份复制吃显存。
- SM86 L2（6 MB）`cudaAccessPolicyWindow` 持久化上界表（hitRatio/num_bytes 按 6 MB 上限内标定）。

## 4. Tier 2 — 系统重叠与投机乘法器

| # | 项 | 要点 |
|---|---|---|
| ① | adapt worker 拒收草稿热度净化 | **已证实被拒草稿计入热度**：热度在 verify 窗口 dispatch 时累加（`expert_source.cpp:5554` 逐条目 +=1.0；`5579` 窗口去重路径），先于验收、无拒收回滚；adapt 换槽 = 热度快照（`generate.cpp:16533`）×衰减（`16535`）。→ 在 adapt worker 侧按验收过滤。既有部分缓解：`STRATA_ADAPT_WINDOW_HEAT=1` 窗口内 distinct 去重。**2026-12-21 核实（纠偏④）**：`STRATA_ADAPT_WINDOW_HEAT` 生产当前为 **0/未设**（JSON 43 键 + systemd 11 键均无）。**ABBA 复核（base,heat,heat,base）**：heat=1 三 run 合并 vs base 三 run：ms/w 12.395 vs 12.382（**±0.1%，无净效应**；w1 单样本 −2.8% 未复现，w2 heat 臂含一次 stage=1.133/T4=152 TPS 污染轮）；一致的真实机制效应 = swaps/w −5..9% + CPU/layer −3..8%，但不转化为 TPS → **维持关闭**（与 campaign-1 证伪一致） |
| ② | 层间 Pre-GDN 预路由 + 8–16 槽独立暂存环 | 不污染主 LRU；DFlash2 `T=8` 多命中批量 PCIe 预拉 |
| ③ | draft 主机发射开销压缩 | 0.33 ms/w（Turn 1 draft 1.21 中的 host 份额） |
| ④ | DFlash2（`T=8`）微调对齐 | `K × min-p` 校准 + ngram/suffix copy（按负载开关；生产 `--spec 3`、`STRATA_MTP_ATTN=3`） |
| ⑤ | 磁盘级会话水合 & Prefill `gdn_tc.cuh` | sm_86 97.8 KB SPLIT |
| ⑥ | 有损可选档 | `rk4v4` / `G=0.5`，默认永关 |

## 5. 已存在 / 已证伪清单（带条件）

**已存在（勿重复造）**：GPU 采样 · `cudaMemcpyBatchAsync`（`STRATA_DMA_BATCH`，生产=2）· L3 top-4 预取（`STRATA_L3_PF_TOP=4`）· MTP 106K Q4_0 草稿头（`STRATA_MTP_Q4_HEAD=1`、`STRATA_MTP_EXPERTS_Q=q4k`）· `--kv-resident`（非丢上下文缺陷版本）。

**已证伪 / 负收益（带条件）**：GDN 零 `hb` 重算（负收益）· GDN 拆并发全融合（负收益）· adaptive overlap 默认开（RTX 5070 -2.6%、RTX 5090 Laptop -21% 回归 → #2010 改 opt-in）· NT512 在 cc≠12.0/8.9 默认关（未测卡型不自动开）。

**Q6_K 常驻直读核路线证伪锚点（2026-12-22，`bench_q6k` 同场双向 20E，冠军 = AoS `v12-B`；细节：`SUMMARY_v13.md`/`SUMMARY_v14.md` @ 探针分支）**：
- `v11`（105-word SMEM 暂存使 GU MIO 翻倍 `3.09→6.05`；`down` `out_s` 合并写虽 8× 降 ST 但 L2 已吸收写扇区，额外屏障净亏）；
- `v13`（Matrix-Wide SoA 拆 4 平面相隔 512–832 KB，撕裂 DRAM Row Buffer 且多指针挤穿 `down` 48-reg 悬崖、重排 100.8 µs/专家）；
- `v14`（Tile32-Local SoA 虽做到 48-reg 与 3.92 µs/专家原地重排，但实证 MIO 已被 DRAM 延迟掩盖、单指针 IMAD 拉高 `down` math 停顿 `0.58→1.07`、换槽重排税无法摊销——确认 AoS `v12-B` 已达实用天花板）。

**方案 A 锚点（2026-12-21 c2 战役，两案均未采纳/未实现，登记防重查）**：
- ① **`STRATA_FUSE_HITS` CUDA 移植 → 未采纳**：fused combine 移植后实测 Δ−0.18 ms/w，低于同配置噪声底 ~0.2 ms/w（§6 方法学铁律）；decTPS 与 normTPS 两口径矛盾、Turn-1 SHA 跨窗口分叉（DraftPolicy 时序漂移，HANDOFF_CAMPAIGN2 同陷阱）。锚点：远端 `/home/pc/v013tmp/c2-b2a/b2a.patch`（FUSE_HITS 自证行 + `mtp.hpp` `draft_long_begin/finish` 拆分；目录含 154 行生产同款 `commands` 与 `build.log`）。
- ② **`sh_reuse_q8`（shared-expert Q8_1 零拷贝复用）→ 未实现（死码依赖）**：门控 `engine/src/core/verify.cpp:3944`（快照行号；战役树 `verify.cpp:3701`）要求 `n >= 9` ∧ `shared_expert_w64_tc_enabled()`；生产 `STRATA_VERIFY_MAX_T=8` 使窗口行数 ≤8，且 w64_tc 家族整文件受 `src/kernels/cuda/moe_tc_kq_w64.cuh:17` 的 `VERIFY_MAX_T > 8` 门控（§3.1 纠偏③）→ 生产构建中该路径恒为死码，启用须先解窗宽门。锚点：`c2-b2a/engine/src/core/verify.cpp`。

## 6. 2026-12-21 Tier-0 ABBA 附注（M1 生产同款 `c2-clean/strata` + 生产 43+11 env，`agent_bench_c2t.py` 4-turn `answer_room=False` 长答案口径，单变量）

- **结论行（全部保持现状）**：`WINDOW_HEAT=0`（§4①）· `--pool-workers 19`（§2①）· `--kv-resident 16384`（§2④）· `STRATA_DMA_BATCH=2` + overlap 不可达（§2②）。
- **方法学铁律（本次实证）**：Turn-1 SHA **仅同窗口内可比** —— 跨窗口 base 出现两个吸引子（`070d586f` vs `66e6d9ee`，DraftPolicy 时序漂移，HANDOFF_CAMPAIGN2 已知陷阱）；同窗口内同配置 SHA 稳定（w2-base=w2-base2=`66e6d9ee`，heat1=heat2，ovl1=ovl2）。同配置 run 间噪声底 ~0.2 ms/w（1.6%）→ 小于此的"获胜"一律不采信。
- **NCU/路由/重叠门三项新证据已并入 §3.1/§2②**（纠偏②③⑤ + NCU 病历 + 路由 cnt 直方图）。
- 证据：`/home/pc/v013tmp/c2-tier0/`（metrics-all.json 14 臂、ncu/*.csv、route-dumps/base-t0.txt、window{,2}.log）；生产恢复验证 active + /health 200（:8080）+ config sha 未变。
- 窗口脚本必须经 `sudo systemd-run --unit=… -p Slice=qwen4.slice --setenv=SUDO_PW=… /usr/bin/bash window.sh` 启动：SSH 会话落在 system/user.slice cpuset=20,23（生产预留），`taskset -c 0-19` 在该 cpuset 下 EINVAL。
