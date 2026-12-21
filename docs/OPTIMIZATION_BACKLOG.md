# OPTIMIZATION_BACKLOG — strata-qwen4 优化作战图（单源）

> 更新：2026-12-21 · 里程碑 M1（tag `m1-c2-gdn-qsa`）· 本文档是长期维护的唯一入口：只记结论与锚点，不堆历史日志。证据原文见 `history` 与 `patches/perf/`。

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
- 生效层结论：`run-production.json` 的 `env` **覆盖** systemd 单元 `Environment=`（`serve/server.py` `child_env()`：先 `dict(os.environ)` 再 cfg env 覆盖；offline 策略最后、不可被配置移除）。M1 开关一律写入 JSON env 层。
- 生产开关自证行（stderr，供部署校验 grep）：`STRATA_HC_SM86_FOLD=1 active`（fused_gr.cu:4723）、`STRATA_FUSE_ROUTE_DOORBELL=1 active`（verify.cpp:3821）、`STRATA_QSA_TOPK_FAST=1`（qsa_select.cu:4251）、`STRATA_QSA_RESOLVE_FAST=1`（kv_stream.cu:560）、`STRATA_QSA_MERGE_FUSE=1`（verify.cpp:3633）、`STRATA_GDN_FUSE_STEP=1 active`（verify.cpp:2853）、`STRATA_GDN_PAIR_PROJ=1 active`（verify.cpp:2576）。
- 部署/回滚脚本（仅手动执行）：`/home/pc/v013tmp/c2-clean/deploy_m1_prod.sh`、`rollback_m1_prod.sh`（755，`bash -n` 通过；`SKIP_SWITCHES="STRATA_X"` 单开关二分）。

## 2. Tier 0 — 零写核 / 低成本速查（均已有源码结论）

| # | 项 | 结论 / 入口 |
|---|---|---|
| ① | `--pool-workers` 19→13/P-core 扫参 | 生产 args `--pool-workers 19`（run-production.json）；纯参数扫描，零代码 |
| ② | `STRATA_DMA_BATCH=2` vs adaptive overlap 互斥 | **互斥真实且有意**：`generate.cpp:16248`（`dma_batch_mode()!=0` → "not with STRATA_DMA_BATCH"）。DMA_BATCH 覆盖专家 blob 上传（`verify.cpp:6170-6190`：mode0 逐专家 `cudaMemcpyAsync` vs mode≠0 单次 `cudaMemcpyBatchAsync`，midhatn #807/F12；批量提交失败即 abort，flag B 不得放行未拷贝权重）；overlap 覆盖 adapt 换槽副本落位（`STRATA_ADAPT_OVERLAP=1`，`generate.cpp:2365`，#2010 opt-in）。二者重排同一 copy/flag 流水线，互斥是 flag-B 序保证下的保守设计 → **保持互斥**；两开关本就独立，可分别 A/B（生产已 `STRATA_DMA_BATCH=2`） |
| ③ | `vhead_bitplane_argmax` 状态核查 | 定义 `vhead_bitplane.cu:1034`，调用 `verify.cpp:4497/4517`。**生产未启用**：自动路径要求 `STRATA_BW_Q4` 激活且 VRAM≥28 GiB（`vhead_bitplane.cu:922-943`），3080 12GB 不满足；`STRATA_VHEAD_BITPLANE=1` 可强开（cc86≥80）。启用条件 `verify.cpp:4405`：`bitplane() && T≤16 && (type==8∨type==14∨T≥4) && !STRATA_LOGITS_DUMP`。**额外复制而非原地**：原权重保留（`raw_w` 引用），另分配 hi=`n_out*n_in/2` + d=`n_out*n_in/16` + rho=`n_out*8*2`（注释 3.8 MiB）→ 515 MiB Q8_0 头约 **+277 MiB**（hi 243 + d 30.4 + rho 3.8） |
| ④ | `--kv-resident 16384→8192/4096` + `--kv k8v4` 腾显存换槽 | +33~65 槽；参数均在 run-production.json（现 `--kv int8 --kv-resident 16384`） |

## 3. Tier 1 — Codex 架构 + `kernel-iter` 扫核（大鱼）

### 3.1 GPU 常驻 MoE `UD-Q6_K_XL` 核：2.82 ms/w = `native_gu_fused` 1,833 µs/w + `native_down_lds` 989 µs/w

病历（`src/kernels/cuda/iq_kernels.cu`；**14 = Q6_K** 核实：`kTypeQ6_K=14`（`fused_tile_rule.hpp:130` 等），dispatch `case 14` 受 `#ifdef STRATA_Q6K_EXPERTS`（构建 `-DSTRATA_Q6K_EXPERTS=1`）；生产几何 n_embd 2048 / n_ff 512）：

| 核 | 定义 | grid / block | 动态 SMEM | 寄存器（ptxas, sm_86） |
|---|---|---|---|---|
| `native_gu_fused_kernel<TG,NT,SKIP_HOT,NV64_SUB16,SUB16_64,STRIDED>` | iq_kernels.cu:7329（group 7149） | `(n_ff/32, cap_groups)` / 256（NT512 仅 cc12.0/8.9 默认开，3080=256） | `LDS_NT(4)*(n_embd/32)*sizeof(block_q8_1)`=9216 B（静态另有 1024 B `res[LDS_NT][64]`） | 标准 80；SUB16_64 120；STRIDED 80；NT512 64 |
| `native_down_lds_kernel<TD,NT,SKIP_HOT,NV16_SUB8,HALO_SUB512,STRIDED>` | iq_kernels.cu:7095（group 6841） | `((n_embd+LDS_RB-1)/LDS_RB, groups)`，LDS_RB=64 / 256 | `LDS_NT*(n_ff/32)*36`=2304 B | 64（HALO_SUB512/STRIDED 变体带 16–20 B spill） |

- 调度器 `native_expert_grouped`（iq_kernels.cu:7838，sh9 变体 7781）；调用方 `q36_engine.cu:2978/3000/3180/3276`。门控：`em0==8`（`STRATA_EXP_MODE=8`）∧ `!nib_layout` ∧ `had_block==0` ∧ `n_embd≤4096` ∧ `n_ff%32==0`；`strided_q6 = compact ∧ exp_mode==8 ∧ gu_type==14 ∧ sm86_q6k_down_clean_ok`（Q6_K 专属 grid-stride）。
- 激活流：`xq_`（Q8_1）→ gu_fused → `hq_`（Q8_1 中间）→ down_lds；PDL 启动（`launch_pdl`/`pdl_trigger`/`pdl_wait`）；`LDS_NT=4` 条目同时驻留 LDS。
- **与 `STRATA_SM86_Q6K_DOWN_CLEAN` 关系**（Audit W7，iq_kernels.cu:4844-4875）：模式 1=16 个 q8_1 块经 SMEM staging（默认回退）/ 2=直读 / 0=关；3、4=phase-2 视作关；`STRATA_SM86_Q6K_DOWN_SWAR`=`__vsubss4`→`q6_sub32_exact` 实验（E05）。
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
| ① | adapt worker 拒收草稿热度净化 | **已证实被拒草稿计入热度**：热度在 verify 窗口 dispatch 时累加（`expert_source.cpp:5554` 逐条目 +=1.0；`5579` 窗口去重路径），先于验收、无拒收回滚；adapt 换槽 = 热度快照（`generate.cpp:16533`）×衰减（`16535`）。→ 在 adapt worker 侧按验收过滤。既有部分缓解：`STRATA_ADAPT_WINDOW_HEAT=1` 窗口内 distinct 去重 |
| ② | 层间 Pre-GDN 预路由 + 8–16 槽独立暂存环 | 不污染主 LRU；DFlash2 `T=8` 多命中批量 PCIe 预拉 |
| ③ | draft 主机发射开销压缩 | 0.33 ms/w（Turn 1 draft 1.21 中的 host 份额） |
| ④ | DFlash2（`T=8`）微调对齐 | `K × min-p` 校准 + ngram/suffix copy（按负载开关；生产 `--spec 3`、`STRATA_MTP_ATTN=3`） |
| ⑤ | 磁盘级会话水合 & Prefill `gdn_tc.cuh` | sm_86 97.8 KB SPLIT |
| ⑥ | 有损可选档 | `rk4v4` / `G=0.5`，默认永关 |

## 5. 已存在 / 已证伪清单（带条件）

**已存在（勿重复造）**：GPU 采样 · `cudaMemcpyBatchAsync`（`STRATA_DMA_BATCH`，生产=2）· L3 top-4 预取（`STRATA_L3_PF_TOP=4`）· MTP 106K Q4_0 草稿头（`STRATA_MTP_Q4_HEAD=1`、`STRATA_MTP_EXPERTS_Q=q4k`）· `--kv-resident`（非丢上下文缺陷版本）。

**已证伪 / 负收益（带条件）**：GDN 零 `hb` 重算（负收益）· GDN 拆并发全融合（负收益）· adaptive overlap 默认开（RTX 5070 -2.6%、RTX 5090 Laptop -21% 回归 → #2010 改 opt-in）· NT512 在 cc≠12.0/8.9 默认关（未测卡型不自动开）。
