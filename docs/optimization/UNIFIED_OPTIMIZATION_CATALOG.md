# 统一优化技术总目录（按机制分类，唯一研究入口）

**2026-12-19 · Sakura Q6_K 生产版**　[v009 数学说明、适用域与逐项证据](../../benchmarks/v009/algorithms/README.md)涵盖本次合流的实现。下方数字保留原研究线索的统计口径。

目标：Unsloth Qwen4-35B-A3B UD-Q4_K_XL GGUF / Strata 原生 q4_lite 候选 / RTX 3080 12GB SM86 / 64GB RAM。保留全部技术可能性；先审计、再去重、后验证，不授权生产修改。分类按**技术机制和执行阶段**，不再按 Gyro/Basalt/Speedy/NInfer/上游来源。历史原文仅作来源档案。

本版机械核对既有 238 条来源记录，每条恰有一个主归属（含复合记录，后续需拆分），并登记 20 条上游 PR 新线索和 H01–H27 共 27 条专家驻留/显存/PCIe 专题来源记录（合计 285 条来源记录）。技术族由 95 个扩展到 99 个。技术族不是已证独立优化数量；同族可能有多种实现，最终以代码 diff、数学语义与实际调用链判定是否同一技术。PR 标题/作者自述不是本机实测。跨类影响、近似风险允许次级标签，默认无损不等于已验证 bitwise。来源编号链接指向原档案；不把来源记录删除。详见 [上游全历史审计规范](UPSTREAM_PR_AUDIT.md)。

## 分类索引

| 类别 | 技术族 | 历史来源记录 | 上游新增线索 | 专题来源记录 H |
|---|---:|---:|---:|---:|
| 01 模型架构、Geometry 与权重加载 | 6 | 10 | 0 | 2 |
| 02 CPU 量化算子、SIMD 与专家计算 | 7 | 13 | 1 | 0 |
| 03 CPU 线程池、调度与预取 | 6 | 11 | 0 | 0 |
| 04 GPU 专家 GEMV/GEMM、量化内核与 SM86 | 9 | 27 | 1 | 0 |
| 05 Dense 投影、归一化与输出头 | 2 | 5 | 2 | 1 |
| 06 MoE Router 与设备侧任务计划 | 2 | 3 | 1 | 0 |
| 07 专家驻留、缓存策略与动态热度 | 7 | 18 | 0 | 6 |
| 08 PCIe、异构分配、staging 与传输流水 | 8 | 13 | 0 | 8 |
| 09 Attention、QSA、RoPE 与长上下文计算 | 4 | 7 | 2 | 0 |
| 10 KV Cache、分页、驻留与上下文成本模型 | 5 | 10 | 2 | 1 |
| 11 GDN、SSM、HC、Loop 状态及算子融合 | 4 | 10 | 1 | 0 |
| 12 PLE、Embedding Table 与 SSD I/O | 3 | 5 | 0 | 0 |
| 13 投机解码、MTP、DFlash2、Lookup | 6 | 14 | 2 | 1 |
| 14 Prefill、Chunk、Scratch 与计算流水 | 5 | 13 | 1 | 0 |
| 15 CUDA Graph、持久化执行、并发与服务调度 | 3 | 7 | 2 | 0 |
| 16 动态 RAM/VRAM、VMM、内存协议与资源租借 | 5 | 21 | 1 | 4 |
| 17 会话、Prefix、Checkpoint 与持久化恢复 | 4 | 15 | 2 | 0 |
| 18 服务端、采样、Agent、工具与有效任务吞吐 | 4 | 9 | 0 | 0 |
| 19 系统、工程、诊断、编译与验证 | 4 | 13 | 2 | 1 |
| 20 多 GPU 与跨后端通用技术 | 1 | 5 | 0 | 0 |
| 21 改变数值或语义的独立实验 | 4 | 9 | 0 | 3 |

## 01. 模型架构、Geometry 与权重加载

模型结构、加载/转换/布局；不得从量化文件名推定 tensor type。

### T01-01 模型 geometry 参数化与 Loop 物理层/执行步

- **[G01](OPTIMIZATION_INVENTORY.md) Geometry 参数化、physical layer/visit 分离（生产 Loop）** — 40层/2048 hidden/512 FFN/256专家/top8 仅为参考；以实际 metadata 为准，消除旧 48层/2560/640/top10 假设；普通及 Loop 独立状态测试；B/P0
- **[A08](OPTIMIZATION_INVENTORY.md) Loop 通用 schedule/per-pass state isolation** — Qwen4 adapter 需专属权重；不能移植 Gyro adapter，验证每 pass KV/GDN、workspace、state commit；B/P0–P2

### T01-02 GGUF 原样加载、split/pack、模型组件分离

- **[G02](OPTIMIZATION_INVENTORY.md) GGUF split、native pack、trunk/dense 直读（上游）** — 检查各 shard tensor 原始 bytes、shape、quant type、row stride、offset、alignment；拆包前后逐张量一致；E/P0
- **[B02](CROSS_ENGINE_INVENTORY.md) 统一模型资源 planner、pack sections 分离、冷启动 probe** — D；原始 GGUF tensor 与 native pack bytes 对账，避免重复副本
- **[B21](CROSS_ENGINE_INVENTORY.md) Offline pack conversion、模型组件分区、模型特定 build** — D；仅研究 bit-exact repack；有损 re-quant、STQ trellis 另列，不改变目标 XL 权重
- **[N12](CROSS_ENGINE_INVENTORY.md) 量化 artifact exact conversion / GGUF block format import** — D；只做 byte-exact/数学等价的目标权重布局；转换到 groupwise 量化需单独质量分析

### T01-03 mmap、lazy load、零拷贝及避免重复副本

- **[G04](OPTIMIZATION_INVENTORY.md) mmap、lazy load、零拷贝/去重复副本** — 比较加载、page fault、RSS/locked/page cache 与冷暖延迟；权重只读生命周期和 LFS/shard 校验；B/P1

### T01-04 权重预打包、cache blocking 与 load-time layout/transcode

- **[G05](OPTIMIZATION_INVENTORY.md) 预打包、cache blocking、权重布局转换** — 对实际 K-quant/IQ 等类型逐项评估，不能套 TQ LUT；量化语义不变，计入额外 RAM、加载和带宽；C/P2
- **[N48](CROSS_ENGINE_INVENTORY.md) Load-time transcode，真正缩小 arena、避免保留原副本** — D；若改变原权重（embedding/head/MTP expert requant）只作有损备选；exact layout pack 与其区别

- **[H07](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 原生 packed 权重直接计算、避免 decode/prepack 双副本** — 比较 packed direct vs compute layout；保持量化 code/scale/min 和逻辑权重，避免为省空间导致额外 dequant 或带宽退化（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T01-05 LoRA 加载合并与 adapter identity（可选功能）

- **[SP47](CROSS_ENGINE_INVENTORY.md) 加载期 LoRA merge、fused Qwen4 split、head/embed 与3D MoE LoRA** — D；仅用户需要适配器时，加载开销/内存、数学语义与 adapter identity；不更改本任务原权重

### T01-06 原权重无损压缩、紧凑编码与随机访问解码

- **[H08](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Lossless entropy/bit packing、重复块去重、零块/稀疏编码（仅可行性）** — 已量化 GGUF code 往往难以进一步无损压缩；先实测每层压缩率/索引/随机访问成本；只对有真实结构冗余且可高效 GPU 解码者推进，不能预设收益；稀疏零值不等于硬件支持的2:4（专题研究候选，未实测；与已有机制去重，不预设收益。）

## 02. CPU 量化算子、SIMD 与专家计算

以真实 quant、NT、CPU ISA/微架构选择 kernel；TQ 不能直接套 K-quant。

### T02-01 ISA runtime dispatch / AVX-VNNI / TQ row pair

- **[C01](OPTIMIZATION_INVENTORY.md) ISA runtime dispatch / AVX-VNNI（#1 #17）** — 实测 CPUID/P/E；不假设 AVX512；针对实际量化格式检查 kq_avx2/kq_avx512/kq_dots_avx2/native_expert，验证 fallback；B/P0
- **[J03](GYRO_DIRECT_COMMITS.md) VEX vpdpwssd AVX-VNNI TQK6/7 row pair** — CPU ISA gate 和非 GNU/Clang fallback；新格式重写，C01

### T02-02 K-quant multi-token 与 fixed NT

- **[C02](OPTIMIZATION_INVENTORY.md) 上游 KQ256 multi-token（STRATA_KQ256）** — 先核对实际格式覆盖和默认 gate；已有 Q4_K GU、Q5_1/Q8_0 down 等候选需按当前源码验证，Q6_K 等缺口勿猜测；NT 分布与 E2E；E/F/P1
- **[C03](OPTIMIZATION_INVENTORY.md) Fixed NT=1/2/3/4/6，扩展 8（#21 #24 #25）** — 按真实 K-quant block 和尺寸设计 register tile；用实际 token/expert 直方图选择特化；非特化 fallback；C/P2
- **[J19](GYRO_DIRECT_COMMITS.md) STRATA_TQ_AVXVNNI_NARROW fixed NT1/2、TQ2_T wide/paired、build dispatch 与 AVX-VNNI CPU parity** — STRATA_TQ_AVXVNNI_NARROW fixed NT1/2、TQ2_T wide/paired、build dispatch 与 AVX-VNNI CPU parity；目标 K block 新实现。
- **[SP29](CROSS_ENGINE_INVENTORY.md) KQ256、QSA_ROWS、MMQ_DIRECT、AVX2 multi-row** — R；旧 KQ256 无增益、QSA rows无增益、direct 未推进；目标 AVX-VNNI 与格式不同，按真实 dispatch 重评

### T02-03 Gate+Up 跨矩阵融合

- **[C04](OPTIMIZATION_INVENTORY.md) Gate+Up AVX-VNNI cross-matrix fusion（#24）** — 同量化或兼容布局才共享 decode/load；同 activation，重做寄存器分配和 K-quant scale/min 解码；反汇编无 spill，GU parity；C/P2

### T02-04 Down multi-row / paired row / zero-spill

- **[C05](OPTIMIZATION_INVENTORY.md) Down multi-row / paired rows / zero-spill（#21 #25）** — 512 down 输入与旧640不同；按量化 block 256（若适用）分块，NT별 A/B，真实反汇编；旧 NT 部分退化保留；C/P2

### T02-05 Shared activation unpack / activation quant fusion

- **[C06](OPTIMIZATION_INVENTORY.md) Cooperative shared activation unpack（#28）** — K-quant 是否已有共享 Q8_K 缓冲及重复解包先查；跨 expert/row 复用、对齐、并发 lifetime；C/P2
- **[C07](OPTIMIZATION_INVENTORY.md) SwiGLU→activation quant 融合（#28）** — Q8_0/1 的32块不能照搬 Q8_K 256块；保留 max/scale/sums 及 rounding 语义，测试极值/尾部、减少 FP32 中间写回；C/P2

### T02-06 量化 scale/min、decode、weight reuse

- **[C08](OPTIMIZATION_INVENTORY.md) Quant decode/scale/min 共享、weight reuse、multi-token dot** — 真实 gate/up/down 类型独立研究；测内存流量与指令量、寄存器 spill，避免大 LUT/展开工作集；C/P2
- **[C09](OPTIMIZATION_INVENTORY.md) Hadamard VNNI IQ4 CPU cache/M6（#17）** — 原实现 TQK6/7 + Q8_0，不能直接用于 K-quant；仅在模型真实格式支持或新布局可保持权重语义时研究，转换近似单列；F/P3

### T02-07 P/E 核差异化 kernel 和 cache tile

- **[C10](OPTIMIZATION_INVENTORY.md) P/E 核不同 kernel/tile、cache blocking** — 根据各核心 throughput/L2、NT、quant 分配；避免指令假设及 E-core 尾部拖延；B/C/P2

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP01 FP16 scale 查表替代 F16C（四种 AVX2 dot）** — Q4_0/Q4_1/Q5_0/Q5_1；256KiB 表，旧 NT2 Q5_1 有 pool 实测而非 E2E，目标实际类型/CPU 验证；查缓存成本。 来源：[#6338](https://github.com/Niko1221/Strata/pull/6338)。

## 03. CPU 线程池、调度与预取

关注关键路径、尾延迟、并发正确性、NUMA/L2 拓扑。

### T03-01 Ready DAG、dependency、GU→Down handoff

- **[S01](OPTIMIZATION_INVENTORY.md) Ready-only DAG / Mode10（#16 #20，生产）** — GPU/CPU expert 到 GU→Quant→Down 依赖图，避免 blocked task；对比上游 STRATA_POOL_DEP，检查 epoch、publish/acquire 和死锁；B/P1
- **[SP26](CROSS_ENGINE_INVENTORY.md) CPU per-expert GU→down ready、低同步 handoff** — R；旧 ready 实验在噪声内；与 Gyro DAG 对照，不能因此排除目标

### T03-02 Guided slicing / task granularity

- **[S02](OPTIMIZATION_INVENTORY.md) Guided slicing / task-size 自适应（#28）** — 重新测 FFN512 的任务粒度、CAS 开销、critical path 与 E-core 尾部；静态/动态单独对照；B/P1

### T03-03 P/E affinity、host core、worker sizing/wait

- **[S03](OPTIMIZATION_INVENTORY.md) P/E cluster gate、worker affinity、host P-core（#16 #20）** — 实际拓扑和 L2 共享；显式 CPU affinity、host participation、尾部任务优先；测不同 worker 数及 p95；B/P1
- **[S04](OPTIMIZATION_INVENTORY.md) Worker count、PAUSE vs UMWAIT、atomic wait、wake latency（生产）** — 旧 21 worker 不继承；对照 15/19/20/21/22/23 等合理范围，功耗、频率、尾延迟；B/P1
- **[SP07](CROSS_ENGINE_INVENTORY.md) measured pool affinity** — D；不同 CPU/P-E拓扑重新测，不假设旧 Zen3/Threadripper
- **[J20](GYRO_DIRECT_COMMITS.md) dependency pool 与两阶段 fallback、mode10 ready DAG、worker wait PAUSE/UMWAIT、host P-core、明确 PLE/L2 writer affinity** — dependency pool 与两阶段 fallback、mode10 ready DAG、worker wait PAUSE/UMWAIT、host P-core、明确 PLE/L2 writer affinity；各核分配/线程能耗/尾延迟独立调参。

### T03-04 辅助线程 affinity 与 idle prefetch

- **[S05](OPTIMIZATION_INVENTORY.md) L2 writer / PLE worker 专属 affinity（#20）** — 避免与 expert/host 争核及共享 L2；后台 writer 开关对照；A/B/P1
- **[S06](OPTIMIZATION_INVENTORY.md) CPU idle prefetch / bounded shard prefetch（#27）** — 旧 64KiB shard 只是参考；权重预取与 cache pollution、命中门禁、取消；TQ LUT 预取不直接迁移；B/P2

### T03-05 队列、false sharing、epoch、同步

- **[S07](OPTIMIZATION_INVENTORY.md) 队列、false sharing、epoch、细粒度同步、调度开销** — CPU trace 和 scheduler 热点证据，修复不必要原子/锁/唤醒，验证 memory ordering；B/F/P2

### T03-06 历史 placement/worker/SSD 负面证据

- **[B25](CROSS_ENGINE_INVENTORY.md) SSD keep-alive、激进 prefill share、placement/worker 参数变化** — R；原 Ampere 文档无可靠获益或碰 RAM guard；有新原因才重试

## 04. GPU 专家 GEMV/GEMM、量化内核与 SM86

真实 K/IQ 量化、SM86 寄存器/DRAM/occupancy、shape/NT；区分权重格式与计算精度。

### T04-01 原生 MMVQ/MMQ、DP4A/Tensor Core dispatch

- **[U01](OPTIMIZATION_INVENTORY.md) SM86 native MMVQ/MMQ 与 Q4_OPT/QFUSE（上游）** — 确认真实 quant/NT dispatch、router/GDN fast path，避免覆盖已有 fused 实现；E/P0
- **[B14](CROSS_ENGINE_INVENTORY.md) 量化形状与 window 专用 Tensor Core dispatch（IQ3_S、IQ4_XS）** — D；基于 SM86 具体 shape/win crossover，目标 XL 真实格式重做；不是所有窗口都更快
- **[B15](CROSS_ENGINE_INVENTORY.md) DP4A 与 Tensor Core 双路径、sentinel write/真实 dispatch 检查** — D；microbench parity 和实际 launch gate；RTX3080 重测
- **[SP27](CROSS_ENGINE_INVENTORY.md) native_mma INT8 decode、F16 WMMA、MMVQ_IL_PF、GRAPH_PRIO** — R；旧零/小收益或未建，实际 shape/NT/trace 有新理由再试
- **[N24](CROSS_ENGINE_INVENTORY.md) Q4/K-quant fused dequant+MMA / small-M GEMV / groupwise layout** — H；查 SM86 fork 源码，按真实 GGUF types、shape/NT 对照 Strata；不认为 groupwise 等价

### T04-02 Gate+Up paired/fused 与 GPU activation quant

- **[U02](OPTIMIZATION_INVENTORY.md) SM86 Gate+Up paired/fused（#1 #29）** — TQ2_T row chunk 重写为实际 K-quant/IQ 布局；共享 activation fragment、DP4A/IMMA，检查 coalescing、寄存器和 occupancy；C/P2
- **[U04](OPTIMIZATION_INVENTORY.md) GPU SwiGLU + Q8_1/实际 activation quant（#29）** — 检查 QFUSE 已有融合，去重复 FP32 中间写回；按实际 quant scale 和 rounding 校验；C/E/P2
- **[J01](GYRO_DIRECT_COMMITS.md) TQ paired gate/up、STRATA_TQ_AMPERE_ROWS=2、保持每 row reduction 顺序** — 仅适用 trellis、SM86；K-quant 重写，U02

### T04-03 Down multi-row/subwarp、NT 特化与 expert grouping

- **[U03](OPTIMIZATION_INVENTORY.md) SM86 Down multi-row/subwarp（#29）** — 重新选择 warp/tile，真实 NT、down type、shape，测试 ptxas spills/local/shared 与正确性；C/P2
- **[U05](OPTIMIZATION_INVENTORY.md) NT 特化、expert group、activation reuse** — 根据 verify window 专家重复率，固定 NT 与通用 tile、grouped launch 比较；B/C/P2

### T04-04 Small-T Tensor Core 与逐 shape/T schedule table

- **[N34](CROSS_ENGINE_INVENTORY.md) Small-T Tensor Core 1–32 column：填补 GEMV 与大 prefill GEMM 之间的 verify/cohort 空档** — D；Qwen4 dense 与 routed experts 分开，按真实 NT 分布定制 1/2/3/4/6/8 等；groupwise→GGUF K quant 重写
- **[N35](CROSS_ENGINE_INVENTORY.md) 每个 Op/shape/T 独立 schedule table、显式支持域和窄 tile dispatch** — D；候选 same-shape cold microbench、非法宽度 fallback，防止未覆盖列或 OOB；实际 public Op trace 防 switch fallthrough 双跑

### T04-05 Packed weight load、half2、magic-bias、scale hoist

- **[N36](CROSS_ENGINE_INVENTORY.md) Q5 GEMV 每 lane 更宽 packed weight consume（2→8）、Q4 SwiGLU 类似** — D；对实际 K-quant block layout/scale 重新编排；测 DRAM transactions、instruction count 和 occupancy
- **[N37](CROSS_ENGINE_INVENTORY.md) half2 / magic-bias nibble dequant，scale hoist、byte_perm** — D；按 signed/unsigned codes、scale/min、精确性和 high bits 重新推导；禁止沿用 groupwise 的常数
- **[N40](CROSS_ENGINE_INVENTORY.md) Q5 high-bit plane 与 Q4 unpack 共用路径** — D；Q5_K 和 Q5_1 的 layout 并非旧 Q5，重新实现、bitwise/数值检查

### T04-06 Shared padding、MMA K permutation、activation slab reuse

- **[N38](CROSS_ENGINE_INVENTORY.md) Q4 small-T shared row padding 消除 bank conflict** — D；实际 SM86 shared 地址模式、padding bytes 和 occupancy；不套旧行宽
- **[N39](CROSS_ENGINE_INVENTORY.md) 对 MMA 的 k 维排列同时调整 activation/weight fragment，连续 load** — D；可用同一 permutation 保持数学等价，校验 K block 内 scale 与 reduction order，是否需 repack
- **[N41](CROSS_ENGINE_INVENTORY.md) 多 output row tile 共用 activation slab / warp fragment** — D；减少重复 B loads，按照 target T 与 row shape 选择 tile；避免 register/shared/occupancy 下降

### T04-07 Split-K、warp shuffle、register tiling、cp.async、epilogue

- **[N27](CROSS_ENGINE_INVENTORY.md) Split-K、warp shuffle、register tiling、vector load、shared memory swizzle、cp.async double buffering** — H；SM86 支持能力内重写，ptxas/SASS/Nsight 查真实内核
- **[N28](CROSS_ENGINE_INVENTORY.md) Weight bandwidth saturation：packed scales/activation reuse/quant dot/epilogue fusion、workspace arena** — H；比较 memory transactions、occupancy、L2/DRAM、spill、CUDA Graph 地址
- **[N52](CROSS_ENGINE_INVENTORY.md) Reject 深 cp.async ring、L2 hint、单独 magic-bias、过度 split-K workspace** — R；旧实验发现 occupancy 和 traffic 主导，只有新 shape/trace 证据才复测
- **[N53](CROSS_ENGINE_INVENTORY.md) Reject routed MoE INT8 TC port、8-warp gather occupancy fold** — R；旧 top8/256 单次读专家 memory-bound，kernel 局部加速没有端到端收益；目标按 NT reuse/critical path 重评

### T04-08 W8 pair/medium tile

- **[N43](CROSS_ENGINE_INVENTORY.md) W8 pair medium tile SM86 专用实例** — D；真实 W8 dense 及 Q8_0 layout 条件，不能等同 groupwise W8

### T04-09 非 SM86 原生 FP4/FP8 路径及软件 fallback

- **[B16](CROSS_ENGINE_INVENTORY.md) Software NVFP4 dequant/MMQ/decode fallback** — D；仅作为 ISA/布局思想，目标 K quant 不强行转 NVFP4
- **[B26](CROSS_ENGINE_INVENTORY.md) Blackwell TMA/cluster/native FP4/FP8 等** — D；SM86 不具备原生硬件通路，仅借 tile、流水、融合和调度原理；不直接移植指令
- **[N13](CROSS_ENGINE_INVENTORY.md) Ampere A16 dequant fallback for FP8/NVFP4 stored weights** — D；不同于原生 FP8/FP4，目标 K quant 不变
- **[N32](CROSS_ENGINE_INVENTORY.md) Blackwell TMA/cluster/FP4/FP8 MMA 硬件路径** — D；SM86 不支持，保留算法思想，禁止直接搬指令或宣称 FP8 native

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP02 SM86 Q8/IL MMVQ、MoE SH9，spill 修复与宽度 guard** — 读取各独立 diff；Q8_V70、MMVQ_IL_86Q、MOE_SH9、moe_fused_iq cur_slot loop；T=8 build 的 T33–64 corruption 修复为正确性门槛。 来源：[#8778](https://github.com/Niko1221/Strata/pull/8778)/[#9073](https://github.com/Niko1221/Strata/pull/9073)/[#9128](https://github.com/Niko1221/Strata/pull/9128)/[#8782](https://github.com/Niko1221/Strata/pull/8782)。

## 05. Dense 投影、归一化与输出头

非 MoE 串行时间、head、embedding、dense arena 和访存布局。

### T05-01 Dense layout/dispatch sweep、projection、output head

- **[U07](OPTIMIZATION_INVENTORY.md) Dense layout sweep（#10 #12）** — generic reduction、B6、IL table、packed layout、INT8 TC、shape-specific dispatch；逐实际 dense/HC/output/router 矩阵复测，保留旧失败；C/F/P2
- **[U10](OPTIMIZATION_INVENTORY.md) GPU dense output head / router batch GEMV / projection fusion** — 真实 shape/quant，融合与上游实现去重，保持 logits/topK parity；B/C/P2
- **[J13](GYRO_DIRECT_COMMITS.md) Loop output projection layout on Ampere** — Loop output projection layout on Ampere；检查转置/pack、HC/LoRA/mixer 与 Qwen4 真实 shape，不能照搬旧 adapter。

- **[H05](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Dense arena、Q8/HC/dense packed 副本消除、allocation granule** — 上游 #9040/#9141；检查实际 Qwen4 GGUF 路径与原权重字节、256B 对齐；对比 allocator reserved/used/actual free，目标显存节省实测；保持同 expert placement 验数值（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T05-02 Dense L2 prefetch、next step visit

- **[U08](OPTIMIZATION_INVENTORY.md) Dense L2 prefetch（生产实验）** — 旧 2MiB/6MiB 竞争导致轻微变慢；实测 L2、DRAM 和当前 expert kernel 干扰；F/P3
- **[J18](GYRO_DIRECT_COMMITS.md) dense next-step L2 prefetch（STRATA_L2_PF、L2_PF_MIB），按 execution visit，历史竞争负收益保留。** — dense next-step L2 prefetch（STRATA_L2_PF、L2_PF_MIB），按 execution visit，历史竞争负收益保留。

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP03 NativeDense 连续 256B 对齐 slab** — 减少 cudaMalloc 2MiB granule 碎片；含 Q8 packed/HC copies，真实 3080 free VRAM，不能套 5090节省量。 来源：[#9040](https://github.com/Niko1221/Strata/pull/9040)/[#9141](https://github.com/Niko1221/Strata/pull/9141)。
- **UP04 RMSNorm x/w 缓存、weight load hoist** — elementwise.cu / loop_adapter.cu，保留 reduction，目标 2048 geometry，独立 kernel parity 未在原 PR 运行。 来源：[#9090](https://github.com/Niko1221/Strata/pull/9090)。

## 06. MoE Router 与设备侧任务计划

保持专家选择、tie-breaking、归一化及 combine；近似路由另列。

### T06-01 GPU router/device plan、compact expert jobs、segmented combine

- **[R01](OPTIMIZATION_INVENTORY.md) 256×8 GPU router / device plan（上游 Q4_OPT）** — 旧 Top10→Top8，避免 GPU→host planning 同步；保持 topK/tie-breaking/normalize；E/B/P1
- **[N29](CROSS_ENGINE_INVENTORY.md) GPU-only fast path、device route profile、compact expert jobs、segmented combine** — H；追踪动态分派与 CPU fallback，减少 host readback；保持 canonical math

### T06-02 Branch-free top8 sorting/merge

- **[N44](CROSS_ENGINE_INVENTORY.md) Branch-free Batcher/bitonic top8 sort 与 merge** — D；直接相关 256 experts/top8，保留 tie-break、NaN/精度和归一化，比较现有 Q4_OPT

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP05 Device hits routing 与 RO UTE_WIN/ROUTER_FUSED** — 设备侧 plan/命中，缺失 expert 走 CPU，placement 变化可能有浮点差异；跨 HIP 仅研究机制。 来源：[#8782](https://github.com/Niko1221/Strata/pull/8782)/[#8860](https://github.com/Niko1221/Strata/pull/8860)/[#9165](https://github.com/Niko1221/Strata/pull/9165)。

## 07. 专家驻留、缓存策略与动态热度

按真实 bytes/CPU/GPU cost、NT、路由热度和 in-flight 生命周期。

### T07-01 Mixed layer expert blob / byte-aware slots

- **[G03](OPTIMIZATION_INVENTORY.md) Mixed quant layer-aware expert blob 与 slot** — 真实 gate/up/down 类型及 bytes，按层分配/分 size class；避免固定 TQ2_T blob 尺寸；padding、尾部、异步复制边界验证；B/P1
- **[SP13](CROSS_ENGINE_INVENTORY.md) Byte/cost-aware slot pricing（J13）** — D；查实现定义；与 R02/R09 去重
- **[SP43](CROSS_ENGINE_INVENTORY.md) J13 pin-by-need 按真实 slot_stride 包含 guard** — D；比用 payload 估计更准确，适配不同 blob sizes；与 R02/G03 去重

- **[H06](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 精确 expert byte layout、按 layer/quant size class、取消无用 padding** — 计入 stride/alignment、VMM page size、offset table；压缩 padding 不得降低 coalescing 或破坏 graph 地址，按真正物理 commit 而非逻辑字节记账（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T07-02 CPU-cost profile、prefill heat init、learned warm-start

- **[R02](OPTIMIZATION_INVENTORY.md) CPU-cost weighted expert profile（生产）** — 用实际 quant、NT、bytes、GPU/CPU cost 排序；与频次/byte-weighted profile 对照；B/P1
- **[J16](GYRO_DIRECT_COMMITS.md) CPU cost profile 保存/加载、expert cache replay、decay、pin-by-need，按实际 bytes 和 NT 而非旧参数。** — CPU cost profile 保存/加载、expert cache replay、decay、pin-by-need，按实际 bytes 和 NT 而非旧参数。
- **[B05](CROSS_ENGINE_INVENTORY.md) 内置 expert ranking、prefill routing count 初始化 decode adaptation** — D；按目标模型 routing 及 NT/byte/cost，冷暖 A/B
- **[B06](CROSS_ENGINE_INVENTORY.md) learned expert profile 保存/恢复、周期与 shutdown flush** — D；模型 revision/quant/hardware 绑定，原主题偏差及冷启动退化
- **[N14](CROSS_ENGINE_INVENTORY.md) LFRU expert cache、warm-start route profile** — D（3090 README 对 Infernix 归属说明）；与 Gyro adaptive fetch/EMA 比较，统计 distinct/byte/cost

- **[H15](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 全局 byte/cost-aware expert allocation** — 在相同 VRAM 比较各层固定 quota 和全局可变容量，权重按 future hit、CPU critical-path saved/byte；hot/cold 预测用历史、不偷看未来（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T07-03 Adaptive fetch、inclusive immutable host mirror

- **[R03](OPTIMIZATION_INVENTORY.md) Adaptive Fetch resident RAM complement（#8）** — exclusive host baseline、GPU promotion/demotion、D2H 与 H2D；按实际 blob bytes 而非旧 slot size；B/P1
- **[R04](OPTIMIZATION_INVENTORY.md) Inclusive Host immutable mirror（#15 #22）** — RAM 允许时保留完整 expert 镜像，消除 eviction D2H copyback；同时测 PLE、KV、session、locked RAM 压力；不能假定带宽翻倍；B/P1

### T07-04 Dampener、pin、anchor、cooldown、EMA/decay

- **[R05](OPTIMIZATION_INVENTORY.md) Adaptive dampener / soft anchors / pin fraction / cooldown（#15 #22）** — 控制 churn，避免频繁 promotion；按实际 routed entries、window/physical visit，参数重新搜索；B/P1
- **[R08](OPTIMIZATION_INVENTORY.md) Symmetric decay / fast-slow EMA recovery（#23）** — 避免重复 decay，路由分布漂移时回升；旧 decay=.85 不是目标最优；按 routed-entry 计；B/P1
- **[SP06](CROSS_ENGINE_INVENTORY.md) 异步 adaptive exchange、swap budget** — D；旧80不是目标最优，与 inclusive/dampener/EMA 组合消融
- **[SP08](CROSS_ENGINE_INVENTORY.md) PIN_BY_NEED、EXPDEC、EXCHANGE_ROTATE、ATTN_DAILY** — D；实际符号、语义、依赖、是否上游已有逐项验证
- **[SP28](CROSS_ENGINE_INVENTORY.md) SLRU/arena placement/rerank-adapt-every1/head alias** — R；旧收益不足或退化，保留作为替换策略负证据

- **[H16](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 热专家 profile + workload phase / recency EMA** — code/Agent/prose/prefill/decode 分布漂移；初始静态 profile→prefill route counts→online adaptation，anchor/cooldown 防 churn；离线 oracle 仅作差距（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T07-05 Direct admission、refill budget、replacement joint model

- **[R09](OPTIMIZATION_INVENTORY.md) Direct admission vs extra refill budget（#23）** — 已发生 H2D 不重复计预算；额外 refill 用测得 slack 限额；统计 H2D/D2H 和 critical path；B/P1
- **[B24](CROSS_ENGINE_INVENTORY.md) Cache replacement 与 memory planner joint optimization、per-layer bytes/NT/latency cost** — H；与原 R02/R04/R09/R12 去重，实测关键路径

- **[H17](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Window-aware expert pin/admission / co-activation** — 同窗路由合并、按 distinct experts/NT 而非 routed count，优先高成本 CPU job、跨窗口复用，不能调整 router 真正选择（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T07-06 Final physical layer visit、slot ownership

- **[R06](OPTIMIZATION_INVENTORY.md) Final physical visit gate / slot lifecycle（生产 #22）** — Loop 与非 Loop 分别验证，禁止 in-flight slot 提前回收；graph fence/readback；B/P0–P1

### T07-07 路由 Trace 离线 Replay、容量—命中率曲线与理论上界

- **[H02](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 离线路由 Replay、缓存策略与未来已知 Oracle 上界** — 离线 replay 同一真实路由序列，按显存容量计算 static frequency、byte-aware/cost-aware static、layer quota、global cache、LRU/LFU/SLRU/LFRU、EMA/dampener 与未来知道的 upper bound（离线 oracle，不是生产可达值）。训练/验证 prompt 分离，避免 profile 数据泄漏。对混合大小用带字节容量约束的排序/优化；等大 slot 的 Belady 只作相应简化 oracle。（专题研究候选，未实测；与已有机制去重，不预设收益。）
- **[H03](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 显存容量—命中率—CPU关键路径边际收益曲线** — 报告 0/128/256/512/768/1024/1536/2048MiB 额外缓存预算下的边际收益：routed hits、distinct jobs、CPU work-weighted hit、GPU executed share、预测关键路径；用实际 blob 计算新增 slots，不凭文件量化名称估计。某层热度高不代表每次 miss 最贵。找 knee，比较额外容量的收益 vs 相同容量重新分配。 （专题研究候选，未实测；与已有机制去重，不预设收益。）

## 08. PCIe、异构分配、staging 与传输流水

CPU/GPU/PCIe/SSD 重叠建模，测实际 H2D/D2H 与关键路径。

### T08-01 VRAM/RAM/SSD 分层与异构 miss service

- **[B01](CROSS_ENGINE_INVENTORY.md) VRAM/RAM/SSD 多层 expert placement、peer GPU** — D；单卡先做 host tier；SSD 作容量兜底，不默认认为快
- **[N15](CROSS_ENGINE_INVENTORY.md) Sparse offloaded MoE：route/dispatch/staging/CPU worker/miss service** — D（同上）；追踪 canonical arithmetic、CPU/GPU miss、队列、真实量化

- **[H18](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) PCIe streamed non-resident GPU execution** — 不永久占 cache：从 host pinned immutable expert 源 async H2D 到有限 staging slots→GPU kernel→释放；与 CPU miss 竞争；分开统计 GPU execution 与 resident hit（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T08-02 Physically bounded PCIe calibration、hot probe、auto share

- **[R07](OPTIMIZATION_INVENTORY.md) Physically bounded PCIe calibration（#23）** — 热带宽探针、CPU payload-equivalent rate，消除固定2×/固定比例假设；实际重叠关键路径；B/P1
- **[R15](OPTIMIZATION_INVENTORY.md) PCIe auto-share / hot probe / CPU prefill share（生产）** — 用实际 PCIe lane、H2D、CPU/GPU overlap；PCIE_BALANCE 历史 CPU 加快但等待变大，端到端优先；B/P1
- **[J15](GYRO_DIRECT_COMMITS.md) 热 PCIe probe（STRATA_PCIE_HOT_PROBE），startup/hot readings、explicit pcie-frac 优先，测误差与稳定性。** — 热 PCIe probe（STRATA_PCIE_HOT_PROBE），startup/hot readings、explicit pcie-frac 优先，测误差与稳定性。

### T08-03 NT-aware cold placement、per-expert CPU vs GPU cost

- **[R12](OPTIMIZATION_INVENTORY.md) NT-aware asymmetric cold placement（#27）** — 多 token expert 的 CPU vs PCIe/GPU lane 成本不同；按层/格式/bytes/NT 动态分配；比较 wait-for-CPU/GPU；B/P1
- **[B07](CROSS_ENGINE_INVENTORY.md) 按专家成本估算 CPU vs staged GPU，single-window RAM staging** — D；不同 quant 与 NT；原 Ampere 实验输出变化，先 L2/LX 隔离，PPL/KLD 未通过完整验证

- **[H04](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 按专家/NT/量化实测 lane 成本与暴露关键路径** — 对每窗估算 CPU lane 与 PCIe/GPU lane 的暴露时间，对不可隐藏的 host/transfer/compute 单列。按专家 (layer, expert, quant, NT) 实测 CPU cost；成本权重是实际关键路径节省而非总工作量。根据 cache admission 和 future reuse 计入搬运成本及 churn。（专题研究候选，未实测；与已有机制去重，不预设收益。）
- **[H19](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Dynamic lane selection by NT/quant/bytes/critical-path slack** — 以预计 CPU queue finish vs H2D + GPU queue/kernel finish 比较，单次专家整块决策，支持 direct admission 不重复 H2D；基于实测持续带宽/时延，动态避免饿死 GPU（专题研究候选，未实测；与已有机制去重，不预设收益。）
- **[H24](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) CPU 作为剩余尾部专家 lane** — 按 CPU critical path/NT 选择剩余工作，不能一律走 GPU；与 Ready DAG、affinity、AVX-VNNI 配合，避免 PCIe/GPU lane 饱和或串行同步（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T08-04 Lookahead、bounded prefetch、staging stride/host alias

- **[R13](OPTIMIZATION_INVENTORY.md) GPU lookahead / staging slot / completion fence（#27）** — 预测未来 expert，异步预取，保护 staging ownership；旧 128 slot/160MiB 不直接继承，按字节预算；B/P2
- **[R14](OPTIMIZATION_INVENTORY.md) Bounded online prefetch hit gate/cancel（#27）** — 实时命中、带宽与误预测成本；与 admission 去重复，避免挤出热专家；B/P2
- **[B08](CROSS_ENGINE_INVENTORY.md) Mixed layer blob staging stride、host alias refresh** — D；最大 blob padding vs size class，placement 变化后的 source address lifetime

- **[H20](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Expert lookahead、async copy、double/triple-buffer、cross-stream graph** — 利用可预测 future route/next window（实际可用信息）、预取命中门槛和取消、fence、slot ownership；不得为预测更改路由；错误预取额外字节计入成本（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T08-05 Pinned/mapped host、async DMA、resident staging ring

- **[R16](OPTIMIZATION_INVENTORY.md) Pinned/mapped host、double buffer、async DMA/streams** — 查上游实现及实际 pinned RAM 成本；独立 transfer 与 current compute overlap、取消和异常释放；B/E/P2
- **[SP39](CROSS_ENGINE_INVENTORY.md) #2968 resident-arena staging ring / ARENA_PIN_GIB** — D；bounded pinned buffer/host alias/PCIe；检查与 inclusive host、VMM 冲突

- **[H21](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Host-mapped zero-copy vs staged DMA** — 只在小/低复用权重、适合访存方式研究；GPU 多次零拷贝读取可能极慢，比较真实事务与延迟，不因无需分配就判快（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T08-06 Captured cross-stream copy + compute replay

- **[B09](CROSS_ENGINE_INVENTORY.md) Captured cross-stream replay：copy + grouped experts** — D；CUDA Graph、copy/compute overlap、fence、正确性与误预测成本

### T08-07 专家矩阵/分片传输与计算流水

- **[H22](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Grouped/sliced expert transfer、仅传本次需要的矩阵/片段** — 若 kernel 可流水 tile 或分段 staging，检查 GU/down 依赖、对齐、每次 DMA overhead；完整专家通常全权重需参与，不能凭空减少字节；CPU/GPU 分矩阵/分行只在通信/中间结果成本低于节省时研究（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T08-08 永久驻留与临时 GPU Miss Staging 的联合预算

- **[H23](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Resident hot expert + transient GPU miss slot 协同** — 固定总显存，扫描 staging reserve 0/64/128/256/512MiB 或适配 blob 规格；cache 容量降低可能抵消 streaming，找联合最优；admission 预算与 streaming 预算分离（专题研究候选，未实测；与已有机制去重，不预设收益。）

## 09. Attention、QSA、RoPE 与长上下文计算

真实注意力几何与 KV format；prompt 与 decode 精度门槛分开。

### T09-01 K8V4 split-INT8 QK IMMA、prompt attention

- **[A01](OPTIMIZATION_INVENTORY.md) K8V4 / split INT8 IMMA scoring（#1）** — 对目标 attention geometry、KV 格式、context 和检索质量；比较 FP16/INT8 等实际支持格式，不能假设 K8V4 最优；B/C/P2
- **[J02](GYRO_DIRECT_COMMITS.md) K8V4 Q*K three-part INT8/IMMA；V gather 仍走 q4_0** — Qwen4 attention 类型核实；区分 prompt parity 与失败 decode 实验，A01/A02
- **[SP10](CROSS_ENGINE_INVENTORY.md) Prompt IMMA attention（A4）** — D；目标 shape 和 attention 格式必须匹配，和 decode IMMA 分开验

### T09-02 Tensor Core decode attention 历史失败

- **[A02](OPTIMIZATION_INVENTORY.md) Tensor Core decode attention（#6）** — 历史 parity 失败，有明显 divergence；仅修复并通过正确性门禁后复测，不默认启用；F/P3

### T09-03 Selected history reuse / QSA two-pass/select/chunk

- **[A03](OPTIMIZATION_INVENTORY.md) QSA history probe / selected history reuse** — 旧 probe 不等同加速；先确认 Qwen4 实际 attention 类型，重复选中历史复用及失效策略；F/P2
- **[SP37](CROSS_ENGINE_INVENTORY.md) #4119 two-pass QSA select、#4567 QSA decode 32-cell chunk** — D；集成分支待 A/B；后者近似，验证 target geometry/排序/attention

### T09-04 Online softmax、paged flash attention、state traffic

- **[N31](CROSS_ENGINE_INVENTORY.md) Attention/GDN 状态访存、online softmax、paged flash attention、state replay vs copy** — H；查真实实现与 geometry，非专家串行瓶颈 trace 后优先

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP06 Free-Half m16n8k32 radix folding** — GQA G≤8 时利用空闲 8 行合并高低 radix，减少 accumulator/spill 与 IMMA；P2=0 与 P2=1/2/3 u16 P.V、split3(Q) 分开，后者近似独立门槛。 来源：[#9160](https://github.com/Niko1221/Strata/pull/9160)。
- **UP07 ATTN_PF、QSA_ROWS、QSA split attention** — 按实际几何和 prompt/decode 精度分级；split attention 曾有 tool call 质量风险，不能默认。 来源：[#8778](https://github.com/Niko1221/Strata/pull/8778)/[#8860](https://github.com/Niko1221/Strata/pull/8860)/[#8948](https://github.com/Niko1221/Strata/pull/8948)。

## 10. KV Cache、分页、驻留与上下文成本模型

KV 容量与专家缓存联合分配；不同格式及位置编码需质量门禁。

### T10-01 Elastic KV、paged/shared pool、KV offload/resolve

- **[A04](OPTIMIZATION_INVENTORY.md) KV paging、elastic residency、offload、resolve/prefetch** — 32K–1M 实际预算，减少长 context PCIe 与 resolve；与 expert cache、draft 资源竞争；B/E/P2
- **[B04](CROSS_ENGINE_INVENTORY.md) 弹性 KV：按真实长度增长、从 expert cache 让出显存** — D；和 R10/R11/A04 对照，VMM/graph/slot lifetime
- **[N04](CROSS_ENGINE_INVENTORY.md) Paged KV、shared pool 不静态切 lane、prefix reuse** — D；目标 attention layout/quant，和 elastic expert cache 资源协调
- **[SP01](CROSS_ENGINE_INVENTORY.md) INT8 KV + 部分 GPU resident + pinned RAM 流式访问** — D；旧 20480 cells/层只是参考，实测目标 attention/长上下文

- **[H09](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) KV elastic growth、按实际 context/slot 分页、free VRAM first** — #9156/#8326/#9037；保留相同 KV 精度，按需增长与借还；256K 峰值及 OOM/fence，不能以牺牲长上下文能力换短测（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T10-02 KV prefetch、block reuse、depth-based ring

- **[SP11](CROSS_ENGINE_INVENTORY.md) KV prefetch / block reuse** — D；先测 miss rate、PCIe overlap，长 context 与 expert traffic 竞争
- **[SP38](CROSS_ENGINE_INVENTORY.md) #3919 depth-based KV ring** — D；缓存访问分布、动态驻留容量、长 context correctness

### T10-03 KV 格式/混合精度、BF16 bits packing

- **[N05](CROSS_ENGINE_INVENTORY.md) BF16/int8/FP8 storage/rk4v4、多层混合 KV** — D；SM86 FP8 storage 不等于原生 FP8 Tensor Core，精度/内存/长检索独立测
- **[N20](CROSS_ENGINE_INVENTORY.md) BF16 KV bits 压缩/packed representation** — D（all）；确认是否 exact、解压成本，目标 KV 支持需查

### T10-04 扩展上下文、YaRN、client limit

- **[SP20](CROSS_ENGINE_INVENTORY.md) 1M preset/YaRN extension 与 client context limit** — D；目标模型是否原生支持、长检索质量及真实资源，不能承诺1M

### T10-05 硬件拟合 keep/demote/evict 成本模型

- **[N50](CROSS_ENGINE_INVENTORY.md) Hardware-fit context cost model：用实测 prefill/attention/PCIe/D2D 拟合 keep/demote/evict** — D；极值得研究于目标卡，基于目标 12GB/实际 context 训练与 held-out 测试，不能用 5090/3090 拟合常数

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP08 KV grow 优先空闲 VRAM 再归还 expert slots** — 单会话与 shared batch 分开；有空闲 VRAM 才有益，partial map 失败后清零/回滚需验证。 来源：[#9156](https://github.com/Niko1221/Strata/pull/9156)/[#8326](https://github.com/Niko1221/Strata/pull/8326)。
- **UP09 弹性 VMM slot KV、borrow/return、初始 cell 传递** — 按实际长度增长、回收 buffer，结合 graph/slot fence。 来源：[#9037](https://github.com/Niko1221/Strata/pull/9037)/[#8782](https://github.com/Niko1221/Strata/pull/8782)/[#9147](https://github.com/Niko1221/Strata/pull/9147)。

## 11. GDN、SSM、HC、Loop 状态及算子融合

状态 commit/rollback 与 speculative window 正确性，量化近似单列。

### T11-01 GDN/SSM state commit/rollback / ReplaySSM

- **[A05](OPTIMIZATION_INVENTORY.md) GDN/SSM state update、commit/rollback、single-token verify（上游）** — GDN shape/HC、普通及 Loop 分开；state parity、accepted/rejected window rollback、fused QKV/beta/alpha/output；E/B/P1
- **[N03](CROSS_ENGINE_INVENTORY.md) ReplaySSM state transaction（draft/verify）** — D；与 Qwen4 GDN state 适配，accepted/rejected replay、rollback、降低多状态副本显存

### T11-02 HC persistent、Q8/QFUSE、cuBLAS width boundary

- **[A06](OPTIMIZATION_INVENTORY.md) HC Q8_0 persistent read / QFUSE（#9）** — 真实 HC 量化与布局，避免重复转换，验证 down/up/inject、浮点差异和 graph；B/C/P2
- **[B17](CROSS_ENGINE_INVENTORY.md) Hyperconnection prefill cuBLAS width-boundary 数值处理** — D；研究不同窗口宽度 reduction parity、HC fusion
- **[SP12](CROSS_ENGINE_INVENTORY.md) HC Q8 与 resident budget** — D；实际 HC tensor 是否原始量化；转换权重若非 exact 独立有损组

### T11-03 GDN/HC/attention fusion，RMSNorm/residual/RoPE 等融合

- **[A07](OPTIMIZATION_INVENTORY.md) GDN/HC/attention launch fusion / persistent layout** — trace 非专家串行关键路径，减少 global read/write 和 launch，验证 state lifetime；C/P2
- **[N25](CROSS_ENGINE_INVENTORY.md) GPU kernel fusion：RMSNorm/residual、QKV、RoPE、GDN、HC、router/topK、MoE combine** — H；逐源码发现实际 fused chain，严格状态与浮点 parity

### T11-04 GDN/attention grouped small-T、split-K、slow fusion 回退

- **[N42](CROSS_ENGINE_INVENTORY.md) GDN/attention input projection grouped small-T，split-K direct width-specific** — D；目标 q/k/v/z 等实际 shape，比较 group/fused/independent，检查 workspace
- **[N45](CROSS_ENGINE_INVENTORY.md) Remove slow fused GDN conv projection / choose independent route** — D；融合不一定快，按 T/shape 冷态和端到端选路
- **[SP46](CROSS_ENGINE_INVENTORY.md) GDN_TC、two-pass select、routed stream PP、stream_min 与 tuned single-GPU presets** — D；核对上游与目标是否已实现，拆分单项；其中 route prior 属独立有损

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP10 HC SoA128 / HC_Q8_UP32 / fused_gr fmaf / GDN Pipe T8** — 拆成独立机制，验证 0-ULP 与原始量化；GDN_W64_PIPE/BV8 只在实际支持的设备/宽度考虑。 来源：[#9069](https://github.com/Niko1221/Strata/pull/9069)/[#8778](https://github.com/Niko1221/Strata/pull/8778)/[#9141](https://github.com/Niko1221/Strata/pull/9141)。

## 12. PLE、Embedding Table 与 SSD I/O

真实 PLE 格式、行大小、RAM/SSD/PCIe 竞争。

### T12-01 PLE RAM/mmap/direct、SSD row cache

- **[P01](OPTIMIZATION_INVENTORY.md) PLE 全量 RAM、mmap/direct I/O（生产）** — 目标量化 PLE 容量以 metadata 为准；与旧大型 BF16 表不同，比较 page fault/SSD/locked RAM；B/P1
- **[B10](CROSS_ENGINE_INVENTORY.md) SSD PLE row cache、direct/mapped byte identity** — D；64GB 若能全驻 RAM 也比较，避免照搬旧大型 table；行缓存与 expert profile 独立

### T12-02 Row gather、异步预取、dequant/upload/流水

- **[P02](OPTIMIZATION_INVENTORY.md) PLE row gather、异步 prefetch/upload/dequant、stream overlap** — 真实 row layout，批量 gather、CPU/GPU 执行路径、与 expert/prefill 竞争；B/C/P2
- **[B23](CROSS_ENGINE_INVENTORY.md) PLE read coalescing、NVMe queue depth、row hotness/预取、prefill 读计算流水** — H；源码查证并设计目标实验，不宣称已有

### T12-03 异步磁盘/PLE tickets、partial completion/cancel

- **[B11](CROSS_ENGINE_INVENTORY.md) 异步 PLE/disk read tickets、partial completion、取消计数** — D；并发 I/O 与 teardown，Linux io_uring 可作为 H 候选，不宣称已实现于目标

## 13. 投机解码、MTP、DFlash2、Lookup

用 committed tokens/window latency 衡量收益，模型专属 drafter 与 verifier 质量。

### T13-01 MTP/DFlash2 选择、draft head、默认/客户端配置

- **[D01](OPTIMIZATION_INVENTORY.md) Qwen4 MTP 与 DFlash2（上游）** — 分别固定当前模型专属 drafter、tokenizer、tap；比较无 draft、MTP、DFlash2、lookup；旧权重不得迁移；E/P0
- **[B19](CROSS_ENGINE_INVENTORY.md) MTP/DFlash2 按模型选择、draft head 优化** — D；Qwen4 专属权重与 tokenizer，准确 verify；不能移植 Flash-Next head
- **[N09](CROSS_ENGINE_INVENTORY.md) MTP/DFlash2、optimized proposal head、draft count** — D；目标专属 drafter，full head vs shortlist，保证 verifier 语义
- **[SP51](CROSS_ENGINE_INVENTORY.md) Tuned MTP setup、默认配置 vs explicit request** — D；目标模型专属 drafter，明确客户端参数优先；审计默认行为、防止 benchmark 被采样/预算变化污染

### T13-02 Adaptive spec width、confidence、NT/PCIe cost

- **[D02](OPTIMIZATION_INVENTORY.md) PCIe-aware adaptive spec width（#18 #19）** — 用 accepted/committed tokens、distinct experts、NT reuse 与 lane latency 联合选择 width；旧 spec2/4 不能继承；B/P1
- **[D03](OPTIMIZATION_INVENTORY.md) Draft confidence / adaptive window（生产）** — 旧 .6 vs .8 历史收益仅作搜索起点；按 Agent/代码、长短 context 校准实际收益、quality parity；B/P1
- **[SP04](CROSS_ENGINE_INVENTORY.md) MTP spec depth/confidence 联合选择** — D；旧 spec4/min-p .5 不继承，目标 MTP vs DFlash2 vs none

### T13-03 Lookup ngram/suffix、occurrence、与 neural draft 组合

- **[D04](OPTIMIZATION_INVENTORY.md) N-gram/lookup draft + neural draft** — 检查上游已有实现，验证重复防护、tokenizer、正确 verify、cache footprint；B/E/P2
- **[SP30](CROSS_ENGINE_INVENTORY.md) Lookup chain/suffix draft、spec3/5/6、no MTP** — R；旧场景 MTP-only 优先；目标专属 drafter 和 workload 重新搜索
- **[N18](CROSS_ENGINE_INVENTORY.md) Lookup ngram 保存匹配 occurrence、避免混合两个文件版本** — D（all）；Agent 文件复制场景、完整 verify

### T13-04 Drafter resident/VRAM cost、host/disk experts

- **[D05](OPTIMIZATION_INVENTORY.md) Drafter VRAM / expert cache 联合分配** — MTP/DFlash2 成本按实际 load，比较同容量/同总显存两种公平基线，按窗口回报选择；B/P1
- **[N19](CROSS_ENGINE_INVENTORY.md) Drafter expert resident budget、host/disk draft experts** — D（all）；Qwen4 MTP/DFlash2 实际 drafter 结构决定，别套 DSpark

- **[H10](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Draft footprint/overlay、MTP vs DFlash2 vs lookup、按需借用** — 比较每种 draft 占用和 accept/verify/CPU work；lookup 不完全替代 neural，关闭或卸载可能降低整体速度；真实 graph/workspace（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T13-05 Draft full vs shortlist、width sweep

- **[N56](CROSS_ENGINE_INVENTORY.md) Bounded draft vocab/head full vs shortlist、draft window sweep** — D/R；频率头过窄可能减少 acceptance，full head 也可能增加 latency；目标专属 MTP/DFlash2 独立测

### T13-06 多模态 spec position/rope_delta

- **[N10](CROSS_ENGINE_INVENTORY.md) Spec 多模态 per-sequence rope_delta/position** — D；如果支持 vision，verify continuation 与普通路径一致

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP11 Batch-aware DFlash2 auto-backoff / host lookup warmup** — 按活跃 slots、acceptance 和 NT；更宽 lookup 探测/非 spec solo path；注意 #9164 是 .strata engine 路径，跨引擎适配。 来源：[#9076](https://github.com/Niko1221/Strata/pull/9076)/[#9164](https://github.com/Niko1221/Strata/pull/9164)/[#9072](https://github.com/Niko1221/Strata/pull/9072)。
- **UP12 DFlash2 deferred draft gathered taps 与 layer split fix** — 修复与执行顺序，模型专属权重，区分单卡适用。 来源：[#9067](https://github.com/Niko1221/Strata/pull/9067)。

## 14. Prefill、Chunk、Scratch 与计算流水

TTFT、long prefill、GPU/CPU share、workspace 与 decode 竞争。

### T14-01 Chunk planner、CPU prefill share、tile、stream threshold

- **[D06](OPTIMIZATION_INVENTORY.md) Chunked prefill / CPU share / scratch borrow / tile** — 实际量化 GEMM、GPU/CPU overlap、长短 prompt；旧 F16 tile 无收益不代表新模型；测 TTFT 和 decode interference；B/C/P1–P2
- **[SP05](CROSS_ENGINE_INVENTORY.md) 自动 expert cache 与 prefill chunk planner** — D；基于可用 VRAM 与 workspace，避免手动 chunk 被 clamp
- **[SP15](CROSS_ENGINE_INVENTORY.md) PREFILL_CPU_SHARE=0 GPU+PCIe vs CPU prefill** — D；旧 CPU/内存条件下选择 GPU，目标 270K Plus 按工作量测
- **[SP18](CROSS_ENGINE_INVENTORY.md) Streaming prefill threshold per pack** — R；旧 Q4/其他 quant 结果不同、部分未 ABBA，目标重新评估

### T14-02 F16/INT8 Tensor Core prefill、dequant vs fused

- **[U06](OPTIMIZATION_INVENTORY.md) TQ F16 prefill / Tensor Core（#7）** — 新 K-quant dequant tile、FP16/INT8 TC、临时显存与数值，过去收益不足不得当成胜出；C/F/P3
- **[SP16](CROSS_ENGINE_INVENTORY.md) Fused INT8 prefill vs dequant+FP16** — D；实际 K-quant/IQ 类型、NT、SM86、workspace/traffic；不要照搬 Q2 数据
- **[N46](CROSS_ENGINE_INVENTORY.md) A8 INT8 TC prefill：覆盖 MLP、attention、GDN；widen token tile** — D；真实 quant 及 activation precision，减少每 tile 重读权重；近似 activation 需 L2
- **[N47](CROSS_ENGINE_INVENTORY.md) cuBLAS INT8 prefill、row-scale materialization + channel equalization** — D；原方案有 perplexity 变化、workspace 增大；目标默认关闭，若重编码权重必须单列 L2/L3，不计无损

### T14-03 Group scratch、HC region 合并、bytes/token

- **[SP17](CROSS_ENGINE_INVENTORY.md) PF_GROUP_SCRATCH、PF_HC_REGION、减少 chunk bytes/token** — D；追踪上游 #4039 / #4283、融合/streaming 的具体 patch 与适用格式
- **[SP35](CROSS_ENGINE_INVENTORY.md) #4039 group scratch 与 HC region 合并：减少每 token prefill 临时字节** — D；结合真实 MMQ workspace count/offset/bounds_ints，避免 OOB，扩大自动 chunk 的收益独立计

### T14-04 Routed prompt streaming、事件和 wait 去重

- **[SP36](CROSS_ENGINE_INVENTORY.md) #4283 routed prompt streaming / depth；复制事件与 wait dedupe 互斥** — D；流式 expert 分组、跨 stream overlap、事件生命周期；大体积混合量化更值得查

### T14-05 Warm prompt、prefill keep、draft memory lending

- **[SP40](CROSS_ENGINE_INVENTORY.md) #3307 draft 内存借给长 prompt（MTP_ROOM_MIN）** — D；针对 prefill 暂时让出 drafter/scratch，归还时状态一致
- **[SP41](CROSS_ENGINE_INVENTORY.md) #3310 PREFILL_KEEP / #3309 WARM_PROMPT** — D；工作区缓存、启动暖机和预填复用；冷启动成本单列

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP13 Busy-aware prefill cap / MXFP8 prefill** — 忙时限制 chunk 以减 ITL；MXFP8 原生 Blackwell 路径非 SM86，精度近似单列。 来源：[#9082](https://github.com/Niko1221/Strata/pull/9082)/[#8860](https://github.com/Niko1221/Strata/pull/8860)。

## 15. CUDA Graph、持久化执行、并发与服务调度

单用户优先，区分 aggregate 与 interactive latency。

### T15-01 CUDA Graph、persistent kernel、device schedule/megakernel

- **[U09](OPTIMIZATION_INVENTORY.md) CUDA Graph、persistent kernel、launch fusion、combine** — 分析 host callback、graph fence、跨 stream 同步、地址稳定性、scratch 和 graph rebuild；不要破坏 slot lifetime；B/P1–P2
- **[N01](CROSS_ENGINE_INVENTORY.md) CUDA Graph capture/replay、按 ready cohort decode** — D；固定 shape/address、动态 lane、graph cache 与 host sync
- **[N26](CROSS_ENGINE_INVENTORY.md) Persistent scheduling / megakernel / device-side launch elimination** — H；查实际实现，避免假称 NInfer 已有；跨 CPU expert wait 不宜盲做全模型 megakernel

### T15-02 Continuous batching、cohort、generation boundary、decode priority

- **[D07](OPTIMIZATION_INVENTORY.md) Continuous batching、multi-stream、decode priority / yield** — 并发 1/2/4/8 单独评估，避免牺牲单用户主目标；共享资源、session isolation；B/E/P2
- **[N02](CROSS_ENGINE_INVENTORY.md) 固定容量 C1–C8 cohort，安全 generation boundary 插入请求，跳过空 lane** — D；目标单用户优先，资源上限与 p95，continuous batching 不能盲改

### T15-03 Bounded admission、request telemetry、progress watchdog

- **[N21](CROSS_ENGINE_INVENTORY.md) Bounded admission、request timeline、Prometheus、dispatch/acceptance telemetry** — D；减少队列抖动，任务级性能与资源准入
- **[B12](CROSS_ENGINE_INVENTORY.md) I/O progress-aware stall watchdog** — D；只有真实读进度延长超时，不伪造心跳；长 agent prompt 不误重启

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP14 CUDA Graph scratch realloc invalidation、Green Contexts** — graph 地址变化失效，CUDA Green Context 依赖 driver/hardware capability，目标实机确认；服务隔离独立。 来源：[#9021](https://github.com/Niko1221/Strata/pull/9021)/[#9082](https://github.com/Niko1221/Strata/pull/9082)。
- **UP15 Batch MTP slots / batch lookup / device hits / batch attention** — batch slot runs、side mixer、QSA streams、active slots threshold；原 RTX3090 不外推 RTX3080，窗口/placement 可能改变输出。 来源：[#8782](https://github.com/Niko1221/Strata/pull/8782)/[#8778](https://github.com/Niko1221/Strata/pull/8778)。

## 16. 动态 RAM/VRAM、VMM、内存协议与资源租借

统一资源账本，事务正确性、OOM、安全余量与地址稳定性。

### T16-01 Global elastic expert cache、VMM partial commit、resize

- **[R10](OPTIMIZATION_INVENTORY.md) Global elastic expert cache / partial VMM commit（#3 #4，相关分支）** — 确认真实实现而非分支名；按 bytes/size class，动态资源与事务 rollback，避免 graph 捕获地址失效；B/F/P2
- **[R11](OPTIMIZATION_INVENTORY.md) Live memory / transactional resize（#3 #4）** — VMM 映射、commit/decommit、fence、OOM failure injection 与容量事务一致性；B/P1–P2
- **[J04](GYRO_DIRECT_COMMITS.md) 初始 ExpertCache VMM partial commit** — R10/R11；地址稳定、物理 commit、分段槽
- **[J05](GYRO_DIRECT_COMMITS.md) Transactional resize / live slot guards** — shrink/grow、in-flight fence、失败回滚；R11
- **[N16](CROSS_ENGINE_INVENTORY.md) RAM/VRAM ledger、elastic VMM KV、VRAM monitor** — D（同上）；资源 lease/动态扩容/失败恢复，避免固定预算过度预留

- **[H13](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) CUDA VMM elastic cache 与 host mirror、统一 RAM/VRAM ledger** — RAM64GB、locked/pinned/PLE/session、page cache 分开；避免双副本重复统计、不能把所有 RAM 当可用；transactional resize、graph ownership、失败回滚（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T16-02 Host RAM blocks、MEMORY/ACK/CAPACITY、server memory policy

- **[J06](GYRO_DIRECT_COMMITS.md) Host RAM block management** — RAM resident blocks 与 pinned cap、分段归还、碎片与 reclaim；单独审计
- **[J07](GYRO_DIRECT_COMMITS.md) MEMORY/ACK/CAPACITY engine-server protocol** — 运行时容量变化需事务确认，服务端同步预算/准入；不是单纯 kernel
- **[J08](GYRO_DIRECT_COMMITS.md) Server live memory policy / vision reserve 协调** — 统一 expert/KV/vision/context 的实时资源账本，检查异常与版本兼容

### T16-03 RAM headroom、resident arena、PSI、64GB budget

- **[M02](OPTIMIZATION_INVENTORY.md) RAM guard / parked cache 上限与 restore reclaim（生产）** — 旧 8GiB 上限不继承；关注 192–213K 曾有 order-0 pressure；测试 pinned RAM、OOM、恢复与无 swap；B/P1
- **[B03](CROSS_ENGINE_INVENTORY.md) 按实际内存预留 RAM resident expert cache，serve guard/emergency floor** — D；64GB 与 12GB VRAM 重新建模，避免长 prefill 抢占
- **[SP14](CROSS_ENGINE_INVENTORY.md) Linux PSI memory-pressure shedding（C4）** — D；opt-in，作为 RAM guard 上层反馈；触发、回收优先级、恢复正确性
- **[SP44](CROSS_ENGINE_INVENTORY.md) 64GB RAM budget 分级，按系统实际 free RAM cap** — D；Speedy 文档对旧 UD-Q4_K_XL 的 64GB 条件有实测，保留可复测方向；47GiB/40GiB 等均非新目标默认，先测 PLE/locked/RSS/峰值；低于64GB 不套策略
- **[N06](CROSS_ENGINE_INVENTORY.md) Host-tier context cache、共享 pinned budget、自动 host sizing** — D；与 Gyro RAM-only/L2/PLE/expert 同一账本
- **[J22](GYRO_DIRECT_COMMITS.md) STRATA_NO_LARGEPAGES、mmap-experts/resident-experts、PLE ram/direct、static profile、RAM guard、pinned/locked pressure** — STRATA_NO_LARGEPAGES、mmap-experts/resident-experts、PLE ram/direct、static profile、RAM guard、pinned/locked pressure；重新测目标 64GB，不能套旧 8GiB/256K 参数。

### T16-04 Headless reserve、vision/draft/scratch lease

- **[M01](OPTIMIZATION_INVENTORY.md) Headless VRAM reserve、vision/draft/scratch lease** — 旧 Ultra headless floor 不适用；测驱动/graph/真实 GGUF memory budget，context guard；B/P1
- **[J21](GYRO_DIRECT_COMMITS.md) 桌面 vs headless VRAM、reserve、专家缓存容量、DFlash2 confidence/cold vs reused 29K/长输出** — 桌面 vs headless VRAM、reserve、专家缓存容量、DFlash2 confidence/cold vs reused 29K/长输出；显存差与 acceptance 同时记录。
- **[B18](CROSS_ENGINE_INVENTORY.md) Dynamic vision overlay / 空闲释放显存、按需借用** — D；与 Gyro vision lease/elastic cache 统一 ledger，异常释放
- **[SP02](CROSS_ENGINE_INVENTORY.md) VRAM reserve 以 near-limit needle/OOM 门槛决定** — D；旧700MiB、400/450 OOM 不套用；实际 graph/PLE/draft/vision
- **[N11](CROSS_ENGINE_INVENTORY.md) Vision overlay residency** — D；idle 不占塔权重，lease/reclaim/OOM correctness
- **[N51](CROSS_ENGINE_INVENTORY.md) Overlay eviction rank / vision encode window startup guard** — D；统一 draft/head/embedding/vision 等账本；避免资源变小后借用失败，异常恢复

- **[H12](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Vision overlay、embedding/PLE/dense cold components placement、headless reserve** — 根据执行路径移出非热数据；每 token 频繁访问的 head/dense/PLE 可能因 PCIe 或 CPU 反而更慢；测读字节与延迟（专题研究候选，未实测；与已有机制去重，不预设收益。）
- **[H14](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 并行队列/多会话的静态预留按实际占用缩减** — 单用户主场景释放未用 slot/KV/graph pool，保持服务扩展能力；明确不同 max slots 配置，不能将并发降级冒充无损性能提升（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T16-05 Runtime allocation、scratch/buffer pool、fragmentation

- **[M06](OPTIMIZATION_INVENTORY.md) Runtime allocation/scratch reuse、buffer pool、fragmentation** — trace allocation 和 graph 资源，长期压力与异常 rollback；RSS、locked、page cache 分开；B/P1–P2

- **[H11](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) Graph/scratch/workspace lifetime reuse、prefill chunk 自适应、CUDA stack cap** — #9021/#9092、#4039/#4283；禁止在途复用，按阶段重用物理页；测 TTFT、decode、register/local memory、峰值，保持 default-off（专题研究候选，未实测；与已有机制去重，不预设收益。）

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP16 CUDA stack cap 与 Linux VRAM resident page-cache eviction** — stack cap 前确认 ptxas/local/运行风险；仅释放可回收文件缓存，保留 host mirror 所需页面，不破坏 I/O。 来源：[#9092](https://github.com/Niko1221/Strata/pull/9092)/[#9093](https://github.com/Niko1221/Strata/pull/9093)/[#9141](https://github.com/Niko1221/Strata/pull/9141)。

## 17. 会话、Prefix、Checkpoint 与持久化恢复

正确性覆盖真实 token prefix、GDN/KV、Loop/quant/model identity。

### T17-01 Disk spill、restart cache、shutdown flush/sidecar

- **[M03](OPTIMIZATION_INVENTORY.md) Persistent spill / restart cache（#2 #5）** — V2/V3 format、model/tokenizer/quant/KV/Loop namespace；原子写、崩溃恢复、损坏拒绝；B/P1
- **[J10](GYRO_DIRECT_COMMITS.md) 正常 shutdown RAM session flush / sidecar index / matched restore** — host test 曾通过，serve validation 待完成；崩溃一致性、索引校验、匹配拒绝
- **[SP42](CROSS_ENGINE_INVENTORY.md) #4226 持久化 disk conversation cache** — D；和 Gyro V2/V3、delta core、shutdown persistence 对比，恢复与原子写
- **[N08](CROSS_ENGINE_INVENTORY.md) Restart context store、持久化/远程存储作为扩展** — D；本地优先，原子索引、版本、权限、IO 与恢复性能

### T17-02 RAM-only park、prefix reuse、prompt checkpoints

- **[M04](OPTIMIZATION_INVENTORY.md) RAM-only parked session / snapshot restore（生产）** — 目标 GDN/KV/Loop state、长会话 admission、restore parity，降低 SSD write；B/P1
- **[B13](CROSS_ENGINE_INVENTORY.md) Prompt checkpoints、prefix reuse、保留 server hot caches** — D；结合 Gyro L2 checkpoint，验证 GDN/attention/PLE 状态及 namespace
- **[SP03](CROSS_ENGINE_INVENTORY.md) 会话 parking、checkpoint、prefix reuse** — D；旧8GiB 与高复用率只作参考，结合 M03–M05
- **[N07](CROSS_ENGINE_INVENTORY.md) Stable boundary checkpoint、被重写 reply/删除 reasoning 后局部重算** — D；真实 token prefix、模板、GDN/KV 状态，避免错误命中
- **[N17](CROSS_ENGINE_INVENTORY.md) Hybrid prefix cache 单 pass prefill、跨 pipeline/TP** — D（all 文档）；单卡 GDN/attention state 适配，目标支持范围核对

### T17-03 Session delta、checkpoint writer、incremental save、async I/O

- **[M05](OPTIMIZATION_INVENTORY.md) L2 writer budget / incremental checkpoint / async I/O** — writer affinity、prefix reuse、工作集与恢复速度；断电/异常、校验与淘汰；B/P2
- **[J09](GYRO_DIRECT_COMMITS.md) Session Delta Core / runtime KV snapshot provenance** — checkpoint 增量保存、base identity/CRC、offset/ranges、减少全量 KV 重写；官方 spill 集成仍待查
- **[J11](GYRO_DIRECT_COMMITS.md) L2 V2/V3：SAVEINC、RESTOREP、RESTOREPP、PROBE、PARKED control plane** — 旧 archive 与当前 runtime spill 分开；前缀恢复与 full restore、async writer、namespace、异常退出；原单 slot 限制需查
- **[J23](GYRO_DIRECT_COMMITS.md) session checkpoint prefix、异步 writer/增量归档、restore admission 与 reference controller** — session checkpoint prefix、异步 writer/增量归档、restore admission 与 reference controller；不得把只恢复 token 视为完整 GDN/KV 状态恢复。
- **[SP19](CROSS_ENGINE_INVENTORY.md) Upstream async checkpoint vs pinned bounce buffer** — R；bounce 旧无改善，检查 STRATA_CKPT_ASYNC 与 delta/park 组合

### T17-04 Restore determinism、cache replacement replay

- **[SP31](CROSS_ENGINE_INVENTORY.md) KV replacement replay 及 restore determinism** — D/R；旧 KV 已高命中，CPU/GPU rounding drift 可影响 restore 比对，先固定 placement 再动态复测

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP17 Host-RAM prompt-end checkpoint pool、checkpoint buffer recycle** — .strata checkpoint 跨引擎借鉴；evicted snapshots 复用 buffer，prefix+state 验证。 来源：[#9153](https://github.com/Niko1221/Strata/pull/9153)/[#8782](https://github.com/Niko1221/Strata/pull/8782)。
- **UP18 Session v3 incremental append、per-stage v2 save/restore** — 格式版本、checksum、崩溃恢复、单/多 GPU ownership；核对原 Gyro V2/V3，不假设兼容。 来源：[#9143](https://github.com/Niko1221/Strata/pull/9143)/[#9142](https://github.com/Niko1221/Strata/pull/9142)/[#4310](https://github.com/Niko1221/Strata/pull/4310)。

## 18. 服务端、采样、Agent、工具与有效任务吞吐

语义或采样改动必须显式 opt-in，task success 与 kernel tok/s 分开。

### T18-01 Structured JSON、grammar、tool call constraint

- **[B20](CROSS_ENGINE_INVENTORY.md) Structured JSON 约束采样、减少工具失败和重试** — D；报告有效 Agent 成功率和 task latency，不以改变采样换 tok/s
- **[N22](CROSS_ENGINE_INVENTORY.md) Constrained JSON/schema/grammar/工具调用与 speculative backend 一致** — D；质量、CPU sampling overhead、device sampling 可研究

### T18-02 Device sampling、logits mask、异步 token streaming

- **[N30](CROSS_ENGINE_INVENTORY.md) Device-side sampling / logits shortlist / grammar mask、异步 token streaming** — H；减少 CPU/GPU synchronization；随机数/采样语义严格验证

### T18-03 Agent context、prefix、工具协议和 Code Mode

- **[J24](GYRO_DIRECT_COMMITS.md) 应用/服务层的 prefix reuse、agent context budget/optimizer、tool/vision guard、request scheduling、tokenizer/template、日志/观测、冷启动和失败恢复** — 应用/服务层的 prefix reuse、agent context budget/optimizer、tool/vision guard、request scheduling、tokenizer/template、日志/观测、冷启动和失败恢复；源码快照路径有这些模块，是否属于优化或原样上游代码待逐 diff 核实。
- **[SP22](CROSS_ENGINE_INVENTORY.md) Agent prefix、工具 schema/上下文管理、API streaming** — D/H；查 serve 实现和 retry、TTFT、task success；语义改动隔离
- **[SP48](CROSS_ENGINE_INVENTORY.md) Code Mode MCP / tool schema、减少工具调用往返** — D；任务级优化，评估 tool success、token count、wall time；不计模型 kernel tok/s

### T18-04 Reasoning budget、sampling default、loop/retry breaker

- **[SP21](CROSS_ENGINE_INVENTORY.md) 采样与 reasoning default、显式客户端参数优先** — D；服务效率/acceptance 可能变化，但改变 sampling/reasoning 不能计无损算子加速
- **[SP49](CROSS_ENGINE_INVENTORY.md) Reasoning budget/nudge、answer-room reserve、tool-result thinking cap** — D；改变生成策略，独立用户可选策略，固定质量任务对照，不能默认替换模型行为
- **[SP50](CROSS_ENGINE_INVENTORY.md) Agent repeated-call/edit-cycle breaker、tool name constraints、intent retry** — D；减少无效循环和重试，严格服务协议；可能改变输出，单独 Agent 功能实验

## 19. 系统、工程、诊断、编译与验证

可复现、真实 dispatch 与历史负证据，系统变更须授权。

### T19-01 I/O、page cache、THP、NUMA、RAM/PCIe/driver 系统调优

- **[M07](OPTIMIZATION_INVENTORY.md) I/O/SSD/page cache/THP/NUMA/CPU clocks/power** — 实机基线，避免干预生产；实测 mmap fault、reclaim、频率、能耗及温度；B/F/P2
- **[SP23](CROSS_ENGINE_INVENTORY.md) RAM 通道填充、ReBAR、PreferredIO、PCIe/driver** — D；实机诊断不擅改 BIOS/driver，目标双通道不可外推多通道收益
- **[SP24](CROSS_ENGINE_INVENTORY.md) gpu-unlock / LHR 特殊平台限制** — D；第三方、旧 GPU 特定限制；只登记是否有合法受支持替代，当前不安装/改固件/驱动或绕过限制
- **[SP25](CROSS_ENGINE_INVENTORY.md) LTO/march、allocator、SMT/C-states、hugetlbfs、governor/clock** — R；旧无明确价值或风险高；有目标证据才隔离复测，不改生产

### T19-02 Per-step profiler、GPU counters、trace、诊断开关扰动

- **[M08](OPTIMIZATION_INVENTORY.md) Per-step/KV/CPU/PCIe diagnostics（生产）** — 低扰动 trace，真实 dispatch、等待、bytes、tail；profiling on/off 对照；A/B/P0
- **[J17](GYRO_DIRECT_COMMITS.md) STRATA_LOOP_STEP_TIMING、STRATA_LOOP_KV_TIMING、STRATA_DECODE_TIMING、STRATA_VERIFY_PROFILE、fetch_window_diag** — STRATA_LOOP_STEP_TIMING、STRATA_LOOP_KV_TIMING、STRATA_DECODE_TIMING、STRATA_VERIFY_PROFILE、fetch_window_diag；GPU stamps 可能禁用 fused/overlap，不能把重度 profile 当正常性能。
- **[N54](CROSS_ENGINE_INVENTORY.md) NCU 实测 pipe、L1/DRAM、occupancy、stall counters vs 理论 roofline** — D；不得把计算 floor 当实测饱和；采用 target kernel counters，避免受错误瓶颈判断驱动

- **[H01](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 真实路由 Trace、驻留位图、资源与 CPU/GPU/PCIe 时间轴** — 记录实际模型/权重类型/逐层 expert blob/slot stride、resident bitmap、路由 (layer, expert, token, window, NT)、CPU/GPU 算子时间、copy bytes/start/end/dependency、资源账本。控制 profiling 扰动。（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T19-03 Build、ISA flags、patch provenance、default-off

- **[M09](OPTIMIZATION_INVENTORY.md) CMake/SM86/ISA flags、default-off、patch provenance（#11）** — 编译产物 hash、可复现脚本、feature gate/fallback、binary 实际路径；LTO/PGO 仅在 trace 支持下实验；A/B/P0
- **[J12](GYRO_DIRECT_COMMITS.md) Feature package contract：独立 selectable patches、base SHA、patch SHA256、test overlays** — 移植过程工程治理；测试在 disposable worktree；保留 default-off 与 provenance
- **[N33](CROSS_ENGINE_INVENTORY.md) 启动时资源校验、版本化 artifact、工具链 pin、每 kernel/端到端数学门槛** — D；工程验证与 target run provenance，非性能收益本身

### T19-04 Benchmark、ABBA noise floor、真实 prompts/质量门槛

- **[J25](GYRO_DIRECT_COMMITS.md) 原 ampere bench 单 kernel/聊天 latency、headless draft/长输出 profile、桌面记录** — 原 ampere bench 单 kernel/聊天 latency、headless draft/长输出 profile、桌面记录；保留失败、测试噪声和控制变量，比较 raw vs reported throughput。
- **[SP32](CROSS_ENGINE_INVENTORY.md) 同窗 ABBA、noise floor、token alignment、coding+needle 多门槛** — D；保留每项 adopted/rejected，质量/吞吐分开，测目标噪声而非继承其阈值
- **[N55](CROSS_ENGINE_INVENTORY.md) Real prompts vs synthetic repeated corpus、prefill PPL 不覆盖 verify-only 近似** — D；评估 verification error、长输出、真实 Agent；拒绝重复导致的虚高接受率

### 本轮新发现的上游候选（PR 自述，待源码与目标验证）

- **UP19 分层 opt-in 默认、环境变量极性、逃生开关** — 按实际 SM、geometry/quant guard；Tier1 0-ULP 声明须重测，Tier2 独立显式开启；逐开关可回退。 来源：[#8948](https://github.com/Niko1221/Strata/pull/8948)/[#9022](https://github.com/Niko1221/Strata/pull/9022)/[#8860](https://github.com/Niko1221/Strata/pull/8860)。
- **UP20 QsaScoreRows 9–16 row 越界 / regression 修复** — 验证窗口宽度与 chunk-by-8，属于正确性前置。 来源：[#9141](https://github.com/Niko1221/Strata/pull/9141)。

## 20. 多 GPU 与跨后端通用技术

当前单卡不优先，记录算法迁移与真实硬件限制。

### T20-01 Layer/expert split、cyclic loop、peer/P2P/TP/EP

- **[M10](OPTIMIZATION_INVENTORY.md) 多 GPU layer/expert split、P2P、pipeline** — 仅未来扩展，不纳入单卡优先级；跨引擎 .strata/其他 engine 只借鉴通用机制；F/Deferred
- **[J14](GYRO_DIRECT_COMMITS.md) cyclic split across recurrent core、per-pass isolated GDN/QSA、m_prev pinned host transfer、auto layer cost 按 T 加权、短显存优先容量** — cyclic split across recurrent core、per-pass isolated GDN/QSA、m_prev pinned host transfer、auto layer cost 按 T 加权、短显存优先容量；单卡当前不优先但保留未来。原 Loop 禁用 batch/pipeline-windows 等约束需验证。
- **[B22](CROSS_ENGINE_INVENTORY.md) 多 GPU peer vs layer split、异构放置** — D；当前单卡 defer；未来按 PCIe/topology、RAM 资源比较
- **[SP33](CROSS_ENGINE_INVENTORY.md) 双卡 layer split/peer、按卡 preset、上游补丁栈** — D；未来扩展及可复现工程；单卡优先，逐 patch 查许可
- **[N23](CROSS_ENGINE_INVENTORY.md) Multi-GPU pipeline/TP/EP、P2P/NCCL/RDMA** — D；单卡 defer；按实际 fork 支持和硬件限制验证

## 21. 改变数值或语义的独立实验

默认关闭；其他类别中有精度风险的项也须打 L2/L3 标签，不计无损收益。

### T21-01 Margin-gated prior、dynamic TopK、tail skip

- **[X01](OPTIMIZATION_INVENTORY.md) Margin-gated route prior（#26）** — 会改变路由/权重，目标 top8、margin 校准；保留 anchor，单独质量实验；B/P3
- **[X02](OPTIMIZATION_INVENTORY.md) CPU-miss-only dynamic TopK（#26）** — 改专家数量及 renormalization；旧仅 serial CUDA verify，实际 CUDA 证据不足；不得计无损收益；B/P3
- **[X04](OPTIMIZATION_INVENTORY.md) Tail skip（#13 #14）** — 历史明显重复退化；生产选择关闭。仅研究根因，不默认重启；F/P3
- **[SP34](CROSS_ENGINE_INVENTORY.md) Route tail skip / route prior** — R；有损，旧明确关闭，不进入无损路线

- **[H27](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) 改变路由或跳过专家不能算命中率提升（有损）** — router prior/dynamic TopK/tail skip 改变模型工作量，不是命中率优化；禁止通过改变专家选择/跳过专家提高统计指标；单独风险队列（专题研究候选，未实测；与已有机制去重，不预设收益。）

### T21-02 Fuzzy verify

- **[X03](OPTIMIZATION_INVENTORY.md) Fuzzy verify / STFUZ002（#18 #19）** — 近似验证可能改输出分布，重建目标 tokenizer guard；质量与 spec 统计独立；B/P3

### T21-03 CPU contribution 延后/跨层近似

- **[SP09](CROSS_ENGINE_INVENTORY.md) VERIFY_DEFER_CPU / threshold** — D；将 CPU 工作推迟/重排而非跳过的条件须查；若改变路由/精度列有损
- **[SP45](CROSS_ENGINE_INVENTORY.md) VERIFY_DEFER_CPU：轻量 CPU expert contribution 延后一个层次** — D；Speedy 文档明确其会改变 decode 输出；必须列 L2/L3，不能作为默认无损 DAG 调度

### T21-04 权重重新量化、KV/GDN/draft 精度改动

- **[X05](OPTIMIZATION_INVENTORY.md) 改权重精度、近似重编码、KV 量化切换** — 与 UD-Q4_K_XL 原权重保持方案隔离；上下文/检索/数值风险及完整质量门禁；F/P3
- **[N49](CROSS_ENGINE_INVENTORY.md) FP16 GDN state、Q4/Q6 head/embed、低比特 draft experts** — D；内存换质量的独立实验，校验长 context/state replay；主线保留原 XL

- **[H25](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) GPU 部分专家二次量化、Host 保留原权重（有损）** — 只将部分专家在 GPU 中低精度重编码（如原格式→更低 bit），保留原始 host copy；会随 placement 产生不同数学结果，不能称原 UD-Q4_K_XL 无损。须检查专家/层敏感性、混合量化、路由不变、logits/KL/工具/代码/长上下文、placement consistency。若 miss 时使用原权重、hit 时低精度，必须单独评估动态误差、spec accept 与 session restore。不能假定 GPU 压缩越低越好，也不能仅测 PPL。（专题研究候选，未实测；与已有机制去重，不预设收益。）
- **[H26](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md) KV/HC/GDN/embedding/head/draft 降精度（有损）** — KV/HC/GDN/embedding/head/draft 等低精度；区分 storage precision 与 compute precision、不同 state/format；只在用户接受独立质量实验时实施，原始 XL 保留基线。KV 已用量化时也不一定可再降。（专题研究候选，未实测；与已有机制去重，不预设收益。）

## 横向核心研究目标：减少 CPU 专家关键路径（显存、驻留、PCIe 联合）

用户报告当前专家 GPU 命中约70%、PCIe利用率低、非驻留专家多走 CPU；真实统计口径、模型和环境须核实，不视为目标 Qwen4 基线。优化目标是 committed tokens / wall time 与 P95/P99，并保持原权重、长上下文和质量；resident hit 与 staged GPU execution 分开。若路由调用总量不变，从70%到85%仅表示 miss 调用量减半，不意味着吞吐翻倍。

三条联合路线：① 同精度下回收 Dense/权重副本/专家 padding/KV/draft/workspace/闲置 slot 的物理显存（01/05/07/10/13/16）；② 同容量提高按 CPU 关键路径节省/字节加权的驻留价值（07）；③ 将合适的非驻留专家通过 PCIe staging 交给 GPU，按真实 NT/量化/队列结束时间和可隐藏传输动态分流（08），CPU保留适合的尾部工作。低平均 PCIe 利用率不保证关键路径存在 slack。H25–H27 放在21类有损隔离队列。

执行顺序：P0 真实路由 Trace、内存账本、每窗 CPU/PCIe/GPU 时间轴和离线容量—命中曲线；P1 同容量策略 A/B、无损释放显存、动态 miss offload；P2 cache 容量×staging×placement×draft 联合搜索与分片/预取；P3 压缩研究及独立有损实验。输出 expert_route_trace schema、cache_curve.csv、cache_policy_replay.csv、memory_ledger.csv、miss_lane_cost.csv、timeline/critical_path.md、联合 A/B 与质量/风险/回滚报告。详细原始研究与假设见 [专题来源档案](EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md)。专题条目已经归入各技术族，不作为独立主类别或额外技术数量重复统计。

## 完整性与去重规则

- 每个独立机制创建 canonical ID，来源记录、PR、commit、文件/函数、diff hunk、测试与它多对多映射。复合原记录可拆到多个 canonical ID；相同机制的多个实现保留 variant，不重复计数。相同代码的不同 backport、rebase、合并/整合 PR 用 patch-id/range-diff 和语义核对。
- 上游新线索（UP01–UP20）仍未去重，特别 #9141 汇总 #8860 及多个前置 PR；不能按 PR 数或本目录条数计算优化数量。所有失败/回退/非 SM86/非 GGUF 项保留，标原因与重测条件。
- 补齐所有 upstream PR、直接提交、已删除分支及所有外部源，按 [审计规范](UPSTREAM_PR_AUDIT.md) 执行。分类不受本21类限制，发现新技术增设或拆分，不得以搜索词筛掉未命中的性能相关变更。
- 验证分类、量化映射、依赖 DAG、证据等级与性能门禁参见 [VALIDATION_ROADMAP.md](VALIDATION_ROADMAP.md)。
