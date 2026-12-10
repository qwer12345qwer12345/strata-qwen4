# 优化候选资产清单（讨论版）

本清单为 Gyro-M → Qwen4 UD-Q4_K_XL 迁移研究的种子库，覆盖此前讨论中具有可行性或值得条件复测的技术。并非已完成的全量代码审计。编号为候选 ID，Codex 应按实际 diff 拆分或去重，保留映射。所有收益待目标模型、真实量化分布及目标硬件验证。来源编号均指旧仓库 [Strata PR](https://github.com/qwer12345qwer12345/Strata/pulls)，见 [来源索引](SOURCE_INDEX.md)。

分类：A 可复用机制；B 需适配；C 需重写算子/实现；E 可能上游已有；F 条件研究。均为预判，非最终审计结论。P0 基线/正确性，P1 优先验证，P2 深度优化，P3 高风险或证据不足。默认无损，L1 浮点顺序差异也要验证；改变模型语义的方案单列。

## 1. Geometry、量化、加载与布局

| ID | 候选/来源 | 迁移条件、最小验证 | 预判 |
|---|---|---|---|
| G01 | Geometry 参数化、physical layer/visit 分离（生产 Loop） | 40层/2048 hidden/512 FFN/256专家/top8 仅为参考；以实际 metadata 为准，消除旧 48层/2560/640/top10 假设；普通及 Loop 独立状态测试 | B/P0 |
| G02 | GGUF split、native pack、trunk/dense 直读（上游） | 检查各 shard tensor 原始 bytes、shape、quant type、row stride、offset、alignment；拆包前后逐张量一致 | E/P0 |
| G03 | Mixed quant layer-aware expert blob 与 slot | 真实 gate/up/down 类型及 bytes，按层分配/分 size class；避免固定 TQ2_T blob 尺寸；padding、尾部、异步复制边界验证 | B/P1 |
| G04 | mmap、lazy load、零拷贝/去重复副本 | 比较加载、page fault、RSS/locked/page cache 与冷暖延迟；权重只读生命周期和 LFS/shard 校验 | B/P1 |
| G05 | 预打包、cache blocking、权重布局转换 | 对实际 K-quant/IQ 等类型逐项评估，不能套 TQ LUT；量化语义不变，计入额外 RAM、加载和带宽 | C/P2 |

## 2. CPU 专家 Kernel

| ID | 候选/来源 | 迁移条件、最小验证 | 预判 |
|---|---|---|---|
| C01 | ISA runtime dispatch / AVX-VNNI（#1 #17） | 实测 CPUID/P/E；不假设 AVX512；针对实际量化格式检查 kq_avx2/kq_avx512/kq_dots_avx2/native_expert，验证 fallback | B/P0 |
| C02 | 上游 KQ256 multi-token（STRATA_KQ256） | 先核对实际格式覆盖和默认 gate；已有 Q4_K GU、Q5_1/Q8_0 down 等候选需按当前源码验证，Q6_K 等缺口勿猜测；NT 分布与 E2E | E/F/P1 |
| C03 | Fixed NT=1/2/3/4/6，扩展 8（#21 #24 #25） | 按真实 K-quant block 和尺寸设计 register tile；用实际 token/expert 直方图选择特化；非特化 fallback | C/P2 |
| C04 | Gate+Up AVX-VNNI cross-matrix fusion（#24） | 同量化或兼容布局才共享 decode/load；同 activation，重做寄存器分配和 K-quant scale/min 解码；反汇编无 spill，GU parity | C/P2 |
| C05 | Down multi-row / paired rows / zero-spill（#21 #25） | 512 down 输入与旧640不同；按量化 block 256（若适用）分块，NT별 A/B，真实反汇编；旧 NT 部分退化保留 | C/P2 |
| C06 | Cooperative shared activation unpack（#28） | K-quant 是否已有共享 Q8_K 缓冲及重复解包先查；跨 expert/row 复用、对齐、并发 lifetime | C/P2 |
| C07 | SwiGLU→activation quant 融合（#28） | Q8_0/1 的32块不能照搬 Q8_K 256块；保留 max/scale/sums 及 rounding 语义，测试极值/尾部、减少 FP32 中间写回 | C/P2 |
| C08 | Quant decode/scale/min 共享、weight reuse、multi-token dot | 真实 gate/up/down 类型独立研究；测内存流量与指令量、寄存器 spill，避免大 LUT/展开工作集 | C/P2 |
| C09 | Hadamard VNNI IQ4 CPU cache/M6（#17） | 原实现 TQK6/7 + Q8_0，不能直接用于 K-quant；仅在模型真实格式支持或新布局可保持权重语义时研究，转换近似单列 | F/P3 |
| C10 | P/E 核不同 kernel/tile、cache blocking | 根据各核心 throughput/L2、NT、quant 分配；避免指令假设及 E-core 尾部拖延 | B/C/P2 |

## 3. CPU 调度、线程与预取

| ID | 候选/来源 | 迁移条件、最小验证 | 预判 |
|---|---|---|---|
| S01 | Ready-only DAG / Mode10（#16 #20，生产） | GPU/CPU expert 到 GU→Quant→Down 依赖图，避免 blocked task；对比上游 STRATA_POOL_DEP，检查 epoch、publish/acquire 和死锁 | B/P1 |
| S02 | Guided slicing / task-size 自适应（#28） | 重新测 FFN512 的任务粒度、CAS 开销、critical path 与 E-core 尾部；静态/动态单独对照 | B/P1 |
| S03 | P/E cluster gate、worker affinity、host P-core（#16 #20） | 实际拓扑和 L2 共享；显式 CPU affinity、host participation、尾部任务优先；测不同 worker 数及 p95 | B/P1 |
| S04 | Worker count、PAUSE vs UMWAIT、atomic wait、wake latency（生产） | 旧 21 worker 不继承；对照 15/19/20/21/22/23 等合理范围，功耗、频率、尾延迟 | B/P1 |
| S05 | L2 writer / PLE worker 专属 affinity（#20） | 避免与 expert/host 争核及共享 L2；后台 writer 开关对照 | A/B/P1 |
| S06 | CPU idle prefetch / bounded shard prefetch（#27） | 旧 64KiB shard 只是参考；权重预取与 cache pollution、命中门禁、取消；TQ LUT 预取不直接迁移 | B/P2 |
| S07 | 队列、false sharing、epoch、细粒度同步、调度开销 | CPU trace 和 scheduler 热点证据，修复不必要原子/锁/唤醒，验证 memory ordering | B/F/P2 |

## 4. CUDA SM86 专家与 dense

| ID | 候选/来源 | 迁移条件、最小验证 | 预判 |
|---|---|---|---|
| U01 | SM86 native MMVQ/MMQ 与 Q4_OPT/QFUSE（上游） | 确认真实 quant/NT dispatch、router/GDN fast path，避免覆盖已有 fused 实现 | E/P0 |
| U02 | SM86 Gate+Up paired/fused（#1 #29） | TQ2_T row chunk 重写为实际 K-quant/IQ 布局；共享 activation fragment、DP4A/IMMA，检查 coalescing、寄存器和 occupancy | C/P2 |
| U03 | SM86 Down multi-row/subwarp（#29） | 重新选择 warp/tile，真实 NT、down type、shape，测试 ptxas spills/local/shared 与正确性 | C/P2 |
| U04 | GPU SwiGLU + Q8_1/实际 activation quant（#29） | 检查 QFUSE 已有融合，去重复 FP32 中间写回；按实际 quant scale 和 rounding 校验 | C/E/P2 |
| U05 | NT 特化、expert group、activation reuse | 根据 verify window 专家重复率，固定 NT 与通用 tile、grouped launch 比较 | B/C/P2 |
| U06 | TQ F16 prefill / Tensor Core（#7） | 新 K-quant dequant tile、FP16/INT8 TC、临时显存与数值，过去收益不足不得当成胜出 | C/F/P3 |
| U07 | Dense layout sweep（#10 #12） | generic reduction、B6、IL table、packed layout、INT8 TC、shape-specific dispatch；逐实际 dense/HC/output/router 矩阵复测，保留旧失败 | C/F/P2 |
| U08 | Dense L2 prefetch（生产实验） | 旧 2MiB/6MiB 竞争导致轻微变慢；实测 L2、DRAM 和当前 expert kernel 干扰 | F/P3 |
| U09 | CUDA Graph、persistent kernel、launch fusion、combine | 分析 host callback、graph fence、跨 stream 同步、地址稳定性、scratch 和 graph rebuild；不要破坏 slot lifetime | B/P1–P2 |
| U10 | GPU dense output head / router batch GEMV / projection fusion | 真实 shape/quant，融合与上游实现去重，保持 logits/topK parity | B/C/P2 |

## 5. Router、Expert Cache、PCIe 与异构调度

| ID | 候选/来源 | 迁移条件、最小验证 | 预判 |
|---|---|---|---|
| R01 | 256×8 GPU router / device plan（上游 Q4_OPT） | 旧 Top10→Top8，避免 GPU→host planning 同步；保持 topK/tie-breaking/normalize | E/B/P1 |
| R02 | CPU-cost weighted expert profile（生产） | 用实际 quant、NT、bytes、GPU/CPU cost 排序；与频次/byte-weighted profile 对照 | B/P1 |
| R03 | Adaptive Fetch resident RAM complement（#8） | exclusive host baseline、GPU promotion/demotion、D2H 与 H2D；按实际 blob bytes 而非旧 slot size | B/P1 |
| R04 | Inclusive Host immutable mirror（#15 #22） | RAM 允许时保留完整 expert 镜像，消除 eviction D2H copyback；同时测 PLE、KV、session、locked RAM 压力；不能假定带宽翻倍 | B/P1 |
| R05 | Adaptive dampener / soft anchors / pin fraction / cooldown（#15 #22） | 控制 churn，避免频繁 promotion；按实际 routed entries、window/physical visit，参数重新搜索 | B/P1 |
| R06 | Final physical visit gate / slot lifecycle（生产 #22） | Loop 与非 Loop 分别验证，禁止 in-flight slot 提前回收；graph fence/readback | B/P0–P1 |
| R07 | Physically bounded PCIe calibration（#23） | 热带宽探针、CPU payload-equivalent rate，消除固定2×/固定比例假设；实际重叠关键路径 | B/P1 |
| R08 | Symmetric decay / fast-slow EMA recovery（#23） | 避免重复 decay，路由分布漂移时回升；旧 decay=.85 不是目标最优；按 routed-entry 计 | B/P1 |
| R09 | Direct admission vs extra refill budget（#23） | 已发生 H2D 不重复计预算；额外 refill 用测得 slack 限额；统计 H2D/D2H 和 critical path | B/P1 |
| R10 | Global elastic expert cache / partial VMM commit（#3 #4，相关分支） | 确认真实实现而非分支名；按 bytes/size class，动态资源与事务 rollback，避免 graph 捕获地址失效 | B/F/P2 |
| R11 | Live memory / transactional resize（#3 #4） | VMM 映射、commit/decommit、fence、OOM failure injection 与容量事务一致性 | B/P1–P2 |
| R12 | NT-aware asymmetric cold placement（#27） | 多 token expert 的 CPU vs PCIe/GPU lane 成本不同；按层/格式/bytes/NT 动态分配；比较 wait-for-CPU/GPU | B/P1 |
| R13 | GPU lookahead / staging slot / completion fence（#27） | 预测未来 expert，异步预取，保护 staging ownership；旧 128 slot/160MiB 不直接继承，按字节预算 | B/P2 |
| R14 | Bounded online prefetch hit gate/cancel（#27） | 实时命中、带宽与误预测成本；与 admission 去重复，避免挤出热专家 | B/P2 |
| R15 | PCIe auto-share / hot probe / CPU prefill share（生产） | 用实际 PCIe lane、H2D、CPU/GPU overlap；PCIE_BALANCE 历史 CPU 加快但等待变大，端到端优先 | B/P1 |
| R16 | Pinned/mapped host、double buffer、async DMA/streams | 查上游实现及实际 pinned RAM 成本；独立 transfer 与 current compute overlap、取消和异常释放 | B/E/P2 |

## 6. Attention、KV、GDN、HC、PLE

| ID | 候选/来源 | 迁移条件、最小验证 | 预判 |
|---|---|---|---|
| A01 | K8V4 / split INT8 IMMA scoring（#1） | 对目标 attention geometry、KV 格式、context 和检索质量；比较 FP16/INT8 等实际支持格式，不能假设 K8V4 最优 | B/C/P2 |
| A02 | Tensor Core decode attention（#6） | 历史 parity 失败，有明显 divergence；仅修复并通过正确性门禁后复测，不默认启用 | F/P3 |
| A03 | QSA history probe / selected history reuse | 旧 probe 不等同加速；先确认 Qwen4 实际 attention 类型，重复选中历史复用及失效策略 | F/P2 |
| A04 | KV paging、elastic residency、offload、resolve/prefetch | 32K–1M 实际预算，减少长 context PCIe 与 resolve；与 expert cache、draft 资源竞争 | B/E/P2 |
| A05 | GDN/SSM state update、commit/rollback、single-token verify（上游） | GDN shape/HC、普通及 Loop 分开；state parity、accepted/rejected window rollback、fused QKV/beta/alpha/output | E/B/P1 |
| A06 | HC Q8_0 persistent read / QFUSE（#9） | 真实 HC 量化与布局，避免重复转换，验证 down/up/inject、浮点差异和 graph | B/C/P2 |
| A07 | GDN/HC/attention launch fusion / persistent layout | trace 非专家串行关键路径，减少 global read/write 和 launch，验证 state lifetime | C/P2 |
| A08 | Loop 通用 schedule/per-pass state isolation | Qwen4 adapter 需专属权重；不能移植 Gyro adapter，验证每 pass KV/GDN、workspace、state commit | B/P0–P2 |
| P01 | PLE 全量 RAM、mmap/direct I/O（生产） | 目标量化 PLE 容量以 metadata 为准；与旧大型 BF16 表不同，比较 page fault/SSD/locked RAM | B/P1 |
| P02 | PLE row gather、异步 prefetch/upload/dequant、stream overlap | 真实 row layout，批量 gather、CPU/GPU 执行路径、与 expert/prefill 竞争 | B/C/P2 |

## 7. 投机解码、Prefill、并发

| ID | 候选/来源 | 迁移条件、最小验证 | 预判 |
|---|---|---|---|
| D01 | Qwen4 MTP 与 DFlash2（上游） | 分别固定当前模型专属 drafter、tokenizer、tap；比较无 draft、MTP、DFlash2、lookup；旧权重不得迁移 | E/P0 |
| D02 | PCIe-aware adaptive spec width（#18 #19） | 用 accepted/committed tokens、distinct experts、NT reuse 与 lane latency 联合选择 width；旧 spec2/4 不能继承 | B/P1 |
| D03 | Draft confidence / adaptive window（生产） | 旧 .6 vs .8 历史收益仅作搜索起点；按 Agent/代码、长短 context 校准实际收益、quality parity | B/P1 |
| D04 | N-gram/lookup draft + neural draft | 检查上游已有实现，验证重复防护、tokenizer、正确 verify、cache footprint | B/E/P2 |
| D05 | Drafter VRAM / expert cache 联合分配 | MTP/DFlash2 成本按实际 load，比较同容量/同总显存两种公平基线，按窗口回报选择 | B/P1 |
| D06 | Chunked prefill / CPU share / scratch borrow / tile | 实际量化 GEMM、GPU/CPU overlap、长短 prompt；旧 F16 tile 无收益不代表新模型；测 TTFT 和 decode interference | B/C/P1–P2 |
| D07 | Continuous batching、multi-stream、decode priority / yield | 并发 1/2/4/8 单独评估，避免牺牲单用户主目标；共享资源、session isolation | B/E/P2 |

## 8. 内存、会话、I/O、工程

| ID | 候选/来源 | 迁移条件、最小验证 | 预判 |
|---|---|---|---|
| M01 | Headless VRAM reserve、vision/draft/scratch lease | 旧 Ultra headless floor 不适用；测驱动/graph/真实 GGUF memory budget，context guard | B/P1 |
| M02 | RAM guard / parked cache 上限与 restore reclaim（生产） | 旧 8GiB 上限不继承；关注 192–213K 曾有 order-0 pressure；测试 pinned RAM、OOM、恢复与无 swap | B/P1 |
| M03 | Persistent spill / restart cache（#2 #5） | V2/V3 format、model/tokenizer/quant/KV/Loop namespace；原子写、崩溃恢复、损坏拒绝 | B/P1 |
| M04 | RAM-only parked session / snapshot restore（生产） | 目标 GDN/KV/Loop state、长会话 admission、restore parity，降低 SSD write | B/P1 |
| M05 | L2 writer budget / incremental checkpoint / async I/O | writer affinity、prefix reuse、工作集与恢复速度；断电/异常、校验与淘汰 | B/P2 |
| M06 | Runtime allocation/scratch reuse、buffer pool、fragmentation | trace allocation 和 graph 资源，长期压力与异常 rollback；RSS、locked、page cache 分开 | B/P1–P2 |
| M07 | I/O/SSD/page cache/THP/NUMA/CPU clocks/power | 实机基线，避免干预生产；实测 mmap fault、reclaim、频率、能耗及温度 | B/F/P2 |
| M08 | Per-step/KV/CPU/PCIe diagnostics（生产） | 低扰动 trace，真实 dispatch、等待、bytes、tail；profiling on/off 对照 | A/B/P0 |
| M09 | CMake/SM86/ISA flags、default-off、patch provenance（#11） | 编译产物 hash、可复现脚本、feature gate/fallback、binary 实际路径；LTO/PGO 仅在 trace 支持下实验 | A/B/P0 |
| M10 | 多 GPU layer/expert split、P2P、pipeline | 仅未来扩展，不纳入单卡优先级；跨引擎 .strata/其他 engine 只借鉴通用机制 | F/Deferred |

## 9. 近似/有损实验（独立队列，默认关闭）

| ID | 候选/来源 | 风险及门槛 | 预判 |
|---|---|---|---|
| X01 | Margin-gated route prior（#26） | 会改变路由/权重，目标 top8、margin 校准；保留 anchor，单独质量实验 | B/P3 |
| X02 | CPU-miss-only dynamic TopK（#26） | 改专家数量及 renormalization；旧仅 serial CUDA verify，实际 CUDA 证据不足；不得计无损收益 | B/P3 |
| X03 | Fuzzy verify / STFUZ002（#18 #19） | 近似验证可能改输出分布，重建目标 tokenizer guard；质量与 spec 统计独立 | B/P3 |
| X04 | Tail skip（#13 #14） | 历史明显重复退化；生产选择关闭。仅研究根因，不默认重启 | F/P3 |
| X05 | 改权重精度、近似重编码、KV 量化切换 | 与 UD-Q4_K_XL 原权重保持方案隔离；上下文/检索/数值风险及完整质量门禁 | F/P3 |

## 10. 必须继续挖掘的覆盖面

上述 ID 不是上限。Codex 仍须遍历全部 refs/PR/历史删除、所有性能环境变量、CMake 宏、dispatch、实际 tensor 类型；发现缺失 kernel、上游重复优化、旧失败但新 geometry 可行方案，补录到正式 INVENTORY.csv。核对 shared expert、embedding/head、router、attention QKV/O、GDN beta/alpha、HC、PLE、MTP、prefill/decode 每个 tensor 的实际执行路径。所有候选建立来源、证据等级、迁移分类、依赖、风险及最小测试。详见 [测试路线](VALIDATION_ROADMAP.md)。
