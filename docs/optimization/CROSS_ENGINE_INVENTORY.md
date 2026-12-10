# 跨项目全链路优化候选库：Basalt、Speedy、NInfer

研究目标仍为 RTX 3080 12GB / SM86、64GB RAM、Unsloth Qwen4-35B-A3B UD-Q4_K_XL 的 Strata 原生 GGUF 引擎。此处不限制为 GPU kernel：加载、CPU、GPU、PCIe、RAM/SSD、调度、cache、draft、prefill/decode、服务端、质量和工程均入库。

证据标记：D=本轮读取项目公开文档，项目自述（并非我们实测）；H=技术假设或进一步挖掘方向，尚未确认该项目实现；R=项目文档记录曾拒绝/限制/失败。每个 ID 是来源线索，可能对应已有候选 ID；最终审计需按独立技术去重，不能把这里的行数加到80项作为最终数量。

## 1. Basalt：通用推理架构与 Ampere 适配

来源：[Basalt](https://github.com/jesdga95/basalt)、[官网/基准方法](https://basalt.jgulfo.com/)、[Basalt Ampere](https://github.com/penchopenchov/basalt-ampere)、[Ampere 验证](https://github.com/penchopenchov/basalt-ampere/blob/main/docs/ampere.md)、[上下文及 warm start](https://github.com/penchopenchov/basalt-ampere/blob/main/docs/ampere-context.md)。主线针对 Blackwell；Ampere fork 是另一个源码来源，不要将两者支持能力混为一谈。主线支持 Qwen4；Ampere 文档主要以 Flash-Next IQ3 系列和 RTX3090 验证。以下技术需要按目标实际 quant/geometry 重评。

| ID | 技术 | 证据/迁移约束 |
|---|---|---|
| B01 | VRAM/RAM/SSD 多层 expert placement、peer GPU | D；单卡先做 host tier；SSD 作容量兜底，不默认认为快 |
| B02 | 统一模型资源 planner、pack sections 分离、冷启动 probe | D；原始 GGUF tensor 与 native pack bytes 对账，避免重复副本 |
| B03 | 按实际内存预留 RAM resident expert cache，serve guard/emergency floor | D；64GB 与 12GB VRAM 重新建模，避免长 prefill 抢占 |
| B04 | 弹性 KV：按真实长度增长、从 expert cache 让出显存 | D；和 R10/R11/A04 对照，VMM/graph/slot lifetime |
| B05 | 内置 expert ranking、prefill routing count 初始化 decode adaptation | D；按目标模型 routing 及 NT/byte/cost，冷暖 A/B |
| B06 | learned expert profile 保存/恢复、周期与 shutdown flush | D；模型 revision/quant/hardware 绑定，原主题偏差及冷启动退化 |
| B07 | 按专家成本估算 CPU vs staged GPU，single-window RAM staging | D；不同 quant 与 NT；原 Ampere 实验输出变化，先 L2/LX 隔离，PPL/KLD 未通过完整验证 |
| B08 | Mixed layer blob staging stride、host alias refresh | D；最大 blob padding vs size class，placement 变化后的 source address lifetime |
| B09 | Captured cross-stream replay：copy + grouped experts | D；CUDA Graph、copy/compute overlap、fence、正确性与误预测成本 |
| B10 | SSD PLE row cache、direct/mapped byte identity | D；64GB 若能全驻 RAM 也比较，避免照搬旧大型 table；行缓存与 expert profile 独立 |
| B11 | 异步 PLE/disk read tickets、partial completion、取消计数 | D；并发 I/O 与 teardown，Linux io_uring 可作为 H 候选，不宣称已实现于目标 |
| B12 | I/O progress-aware stall watchdog | D；只有真实读进度延长超时，不伪造心跳；长 agent prompt 不误重启 |
| B13 | Prompt checkpoints、prefix reuse、保留 server hot caches | D；结合 Gyro L2 checkpoint，验证 GDN/attention/PLE 状态及 namespace |
| B14 | 量化形状与 window 专用 Tensor Core dispatch（IQ3_S、IQ4_XS） | D；基于 SM86 具体 shape/win crossover，目标 XL 真实格式重做；不是所有窗口都更快 |
| B15 | DP4A 与 Tensor Core 双路径、sentinel write/真实 dispatch 检查 | D；microbench parity 和实际 launch gate；RTX3080 重测 |
| B16 | Software NVFP4 dequant/MMQ/decode fallback | D；仅作为 ISA/布局思想，目标 K quant 不强行转 NVFP4 |
| B17 | Hyperconnection prefill cuBLAS width-boundary 数值处理 | D；研究不同窗口宽度 reduction parity、HC fusion |
| B18 | Dynamic vision overlay / 空闲释放显存、按需借用 | D；与 Gyro vision lease/elastic cache 统一 ledger，异常释放 |
| B19 | MTP/DFlash2 按模型选择、draft head 优化 | D；Qwen4 专属权重与 tokenizer，准确 verify；不能移植 Flash-Next head |
| B20 | Structured JSON 约束采样、减少工具失败和重试 | D；报告有效 Agent 成功率和 task latency，不以改变采样换 tok/s |
| B21 | Offline pack conversion、模型组件分区、模型特定 build | D；仅研究 bit-exact repack；有损 re-quant、STQ trellis 另列，不改变目标 XL 权重 |
| B22 | 多 GPU peer vs layer split、异构放置 | D；当前单卡 defer；未来按 PCIe/topology、RAM 资源比较 |
| B23 | PLE read coalescing、NVMe queue depth、row hotness/预取、prefill 读计算流水 | H；源码查证并设计目标实验，不宣称已有 |
| B24 | Cache replacement 与 memory planner joint optimization、per-layer bytes/NT/latency cost | H；与原 R02/R04/R09/R12 去重，实测关键路径 |
| B25 | SSD keep-alive、激进 prefill share、placement/worker 参数变化 | R；原 Ampere 文档无可靠获益或碰 RAM guard；有新原因才重试 |
| B26 | Blackwell TMA/cluster/native FP4/FP8 等 | D；SM86 不具备原生硬件通路，仅借 tile、流水、融合和调度原理；不直接移植指令 |

后续源码必查：src、include/basalt、cmake/target_arch、tools/转换、serve、tests、配置/bench/probe、全部 refs/PR/commit；主线与 Ampere port 分别确定 base，确认不同 precision、CPU tier、RAM/SSD、expert adaptation、prefill、attention、GDN/HC、PLE、draft、serve、vision 所有 dispatch。抓取当前 SHA 和逐文件证据，不只查 README。

## 2. Speedy：30 系全栈调优与负面结果

来源：[Speedy](https://github.com/DevDock-AI/Speedy)、[TUNING-HISTORY](https://github.com/DevDock-AI/Speedy/blob/main/docs/TUNING-HISTORY.md)、[CONFIGS](https://github.com/DevDock-AI/Speedy/blob/main/docs/CONFIGS.md)、[SPEEDY.md](https://github.com/DevDock-AI/Speedy/blob/main/SPEEDY.md)、[SPEEDY_DEFAULTS](https://github.com/DevDock-AI/Speedy/blob/main/docs/SPEEDY_DEFAULTS.md)、[BENCHMARKS](https://github.com/DevDock-AI/Speedy/blob/main/docs/BENCHMARKS.md)。基于 Strata 的 fork，公开调优记录有 RTX3080 10GB/Threadripper 多通道内存条件，不能直接套用目标 12GB/桌面双通道 CPU。原 Speedy 新增代码为非商业许可（以当前 LICENSE 为准，见 [LICENSE](https://github.com/DevDock-AI/Speedy/blob/main/LICENSE)）；仅记录技术与独立验证，未核实许可不得复制代码/patch、公开再分发，原 Strata MIT 与第三方各自许可证需独立追踪。

| ID | 技术线索 | 证据/迁移约束 |
|---|---|---|
| SP01 | INT8 KV + 部分 GPU resident + pinned RAM 流式访问 | D；旧 20480 cells/层只是参考，实测目标 attention/长上下文 |
| SP02 | VRAM reserve 以 near-limit needle/OOM 门槛决定 | D；旧700MiB、400/450 OOM 不套用；实际 graph/PLE/draft/vision |
| SP03 | 会话 parking、checkpoint、prefix reuse | D；旧8GiB 与高复用率只作参考，结合 M03–M05 |
| SP04 | MTP spec depth/confidence 联合选择 | D；旧 spec4/min-p .5 不继承，目标 MTP vs DFlash2 vs none |
| SP05 | 自动 expert cache 与 prefill chunk planner | D；基于可用 VRAM 与 workspace，避免手动 chunk 被 clamp |
| SP06 | 异步 adaptive exchange、swap budget | D；旧80不是目标最优，与 inclusive/dampener/EMA 组合消融 |
| SP07 | measured pool affinity | D；不同 CPU/P-E拓扑重新测，不假设旧 Zen3/Threadripper |
| SP08 | PIN_BY_NEED、EXPDEC、EXCHANGE_ROTATE、ATTN_DAILY | D；实际符号、语义、依赖、是否上游已有逐项验证 |
| SP09 | VERIFY_DEFER_CPU / threshold | D；将 CPU 工作推迟/重排而非跳过的条件须查；若改变路由/精度列有损 |
| SP10 | Prompt IMMA attention（A4） | D；目标 shape 和 attention 格式必须匹配，和 decode IMMA 分开验 |
| SP11 | KV prefetch / block reuse | D；先测 miss rate、PCIe overlap，长 context 与 expert traffic 竞争 |
| SP12 | HC Q8 与 resident budget | D；实际 HC tensor 是否原始量化；转换权重若非 exact 独立有损组 |
| SP13 | Byte/cost-aware slot pricing（J13） | D；查实现定义；与 R02/R09 去重 |
| SP14 | Linux PSI memory-pressure shedding（C4） | D；opt-in，作为 RAM guard 上层反馈；触发、回收优先级、恢复正确性 |
| SP15 | PREFILL_CPU_SHARE=0 GPU+PCIe vs CPU prefill | D；旧 CPU/内存条件下选择 GPU，目标 270K Plus 按工作量测 |
| SP16 | Fused INT8 prefill vs dequant+FP16 | D；实际 K-quant/IQ 类型、NT、SM86、workspace/traffic；不要照搬 Q2 数据 |
| SP17 | PF_GROUP_SCRATCH、PF_HC_REGION、减少 chunk bytes/token | D；追踪上游 #4039 / #4283、融合/streaming 的具体 patch 与适用格式 |
| SP18 | Streaming prefill threshold per pack | R；旧 Q4/其他 quant 结果不同、部分未 ABBA，目标重新评估 |
| SP19 | Upstream async checkpoint vs pinned bounce buffer | R；bounce 旧无改善，检查 STRATA_CKPT_ASYNC 与 delta/park 组合 |
| SP20 | 1M preset/YaRN extension 与 client context limit | D；目标模型是否原生支持、长检索质量及真实资源，不能承诺1M |
| SP21 | 采样与 reasoning default、显式客户端参数优先 | D；服务效率/acceptance 可能变化，但改变 sampling/reasoning 不能计无损算子加速 |
| SP22 | Agent prefix、工具 schema/上下文管理、API streaming | D/H；查 serve 实现和 retry、TTFT、task success；语义改动隔离 |
| SP23 | RAM 通道填充、ReBAR、PreferredIO、PCIe/driver | D；实机诊断不擅改 BIOS/driver，目标双通道不可外推多通道收益 |
| SP24 | gpu-unlock / LHR 特殊平台限制 | D；第三方、旧 GPU 特定限制；只登记是否有合法受支持替代，当前不安装/改固件/驱动或绕过限制 |
| SP25 | LTO/march、allocator、SMT/C-states、hugetlbfs、governor/clock | R；旧无明确价值或风险高；有目标证据才隔离复测，不改生产 |
| SP26 | CPU per-expert GU→down ready、低同步 handoff | R；旧 ready 实验在噪声内；与 Gyro DAG 对照，不能因此排除目标 |
| SP27 | native_mma INT8 decode、F16 WMMA、MMVQ_IL_PF、GRAPH_PRIO | R；旧零/小收益或未建，实际 shape/NT/trace 有新理由再试 |
| SP28 | SLRU/arena placement/rerank-adapt-every1/head alias | R；旧收益不足或退化，保留作为替换策略负证据 |
| SP29 | KQ256、QSA_ROWS、MMQ_DIRECT、AVX2 multi-row | R；旧 KQ256 无增益、QSA rows无增益、direct 未推进；目标 AVX-VNNI 与格式不同，按真实 dispatch 重评 |
| SP30 | Lookup chain/suffix draft、spec3/5/6、no MTP | R；旧场景 MTP-only 优先；目标专属 drafter 和 workload 重新搜索 |
| SP31 | KV replacement replay 及 restore determinism | D/R；旧 KV 已高命中，CPU/GPU rounding drift 可影响 restore 比对，先固定 placement 再动态复测 |
| SP32 | 同窗 ABBA、noise floor、token alignment、coding+needle 多门槛 | D；保留每项 adopted/rejected，质量/吞吐分开，测目标噪声而非继承其阈值 |
| SP33 | 双卡 layer split/peer、按卡 preset、上游补丁栈 | D；未来扩展及可复现工程；单卡优先，逐 patch 查许可 |
| SP34 | Route tail skip / route prior | R；有损，旧明确关闭，不进入无损路线 |

审计不得遗漏 docs、SPEEDY.md、配置生成器 configs/、engine、serve、tools/bench、历史 adoption/rejection、原上游 PR（已知 #2689/#2690/#4039/#4283 及 NOTICE 中全部相关引用），当前最新 refs/commit 及未合并实验。若日志由维护者保存而未公开，明确证据缺口。不能把该 fork 基于旧上游的改善全部当成相对当前 Qwen4 的新优化。

## 3. NInfer：极致 GPU 执行与推理运行时

来源：[NInfer](https://github.com/Neroued/ninfer)、[原项目 README](https://github.com/Neroued/ninfer/blob/master/README.md)、[AGENTS](https://github.com/Neroued/ninfer/blob/master/AGENTS.md)、[NInfer-3090](https://github.com/ashalliants/ninfer-3090)、[NInfer-all](https://github.com/SalvazUnity/ninfer-all)、[Infernix](https://github.com/Wallawalla47/Infernix)。主线面向 sm120a/121a；3090 fork 提供 SM86 实现，另有 V100；all 为聚合分支，独立确认实际来源、版本、许可。原项目支持 Qwen4；不同 fork 的支持不自动等同。重点挖掘极致 GPU kernel，但不忽视 CPU offload/服务状态管理。

| ID | 技术 | 证据/迁移条件 |
|---|---|---|
| N01 | CUDA Graph capture/replay、按 ready cohort decode | D；固定 shape/address、动态 lane、graph cache 与 host sync |
| N02 | 固定容量 C1–C8 cohort，安全 generation boundary 插入请求，跳过空 lane | D；目标单用户优先，资源上限与 p95，continuous batching 不能盲改 |
| N03 | ReplaySSM state transaction（draft/verify） | D；与 Qwen4 GDN state 适配，accepted/rejected replay、rollback、降低多状态副本显存 |
| N04 | Paged KV、shared pool 不静态切 lane、prefix reuse | D；目标 attention layout/quant，和 elastic expert cache 资源协调 |
| N05 | BF16/int8/FP8 storage/rk4v4、多层混合 KV | D；SM86 FP8 storage 不等于原生 FP8 Tensor Core，精度/内存/长检索独立测 |
| N06 | Host-tier context cache、共享 pinned budget、自动 host sizing | D；与 Gyro RAM-only/L2/PLE/expert 同一账本 |
| N07 | Stable boundary checkpoint、被重写 reply/删除 reasoning 后局部重算 | D；真实 token prefix、模板、GDN/KV 状态，避免错误命中 |
| N08 | Restart context store、持久化/远程存储作为扩展 | D；本地优先，原子索引、版本、权限、IO 与恢复性能 |
| N09 | MTP/DFlash2、optimized proposal head、draft count | D；目标专属 drafter，full head vs shortlist，保证 verifier 语义 |
| N10 | Spec 多模态 per-sequence rope_delta/position | D；如果支持 vision，verify continuation 与普通路径一致 |
| N11 | Vision overlay residency | D；idle 不占塔权重，lease/reclaim/OOM correctness |
| N12 | 量化 artifact exact conversion / GGUF block format import | D；只做 byte-exact/数学等价的目标权重布局；转换到 groupwise 量化需单独质量分析 |
| N13 | Ampere A16 dequant fallback for FP8/NVFP4 stored weights | D；不同于原生 FP8/FP4，目标 K quant 不变 |
| N14 | LFRU expert cache、warm-start route profile | D（3090 README 对 Infernix 归属说明）；与 Gyro adaptive fetch/EMA 比较，统计 distinct/byte/cost |
| N15 | Sparse offloaded MoE：route/dispatch/staging/CPU worker/miss service | D（同上）；追踪 canonical arithmetic、CPU/GPU miss、队列、真实量化 |
| N16 | RAM/VRAM ledger、elastic VMM KV、VRAM monitor | D（同上）；资源 lease/动态扩容/失败恢复，避免固定预算过度预留 |
| N17 | Hybrid prefix cache 单 pass prefill、跨 pipeline/TP | D（all 文档）；单卡 GDN/attention state 适配，目标支持范围核对 |
| N18 | Lookup ngram 保存匹配 occurrence、避免混合两个文件版本 | D（all）；Agent 文件复制场景、完整 verify |
| N19 | Drafter expert resident budget、host/disk draft experts | D（all）；Qwen4 MTP/DFlash2 实际 drafter 结构决定，别套 DSpark |
| N20 | BF16 KV bits 压缩/packed representation | D（all）；确认是否 exact、解压成本，目标 KV 支持需查 |
| N21 | Bounded admission、request timeline、Prometheus、dispatch/acceptance telemetry | D；减少队列抖动，任务级性能与资源准入 |
| N22 | Constrained JSON/schema/grammar/工具调用与 speculative backend 一致 | D；质量、CPU sampling overhead、device sampling 可研究 |
| N23 | Multi-GPU pipeline/TP/EP、P2P/NCCL/RDMA | D；单卡 defer；按实际 fork 支持和硬件限制验证 |
| N24 | Q4/K-quant fused dequant+MMA / small-M GEMV / groupwise layout | H；查 SM86 fork 源码，按真实 GGUF types、shape/NT 对照 Strata；不认为 groupwise 等价 |
| N25 | GPU kernel fusion：RMSNorm/residual、QKV、RoPE、GDN、HC、router/topK、MoE combine | H；逐源码发现实际 fused chain，严格状态与浮点 parity |
| N26 | Persistent scheduling / megakernel / device-side launch elimination | H；查实际实现，避免假称 NInfer 已有；跨 CPU expert wait 不宜盲做全模型 megakernel |
| N27 | Split-K、warp shuffle、register tiling、vector load、shared memory swizzle、cp.async double buffering | H；SM86 支持能力内重写，ptxas/SASS/Nsight 查真实内核 |
| N28 | Weight bandwidth saturation：packed scales/activation reuse/quant dot/epilogue fusion、workspace arena | H；比较 memory transactions、occupancy、L2/DRAM、spill、CUDA Graph 地址 |
| N29 | GPU-only fast path、device route profile、compact expert jobs、segmented combine | H；追踪动态分派与 CPU fallback，减少 host readback；保持 canonical math |
| N30 | Device-side sampling / logits shortlist / grammar mask、异步 token streaming | H；减少 CPU/GPU synchronization；随机数/采样语义严格验证 |
| N31 | Attention/GDN 状态访存、online softmax、paged flash attention、state replay vs copy | H；查真实实现与 geometry，非专家串行瓶颈 trace 后优先 |
| N32 | Blackwell TMA/cluster/FP4/FP8 MMA 硬件路径 | D；SM86 不支持，保留算法思想，禁止直接搬指令或宣称 FP8 native |
| N33 | 启动时资源校验、版本化 artifact、工具链 pin、每 kernel/端到端数学门槛 | D；工程验证与 target run provenance，非性能收益本身 |

## 4. 跨源去重与下一步完整性门槛

- 建立 source→candidate→canonical optimization ID 多对多映射。例如 B04/N16/R10/R11 是同一弹性资源家族但具体机制可能独立；B05/B06/N14/R02 与 Gyro profile/EMA 不盲合并；SP26 与 S01 比较真实 DAG；N03 与 A05/Loop rollback 比较；SP17 与上游 prefill scratch 去重；B07/R12/R13/N15 比较 staging、CPU/GPU 分工和 canonical math。
- 对每个外部 repo 固定 remote、default branch/HEAD、release tag、许可证、上游 merge-base；枚举 refs、PR、commit、revert、kernel dispatch、配置、bench、doc；每个文件与 commit scope 都需覆盖账本。源文档级线索不得标为源码验证通过。
- 外部方案即使目标不是 SM86 或不是 GGUF，也登记机制；只有硬件指令、量化格式或模型语义真正不兼容才判 D，算法可借鉴则 C/F。所有需改权重/路由/采样/verify 的单列。
- 尤其注意 Speedy 新增代码的许可限制：研究思想与公开测试方法，不复制受限源码；若需复用获得许可或按允许范围独立实现，记录来源及许可证。Basalt/NInfer/各 fork 也逐文件检查 THIRD_PARTY_LICENSES/NOTICE。
- 参考 [Gyro 非 PR 审计](GYRO_DIRECT_COMMITS.md)、[既有清单](OPTIMIZATION_INVENTORY.md)、[验证路线](VALIDATION_ROADMAP.md)。最终交付逐来源覆盖报告、真实 target tensor inventory、dedup、canonical CSV、未确认/不可访问/不适用理由。先整理全部可能性，不开始实现，不跑生产测试。
