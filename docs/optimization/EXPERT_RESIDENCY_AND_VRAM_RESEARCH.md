# 专家有效命中率、显存极限节省与低 PCIe 利用率联合研究

状态：研究候选，未实施、未实测。用户报告当前 GPU expert hit 约70%，PCIe 利用率较低，非显存专家多数由 CPU 执行；该数据所属模型、版本、workload、计数口径、PCIe 实际峰值与 trace 待核实，不能当成目标 Qwen4 UD-Q4_K_XL 的已测基线。目标 RTX3080 12GB / 64GB RAM / Qwen4 GGUF。主归属统一目录 07/08/10/16，关联 02/04/05/13/14/21；此专题不重复计入 canonical 优化数量。

## 1. 目标不是单一 hit rate，而是最短关键路径

分别报告 resident routed-entry hits、distinct-expert hits、byte-weighted hits、CPU work-weighted hits、GPU execution share（resident+staged）、CPU miss NT、每层/每窗 CPU wall、PCIe copy engine、GPU wait-for-CPU、GPU compute、route lookahead，P50/P95/P99。以已提交 token / 总 wall time 为最终指标。GPU 执行率与显存驻留命中率不能混称。

假设70%是 routed-entry hit，调用数/路由不变：80%意味着剩余 miss 从30%到20%（减少1/3），85%意味着减少1/2，90%意味着减少2/3。不是 E2E 收益。CPU miss 每个 distinct job 的 token 数和类型不同，GPU 路径本身可能成为新瓶颈。CPU lane 时间不能仅按 miss 数比例外推。若仅示例 CPU 串行可削减部分占总时间40%、其余不变且 miss 成本减半，则理想加速 1/(0.6+0.4*0.5)=1.25；实际按每窗 DAG overlap 重算。不要把 PCIe 低平均利用率视为已知存在可利用的关键路径空隙。

## 2. 首先建立命中率—显存曲线，而不是先动权重

- H01：记录实际模型/权重类型/逐层 expert blob/slot stride、resident bitmap、路由 (layer, expert, token, window, NT)、CPU/GPU 算子时间、copy bytes/start/end/dependency、资源账本。控制 profiling 扰动。
- H02：离线 replay 同一真实路由序列，按显存容量计算 static frequency、byte-aware/cost-aware static、layer quota、global cache、LRU/LFU/SLRU/LFRU、EMA/dampener 与未来知道的 upper bound（离线 oracle，不是生产可达值）。训练/验证 prompt 分离，避免 profile 数据泄漏。对混合大小用带字节容量约束的排序/优化；等大 slot 的 Belady 只作相应简化 oracle。
- H03：报告 0/128/256/512/768/1024/1536/2048MiB 额外缓存预算下的边际收益：routed hits、distinct jobs、CPU work-weighted hit、GPU executed share、预测关键路径；用实际 blob 计算新增 slots，不凭文件量化名称估计。某层热度高不代表每次 miss 最贵。找 knee，比较额外容量的收益 vs 相同容量重新分配。 
- H04：对每窗估算 CPU lane 与 PCIe/GPU lane 的暴露时间，对不可隐藏的 host/transfer/compute 单列。按专家 (layer, expert, quant, NT) 实测 CPU cost；成本权重是实际关键路径节省而非总工作量。根据 cache admission 和 future reuse 计入搬运成本及 churn。

## 3. 无损优先：压缩的是显存开销，不是模型精度

| ID | 方向 | 实施条件及最小实验 |
|---|---|---|
| H05 | Dense arena、Q8/HC/dense packed 副本消除、allocation granule | 上游 #9040/#9141；检查实际 Qwen4 GGUF 路径与原权重字节、256B 对齐；对比 allocator reserved/used/actual free，目标显存节省实测；保持同 expert placement 验数值 |
| H06 | 精确 expert byte layout、按 layer/quant size class、取消无用 padding | 计入 stride/alignment、VMM page size、offset table；压缩 padding 不得降低 coalescing 或破坏 graph 地址，按真正物理 commit 而非逻辑字节记账 |
| H07 | 原生 packed 权重直接计算、避免 decode/prepack 双副本 | 比较 packed direct vs compute layout；保持量化 code/scale/min 和逻辑权重，避免为省空间导致额外 dequant 或带宽退化 |
| H08 | Lossless entropy/bit packing、重复块去重、零块/稀疏编码（仅可行性） | 已量化 GGUF code 往往难以进一步无损压缩；先实测每层压缩率/索引/随机访问成本；只对有真实结构冗余且可高效 GPU 解码者推进，不能预设收益；稀疏零值不等于硬件支持的2:4 |
| H09 | KV elastic growth、按实际 context/slot 分页、free VRAM first | #9156/#8326/#9037；保留相同 KV 精度，按需增长与借还；256K 峰值及 OOM/fence，不能以牺牲长上下文能力换短测 |
| H10 | Draft footprint/overlay、MTP vs DFlash2 vs lookup、按需借用 | 比较每种 draft 占用和 accept/verify/CPU work；lookup 不完全替代 neural，关闭或卸载可能降低整体速度；真实 graph/workspace |
| H11 | Graph/scratch/workspace lifetime reuse、prefill chunk 自适应、CUDA stack cap | #9021/#9092、#4039/#4283；禁止在途复用，按阶段重用物理页；测 TTFT、decode、register/local memory、峰值，保持 default-off |
| H12 | Vision overlay、embedding/PLE/dense cold components placement、headless reserve | 根据执行路径移出非热数据；每 token 频繁访问的 head/dense/PLE 可能因 PCIe 或 CPU 反而更慢；测读字节与延迟 |
| H13 | CUDA VMM elastic cache 与 host mirror、统一 RAM/VRAM ledger | RAM64GB、locked/pinned/PLE/session、page cache 分开；避免双副本重复统计、不能把所有 RAM 当可用；transactional resize、graph ownership、失败回滚 |
| H14 | 并行队列/多会话的静态预留按实际占用缩减 | 单用户主场景释放未用 slot/KV/graph pool，保持服务扩展能力；明确不同 max slots 配置，不能将并发降级冒充无损性能提升 |

## 4. 不改模型也可能大幅提高“有效 GPU 执行率”

| ID | 方向 | 验证 |
|---|---|---|
| H15 | 全局 byte/cost-aware expert allocation | 在相同 VRAM 比较各层固定 quota 和全局可变容量，权重按 future hit、CPU critical-path saved/byte；hot/cold 预测用历史、不偷看未来 |
| H16 | 热专家 profile + workload phase / recency EMA | code/Agent/prose/prefill/decode 分布漂移；初始静态 profile→prefill route counts→online adaptation，anchor/cooldown 防 churn；离线 oracle 仅作差距 |
| H17 | Window-aware expert pin/admission / co-activation | 同窗路由合并、按 distinct experts/NT 而非 routed count，优先高成本 CPU job、跨窗口复用，不能调整 router 真正选择 |
| H18 | PCIe streamed non-resident GPU execution | 不永久占 cache：从 host pinned immutable expert 源 async H2D 到有限 staging slots→GPU kernel→释放；与 CPU miss 竞争；分开统计 GPU execution 与 resident hit |
| H19 | Dynamic lane selection by NT/quant/bytes/critical-path slack | 以预计 CPU queue finish vs H2D + GPU queue/kernel finish 比较，单次专家整块决策，支持 direct admission 不重复 H2D；基于实测持续带宽/时延，动态避免饿死 GPU |
| H20 | Expert lookahead、async copy、double/triple-buffer、cross-stream graph | 利用可预测 future route/next window（实际可用信息）、预取命中门槛和取消、fence、slot ownership；不得为预测更改路由；错误预取额外字节计入成本 |
| H21 | Host-mapped zero-copy vs staged DMA | 只在小/低复用权重、适合访存方式研究；GPU 多次零拷贝读取可能极慢，比较真实事务与延迟，不因无需分配就判快 |
| H22 | Grouped/sliced expert transfer、仅传本次需要的矩阵/片段 | 若 kernel 可流水 tile 或分段 staging，检查 GU/down 依赖、对齐、每次 DMA overhead；完整专家通常全权重需参与，不能凭空减少字节；CPU/GPU 分矩阵/分行只在通信/中间结果成本低于节省时研究 |
| H23 | Resident hot expert + transient GPU miss slot 协同 | 固定总显存，扫描 staging reserve 0/64/128/256/512MiB 或适配 blob 规格；cache 容量降低可能抵消 streaming，找联合最优；admission 预算与 streaming 预算分离 |
| H24 | CPU 作为剩余尾部专家 lane | 按 CPU critical path/NT 选择剩余工作，不能一律走 GPU；与 Ready DAG、affinity、AVX-VNNI 配合，避免 PCIe/GPU lane 饱和或串行同步 |

## 5. 有损独立队列：若用户愿意换质量才考虑

H25：只将部分专家在 GPU 中低精度重编码（如原格式→更低 bit），保留原始 host copy；会随 placement 产生不同数学结果，不能称原 UD-Q4_K_XL 无损。须检查专家/层敏感性、混合量化、路由不变、logits/KL/工具/代码/长上下文、placement consistency。若 miss 时使用原权重、hit 时低精度，必须单独评估动态误差、spec accept 与 session restore。不能假定 GPU 压缩越低越好，也不能仅测 PPL。

H26：KV/HC/GDN/embedding/head/draft 等低精度；区分 storage precision 与 compute precision、不同 state/format；只在用户接受独立质量实验时实施，原始 XL 保留基线。KV 已用量化时也不一定可再降。

H27：router prior/dynamic TopK/tail skip 改变模型工作量，不是命中率优化；禁止通过改变专家选择/跳过专家提高统计指标；单独风险队列。

## 6. 实验矩阵与准入

P0：确认70%命中口径、当前模型、实际硬件、真 trace；分 decode/prefill、冷/暖、短/长 Agent、不同 context、draft；找 CPU/PCIe/GPU 暴露关键路径。P1：离线 cache curve 与 oracle、同容量 profile/placement、H05/H06/H09/H11 释放实际显存、H18/H19 动态 miss offload；以上各自 A/B。P2：容量×staging×policy×draft 联合优化，H20/H22 等复杂流水，优先证明实际成本。P3：H08 新压缩机制和 H25–H27 独立研究。预注册 correctness、质量、TTFT、decode/p95、能耗、RAM/VRAM/PCIe、context/stability 门禁。固定原始模型/seed/输出 token 数，避免短答、重复或提前 EOS 虚高 tok/s。保持同 placement 的 kernel parity；placement 变化另测浮点误差与长期质量。长上下文/多会话/restore 必测，不盲目用短 context 最大 cache 当生产配置。未经授权不下载/修改生产/执行资源密集测试。

定量示例仅说明方法：若实际专家 blob 平均1.8MiB（假设值），节省512MiB最多约284个等大槽，未扣元数据/padding/临时区；真实用每层 blob 和 VMM commit 计算。若持续实测 H2D 为20GB/s，1.8MB blob 的纯传输下限约90µs，另加 launch/queue/sync/GPU compute；不能与 CPU job 直接用理论带宽比较。任何节省量、命中率目标和 tok/s 都需实际测量。

交付：expert_route_trace schema、cache_curve.csv、cache_policy_replay.csv、memory_ledger.csv、miss_lane_cost.csv、timeline/critical_path.md、联合 A/B matrix、质量/风险/回滚报告。原始结果/命令固定 SHA，来源关联统一目录，不重复计数。
