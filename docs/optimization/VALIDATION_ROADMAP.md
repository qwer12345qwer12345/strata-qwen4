# 实施路线、性能建模与验证门禁

入口：[Codex 任务 Issue #1](https://github.com/qwer12345qwer12345/strata-qwen4/issues/1) · [候选清单](OPTIMIZATION_INVENTORY.md) · [来源索引](SOURCE_INDEX.md)。当前仅规划，不表示已导入源码、已测目标模型或已决定最优参数。

## P0：可复现基线（先完成，不先迁移代码）

1. 通过 Git refs/PR/diff/revert/环境变量/编译宏/dispatch 自动枚举全部优化资产，逐项读 patch 和调用链；生产 binary provenance 与源码分开。
2. 核对最新可用上游 GGUF Qwen4，固定 SHA；选择性迁移作为候选方案，比较旧生产基线引入新模型及通用模块抽象的成本，不直接 cherry-pick 全套 Gyro-M。普通与 Loop 分开。
3. 锁定实际 Unsloth UD-Q4_K_XL revision；读取每个 GGUF shard 的 tensor metadata，验证 geometry、量化、字节、stride、alignment、native split/pack；生成 tensor → CPU/CUDA → prefill/decode → fallback 映射。不能假设所有 expert 为 Q4_K。
4. 实机核对 SM86、CPU ISA、P/E/L2、RAM/PCIe、Linux/CUDA/driver；记录二进制 hash、完整 env 与运行配置。未经明确许可不下载模型或占用生产设备。
5. 建立无 draft、MTP、DFlash2、各 KV format、不同 context 和 cache 容量的基线矩阵。先确认真实运行，再测正确性、内存预算和性能。扩展上下文不应以 OOM 或不安全 RAM pressure 为代价。
6. 原始诊断先行：per-step、CPU/GPU wait、PCIe H2D/D2H、expert distinct/routed entries、NT 分布、kernel dispatch、GDN/HC、PLE、KV、session；profiling 开关对照。

退出门槛：可复现的模型/引擎/硬件标识，真实量化与 kernel 路径，固定 baseline，明确资源预算；如条件缺失则 blocked。

## P1：优先迁移/验证的十组候选（暂定，不是实测排序）

| 顺序 | 技术组 | 候选 ID | 首要验证 |
|---|---|---|---|
| 1 | 实际执行路径诊断、工程可复现 | M08 M09 C01 U01 G02 | 不改变模型的 baseline trace |
| 2 | Ready-only DAG / Guided slicing | S01 S02 | 与上游 pool 比较，epoch/依赖/p95 |
| 3 | P/E worker、affinity、辅助线程 | S03 S04 S05 | 各核吞吐与尾延迟、功耗 |
| 4 | Layer-aware blob / CPU-cost profile | G03 R02 | 字节预算、量化差异、cache hits |
| 5 | Adaptive fetch / Inclusive Host | R03 R04 R05 R06 | H2D/D2H、内存、slot correctness |
| 6 | PCIe calibration / EMA / refill budget | R07 R08 R09 R15 | lane overlap、分布漂移、churn |
| 7 | NT-aware placement | R12 | per-NT CPU/PCIe/GPU cost 与等待 |
| 8 | MTP/DFlash2 与 adaptive speculation | D01 D02 D03 D05 | accepted tokens、expert cache、质量 |
| 9 | PLE / prefill / RAM / VRAM 预算 | P01 D06 M01 M02 M06 | TTFT、长 context 峰值、headroom |
| 10 | 会话缓存与恢复 | M03 M04 M05 | 256K restore parity、RAM/SSD、重启 |

注意：组合中的每一机制须单变量验证；P1 不是直接部署许可。P0 的正确性缺陷优先于任何吞吐收益。

## P2：针对实际格式重新研发

- CPU：C02–C08、C10。先确认上游 KQ256 和实际 down 格式缺口；对 NT 真实分布进行 K-quant GU fusion、down multi-row、shared unpack、SwiGLU→Q8_K（若实际需要）及 scale/min 复用。不能直接搬 TQ2_T LUT、32元素 activation block、寄存器预算。
- SM86：U02–U05、U07、U09–U10。按真实量化/shape 做 paired GU、subwarp down、GPU activation reuse、fused quantization、dense layout；ptxas/occupancy/DRAM/correctness 先行。
- cache/PCIe：R10–R14、R16、S06。byte-aware global elastic cache、VMM、lookahead、staging、bounded prefetch，和 P1 的 admission 去重；先证明 lifetime 与 OOM rollback。
- 非专家串行：A01、A03–A08、P02。根据 trace 选择 attention/KV/GDN/HC/PLE，融合 launch、重复转换、selected history；确认模型是否实际支持相应结构。
- prefill、并发和 I/O：D04 D06 D07、M05–M07。长 prompt、decode interference、session 及长时间运行。
- P3/Deferred：历史失败的 A02 U06 U08 C09 等条件复测；X01–X05 单独近似/质量队列，默认关闭。多 GPU M10 不干扰单卡目标。

## 依赖及冲突

```mermaid
graph TD
  B[固定模型与基线] --> T[真实 tensor 与 dispatch]
  T --> K[CPU/CUDA kernel coverage]
  T --> M[RAM VRAM PCIe 预算]
  K --> C[CPU GU down quant fusion]
  K --> G[SM86 GU down fusion]
  C --> S[Ready DAG 与 guided slicing]
  M --> H[Inclusive Host 与 cache profile]
  H --> P[Adaptive fetch dampener EMA]
  M --> Q[PCIe calibration 与 NT placement]
  P --> Q
  Q --> L[Lookahead 与 prefetch]
  M --> D[目标 MTP DFlash2]
  Q --> W[Adaptive spec width]
  D --> W
  M --> V[KV PLE session budget]
  G --> F[组合正确性与 A/B]
  S --> F
  L --> F
  W --> F
  V --> F
  F --> R[长期稳定与生产准入]
```

重点冲突：
- Inclusive Host × PLE × pinned RAM × session restore：必须共享真实物理 RAM 预算，避免不可回收内存与 order-0 压力。
- Global elastic cache × KV × draft × scratch/vision：共享 VRAM 预算，VMM 映射与 graph 地址稳定性。
- Adaptive fetch × lookahead × admission：禁止同一 expert 重复 H2D，distinct/routed/byte 指标分开；in-flight owner + final visit + graph fence。
- Ready DAG × fused quant × guided slicing：GU→quant→down publish/epoch 依赖，不能越过 barrier 或读取未完成 buffer。
- P/E affinity × idle prefetch × PLE/L2 writer：共享 cache/core/DRAM，关注尾部延迟。
- QFUSE × paired GU × fused GPU quant：dispatch 互斥和上游去重。
- Draft width × cold experts × NT placement：acceptance 高不等于吞吐高。
- KV format × attention kernel × session format：namespace/数值/恢复兼容性。
- GDN/HC fusion × CUDA Graph × Loop state：commit、rollback、per-pass state。
- Prefill CPU share × decode pool：隔离测试，不能用 aggregate 掩盖单用户退化。
- Fuzzy verify × route prior × dynamic TopK × tail skip：独立有损测试，不混入默认无损组合。

## 性能与资源模型

固定每层、每种格式的 expert blob bytes（gate+up+down 实际 GGUF/native layout，计入真实 padding）。不能用文件总大小除专家数量代替。对于 mixed quant，使用逐层或 size class。

- RAM = host expert resident bytes + PLE + dense host + KV offload + session + staging/scratch + 系统 headroom + 其他真实常驻（去除 mmap/page cache 重复统计）。分别报告 RSS、locked、page cache、可回收和峰值；inclusive mirror 的额外开销按独占基线实际驻留计算。
- VRAM 可用于专家 = 总量 - dense - KV/GDN - drafter - graph - staging - prefill/decode scratch - context/driver/vision/reserve。按模型支持的 32K、128K、256K、512K、1M × 无 draft/MTP/DFlash2 × KV format 生成矩阵。只对真实可行组合给容量。
- PCIe H2D/D2H 用实际传输统计：direct admission 已发生流量与额外 refill 分开；独占 demotion D2H 与 inclusive mirror 分开。每窗统计 routed entries、distinct cold experts、bytes、hit、CPU jobs、GPU resident jobs、NT；测持续/热带宽，而不是理论峰值。
- 单 verify window latency 由真实 dependency DAG 的最长路径确定。理想并行 lane 可近似 max(CPU lane, GPU/PCIe lane)，串行 router/host/attention/GDN/HC 等及无法隐藏传输另计；具体重叠需 trace。吞吐 = 总 committed tokens / 总 wall-clock 时间（非各窗口 tok/s 算术平均）。
- Amdahl：若某段占总延迟 f、加速 s，其理想整体加速 1/[(1-f)+f/s]；存在交叉 lane、带宽与资源竞争时按新的关键路径计算。禁止相加各优化百分比。
- CPU payload-equivalent compute rate 不是内存物理带宽；明确计算/传输/等待。GPU 观察 DRAM、occupancy、launch、register spill。所有数值标 measured / calculated / assumed / unknown。

## 逐项测试模板（可复制进后续 Issue）

- 优化 ID / 来源 SHA+PR+path+symbol / 实际 dispatch / 分类 / 风险。
- 固定 baseline model revision、engine SHA/binary hash、drafter/tokenizer、env、build、CPU affinity、频率温度、RAM/VRAM、KV、cache seed、prompt/seed/输出长度；只改变该优化。
- 编译 gate：CPU 实际反汇编/ISA/register spill/stack traffic；CUDA ptxas register/spill/local/shared/occupancy、真机 launch、实际 fallback。
- kernel parity：真实量化、NT=1–8及受支持宽度、tail/stride/offset、极值、零输入、重复与线程切片；标明 bitwise 或数值容差，先注册阈值。
- engine parity：logits、topK、greedy/fixed seed、GDN/KV/Loop state、draft accept/reject、session restore、跨 cache hit/miss、CPU/GPU 路径。
- 系统正确性：ASan/UBSan/TSan（适用时）、CUDA memcheck/racecheck/synccheck、slot ownership、epoch、graph fence、异常恢复/OOM/resize rollback。
- 性能：短对话、代码、JSON、tool call、长输出/Agent；1/4/8/16/32/64/128/256K prefill；冷暖 prefix/cache、分布漂移、restart restore；并发 1/2/4/8、长 prefill + decode 独立。
- 指标：TTFT、prefill/decode/aggregate tok/s、P50/P90/P95/P99、streaming gap、accepted/committed token、draft/verify latency、CPU/GPU wait/time/DRAM/util、PCIe bytes、cache hit/evict/refill、RAM/locked/swap/VRAM、PLE/KV/restore、功耗、dispatch。
- A/B/B/A 或随机交错多次，固定背景负载、温度/时钟、cache 状态；报告中位数、区间、尾延迟，完整保存原始日志与命令。
- 质量：长输出重复率/EOS、JSON/tool call 合法率、代码/Agent 成功率、长上下文 needle、长推理、多轮一致性。不能将提前 EOS/重复输出导致的高 tok/s 当成功。
- 结果：pass / fail / inconclusive / blocked；收益与证据条件；回滚；下一步。未经授权只制定计划，不执行生产压力测试。

## 验收、回滚和交付

先 correctness → quality → resource/stability → performance，最后组合/消融。无损、近似和有损分别统计。旧模型测试不能赋予新目标实测等级。每个优化默认可独立关停；失败保留日志与根因。不预设速度提升数字，阈值根据基线噪声和目标质量预注册。生产准入需用户授权及长期回归，通过前不修改生产配置或自动合并。

审计交付路径 docs/optimization-audit/qwen4-35b-a3b-ud-q4-k-xl/：
README.md、INVENTORY.md、INVENTORY.csv、MIGRATION_MATRIX.md、TENSOR_INVENTORY.csv、KERNEL_COVERAGE.md、MEMORY_BUDGET.md、UPSTREAM_DEDUP.md、HISTORICAL_EXPERIMENTS.md、DEPENDENCY_GRAPH.md、EXPERIMENT_PLAN.md、IMPLEMENTATION_ROADMAP.md、COVERAGE.md、AUDIT_STATE.md。所有计数从唯一 ID CSV 生成，记录原候选 ID 映射及重复来源。没有实际模型或硬件资料时明确 blocked，而非猜测。

## 状态记录（2026-12-10）

本路线图仍是优化候选与验证方法文档。仓库现另行保存 Strata `v0.2.29` 上游源码快照和一轮 Qwen4 本机微基准/计时探针结果；这不代表候选优化已经迁移到推理算法，也不代表本轮 synthetic kernel probe 已完成端到端质量或性能验收。详见根目录 README 的“源码快照与本机测试”。
