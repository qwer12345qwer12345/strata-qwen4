# Strata Qwen4 GGUF 优化研究

**[Agentic387 · SM86 长窗解码](benchmarks/v011/README.md)** 汇总 v011 Batch 1 与后续 HC、MTP 发布验证。参见[算法与消融](benchmarks/v011/algorithms/README.md)和[逐轮回放](benchmarks/v011/replay/README.md)。

**[v009 · SM86 生产引擎](benchmarks/v009/README.md)** 已整合 v002 和 v007 两条源码线。入口包含固定构建命令、分组调度、实机结果与验证范围。参见[从预填、逐层计算到前缀提交的算法文档](benchmarks/v009/algorithms/README.md)。下文保留初始研究目标。

目标：Unsloth Qwen4-35B-A3B UD-Q4_K_XL，Strata 原生 GGUF（候选 geometry q4_lite），RTX 3080 12GB SM86、Core Ultra 7 270K Plus、64GB RAM、Linux headless。实机与模型 revision/quant metadata 待核实。优先单用户、Agent/代码、256K context，MTP/DFlash2/无 draft 公平比较。

## 唯一技术目录（按优化机制，不按来源）

- [统一优化技术总目录](docs/optimization/UNIFIED_OPTIMIZATION_CATALOG.md)：21 个技术类别、99 个初步技术族，原238条记录、20条上游 PR 线索及27条专家驻留/显存/PCIe 专题线索全部归属；后续以 canonical ID 去重与拆分，不将记录数当成独立优化数量。
- [技术—来源映射 CSV](docs/optimization/TECHNOLOGY_SOURCE_MAP.csv)：285条来源记录可排序、筛选、对账，保留原始候选编号。
- [上游全历史 PR / 直接提交审计规范](docs/optimization/UPSTREAM_PR_AUDIT.md)：2026-12-10 查询4,425个实际 PR（最高编号9165），全部纳入范围；当前只做部分检索与重点 PR 详情核对，未完成全量 diff 审计。
- [Issue #1：Codex 全量优化审计与测试](https://github.com/qwer12345qwer12345/strata-qwen4/issues/1)
- [实施顺序、性能模型与验收方案](docs/optimization/VALIDATION_ROADMAP.md)

## 专题来源档案（已整合至统一技术总目录）

- [专家有效命中率、显存极限节省与 PCIe Miss Offload](docs/optimization/EXPERT_RESIDENCY_AND_VRAM_RESEARCH.md)：H01–H27，优先分析70%命中率与低PCIe利用率的实际关键路径；全部归入统一目录现有及新增技术族；按来源记录计数，不重复计为独立优化。

## 来源档案（仅用于追溯，不是分类入口）

- [早期80项候选](docs/optimization/OPTIMIZATION_INVENTORY.md)
- [历史 PR 与失败证据](docs/optimization/SOURCE_INDEX.md)
- [Gyro 直接提交及历史 patch stack](docs/optimization/GYRO_DIRECT_COMMITS.md)
- [Basalt、Speedy、NInfer 原始来源记录](docs/optimization/CROSS_ENGINE_INVENTORY.md)

## 原则

先收齐技术可能性，再逐源码、PR、直接提交、实际 dispatch 及真实量化验证。按机制建立 canonical ID，来源多对多映射。历史负面结果、近似计算、不同 GPU/引擎的研究方向保留；原生硬件指令不兼容、质量风险、许可证与证据缺失单列。未经授权不得修改生产代码、运行配置、合并或启动生产测试。

正式审计产物写入 docs/optimization-audit/qwen4-35b-a3b-ud-q4-k-xl/。候选引擎的验证范围以各版本实测记录为准。

### 数值正确性与性能：不追求逐字节一致

**本项目不追求与 Strata 上游或任何其他第三方推理引擎逐字节（byte-exact / bit-exact）一致，也不将逐字节一致、logits 完全一致或生成 token 序列完全一致作为优化的强制验收条件。** Strata 是第三方推理实现，是本项目的技术起点和回归对照基线，而非 Qwen 官方数学定义或数值正确性的绝对标准。

- 以目标模型及实际量化格式的计算语义、真实推理质量和目标硬件上的端到端性能为验收依据；不为复刻上游的浮点舍入顺序而牺牲性能。
- 允许数学等价的 FMA、浮点运算重排、并行归约、算子融合等优化产生合理的数值差异。不得仅因与上游输出不逐字节一致而拒绝优化。逐字节一致仅是降低回归验证成本的可选手段，不是优化目标。
- 对数学等价优化，使用独立高精度参考及合理误差容限验证正确性；对混合精度、量化和算法近似等改变数值精度或计算语义的优化，评估 logits/KL 散度、PPL、实际任务质量及性能，按证据决定取舍。数值差异不等于质量下降，但也不意味着可以跳过正确性验证。
- 优先选择经过验证、质量达标且端到端性能更优的实现；不得为逐字节一致引入无实际价值的额外开销。单 token decode 与多 token verify 的内部数值兼容性、MTP/DFlash 接受率和稳定性应独立验证，不以复刻上游输出替代这些验证。

## 源码快照与本机测试

- Strata `v0.2.29` 源码快照（已应用本分支补丁序列）：[`upstream/strata-v0.2.29/`](upstream/strata-v0.2.29/)
- [补丁规范与固定上游](patches/README.md)
- [2026-12-09 微基准结果与原始输出](benchmarks/qwen4-v0.2.29/2026-12-09-microbench/README.md)
- [2026-12-09 推理计时探针](benchmarks/qwen4-v0.2.29/2026-12-09-inference-profile/README.md)

权重、tokenizer、drafter 文件及本机服务配置不纳入仓库。
