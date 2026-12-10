# Strata Qwen4 GGUF 优化研究

本仓库用于承接 Gyro-M Looped 生产优化及历史实验，面向 Unsloth Qwen4-35B-A3B UD-Q4_K_XL 的独立优化研究。当前为规划阶段，尚未导入推理源码或执行目标模型测试。

## 入口

- [Issue #1：Codex 全量优化审计与测试任务](https://github.com/qwer12345qwer12345/strata-qwen4/issues/1)
- [优化候选清单（CPU、GPU、调度、缓存及架构）](docs/optimization/OPTIMIZATION_INVENTORY.md)
- [历史 PR、失败实验与来源索引](docs/optimization/SOURCE_INDEX.md)
- [实施顺序、性能模型与验收方案](docs/optimization/VALIDATION_ROADMAP.md)

- [Gyro 非 PR 直接提交与历史 patch stack](docs/optimization/GYRO_DIRECT_COMMITS.md)
- [Basalt、Speedy、NInfer 全链路优化候选](docs/optimization/CROSS_ENGINE_INVENTORY.md)

## 目标

- Unsloth UD-Q4_K_XL GGUF，实际模型 revision 与 tensor 类型须核实；不能等同 Q4_K_M。
- Strata 原生 GGUF 引擎，候选 geometry q4_lite；非 .strata 专用引擎。
- 计划硬件：RTX 3080 12GB SM86、Core Ultra 7 270K Plus、64GB RAM、Linux headless，实机核验。
- 单用户、Agent/代码生成、256K 长上下文为主；512K/1M 仅评估。
- 无 draft、Qwen4 MTP、Qwen4 DFlash2 公平比较；优先无损，近似优化单独隔离。

## 原则

所有文档是截至本次讨论的技术候选及审计入口，不是完整源码审计或目标机实测结果。旧模型收益不可直接外推。先确认实际模型张量和调用路径，建立可重复基线，再逐项验证、组合和回归。原 Strata 仓库及生产配置不在本任务修改范围内。

Codex 审计结果写入 docs/optimization-audit/qwen4-35b-a3b-ud-q4-k-xl/，保留本目录的原始候选和来源记录。