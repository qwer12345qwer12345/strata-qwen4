# 历史优化来源与证据索引

这是先前讨论所得的来源导航，并非对旧仓库最新状态的再次拉取。PR 号均指旧仓库而非本仓库。实际标题、head/base SHA、合并状态、diff、Review 和测试日志由 Codex 重新核对；历史未验证项不得提升证据等级。

## 固定参考点

- [旧 Strata 仓库](https://github.com/qwer12345qwer12345/Strata)
- [生产分支](https://github.com/qwer12345qwer12345/Strata/tree/prod/looped-gyro-m-opt)
- [生产源码参考 07382b23](https://github.com/qwer12345qwer12345/Strata/commit/07382b23468c5fe9aa2c899a63bce02ac9cde65c)（RAM-only session cache）
- [Looped 快照 eddd15d8](https://github.com/qwer12345qwer12345/Strata/commit/eddd15d8e924ede5d481a89e49e4123337b1aa3e)
- [上游 v0.2.29](https://github.com/Niko1221/Strata/releases/tag/v0.2.29)（曾讨论 Engine 0.1.77，当前版本需更新核验）
- [上游 Qwen4 GGUF 指南](https://github.com/Niko1221/Strata/blob/v0.2.29/docs/QWEN4_35B.md)
- [上游 Q4_K_M 参考测试](https://github.com/Niko1221/Strata/blob/v0.2.29/docs/bench-results/2026-12-04-community-rtx-2080-ti-qwen4-35b-a3b-q4km/README.md)（不同模型量化与硬件，不是目标 UD-Q4_K_XL 基线）
- [目标模型](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)，revision/UD-Q4_K_XL 真实 tensor metadata 待核实。

## 已讨论的 29 个 PR（不是独立优化数量）

| 旧 PR | 技术主题（讨论时） | 本仓库候选映射与条件 |
|---|---|---|
| [#1](https://github.com/qwer12345qwer12345/Strata/pull/1) | SM86 paired TQ GU；K8V4 split INT8 IMMA；TQK6/7 AVX-VNNI | U02 A01 C01；重写量化内核、独立 KV 正确性 |
| [#2](https://github.com/qwer12345qwer12345/Strata/pull/2) | Restart-persistent conversation spill | M03 M05；session namespace/恢复 |
| [#3](https://github.com/qwer12345qwer12345/Strata/pull/3) | Live memory / partial CUDA VMM commit | R10 R11；地址稳定及 OOM |
| [#4](https://github.com/qwer12345qwer12345/Strata/pull/4) | Transactional expert cache resize | R10 R11；事务回滚和 fence |
| [#5](https://github.com/qwer12345qwer12345/Strata/pull/5) | Shutdown persistent L2 cache | M03 M05；异常/正常恢复 |
| [#6](https://github.com/qwer12345qwer12345/Strata/pull/6) | K8V4 decode attention Tensor Core | A02；历史 parity 未通过，不默认开启 |
| [#7](https://github.com/qwer12345qwer12345/Strata/pull/7) | TQ F16 prefill | U06 D06；目标量化重写，旧收益不足 |
| [#8](https://github.com/qwer12345qwer12345/Strata/pull/8) | Adaptive fetch + resident RAM complement | R03 R04 R15；查独占/包含模式 |
| [#9](https://github.com/qwer12345qwer12345/Strata/pull/9) | Q8_0 HC persistent + QFUSE | A06 A07；上游去重 |
| [#10](https://github.com/qwer12345qwer12345/Strata/pull/10) | Dense sweep exact baseline、generic reduction、B6、IL、packed、INT8 TC | U07 U10；实际 shape |
| [#11](https://github.com/qwer12345qwer12345/Strata/pull/11) | LF patch hash / 可复现工程 | M09；保留来源和 hash |
| [#12](https://github.com/qwer12345qwer12345/Strata/pull/12) | Dense sweep 修复及实测证据 | U07；历史未形成可靠模型胜者 |
| [#13](https://github.com/qwer12345qwer12345/Strata/pull/13) | Tail skip / adaptive fetch 质量矩阵 | X04 R03；性能与质量分离 |
| [#14](https://github.com/qwer12345qwer12345/Strata/pull/14) | Tail skip 生产选择 0 | X04；历史重复输出风险 |
| [#15](https://github.com/qwer12345qwer12345/Strata/pull/15) | Inclusive host / adaptive dampener 早期版 | R04 R05；#22 后续替代候选 |
| [#16](https://github.com/qwer12345qwer12345/Strata/pull/16) | Ready DAG / cluster gate / affinity / RAM restore | S01 S03 M04；旧 base，与 #20 去重 |
| [#17](https://github.com/qwer12345qwer12345/Strata/pull/17) | Hadamard VNNI-IQ4_G128 CPU cache/M6（TQK6/7） | C01 C09；目标格式不匹配时不移植 |
| [#18](https://github.com/qwer12345qwer12345/Strata/pull/18) | PCIe adaptive spec + fuzzy verify 早期 | D02 X03；#19 后续版 |
| [#19](https://github.com/qwer12345qwer12345/Strata/pull/19) | Looped adaptive spec + STFUZ002 | D02 X03；严格 verify 与近似 guard 分开 |
| [#20](https://github.com/qwer12345qwer12345/Strata/pull/20) | Ready-only DAG + L2/PLE affinity | S01 S03 S05；生产代码有对应，核对 binary |
| [#21](https://github.com/qwer12345qwer12345/Strata/pull/21) | TQ2_T fixed NT 3/4/6 + paired rows | C03 C05；量化 block 重写 |
| [#22](https://github.com/qwer12345qwer12345/Strata/pull/22) | Looped inclusive host + tight dampener | R04 R05 R06；曾有生产源码，默认关闭/实际启用须核对 |
| [#23](https://github.com/qwer12345qwer12345/Strata/pull/23) | Physically bounded PCIe calibration、symmetric decay、fast/slow EMA、独立 refill budget | R07 R08 R09；实测 slack，非固定倍率 |
| [#24](https://github.com/qwer12345qwer12345/Strata/pull/24) | CPU TQ2_T Gate+Up cross-matrix VNNI | C03 C04；NT1/2/3/4/6，寄存器验证重做 |
| [#25](https://github.com/qwer12345qwer12345/Strata/pull/25) | CPU TQ2_T Down NB5 / multi-row / paired | C03 C05；旧 n640，目标 n512；部分 NT 旧有退化 |
| [#26](https://github.com/qwer12345qwer12345/Strata/pull/26) | Margin-gated prior / CPU-miss dynamic TopK | X01 X02；有损；旧 CUDA 实机证据不足 |
| [#27](https://github.com/qwer12345qwer12345/Strata/pull/27) | NT-aware cold placement / GPU lookahead / CPU idle prefetch | S06 R12 R13 R14；按实际 bytes、生命周期 |
| [#28](https://github.com/qwer12345qwer12345/Strata/pull/28) | Cooperative shared activation unpack、fused SwiGLU quant、guided slicing | C06 C07 S02；Q8_K block 不能照搬 Q8_0/1 |
| [#29](https://github.com/qwer12345qwer12345/Strata/pull/29) | SM86 TQ2_T paired GU、SwiGLU Q8_1、Down rows/subwarp | U02 U03 U04；目标重写，原 CUDA compile/register gate 未确认 |

## 生产资料与历史分支

旧分支中的重点资料：
- [gyro-m-64g-speed.md](https://github.com/qwer12345qwer12345/Strata/blob/prod/looped-gyro-m-opt/docs/gyro-m-64g-speed.md)：worker、affinity、cache、PCIe、spec 与生产调参。
- [LOOPED_ADAPTER.md](https://github.com/qwer12345qwer12345/Strata/blob/prod/looped-gyro-m-opt/docs/LOOPED_ADAPTER.md)：物理层/执行 visit、Loop 和模型特有布局。
- [looped-inclusive-dampener.md](https://github.com/qwer12345qwer12345/Strata/blob/prod/looped-gyro-m-opt/docs/looped-inclusive-dampener.md)：inclusive host、adaptive fetch、dampener。
- [l2-design.md](https://github.com/qwer12345qwer12345/Strata/blob/prod/looped-gyro-m-opt/docs/l2-design.md)、[l2-guide.md](https://github.com/qwer12345qwer12345/Strata/blob/prod/looped-gyro-m-opt/docs/l2-guide.md)：会话缓存、持久化、恢复。

已讨论分支线索（逐一验证存在性，不将分支名视为实际实现）：
prod/looped-gyro-m-opt；codex/looped-gyro-m-snapshot；codex/looped-adapt-spec-fuzzy；codex/looped-inclusive-dampener；codex/looped-ram-cache；codex/looped-ready-dag-affinity；codex/looped-tq2-vnni-opt；codex/pr2-ready-dag-cluster-draft；codex/pr3-cpu-vnni-iq4；codex/prod-0165-pr6-9；codex/lean-0165；codex/hc-persist-q8；codex/dense-layout-dispatch；codex/qwen4-ultra-headless-vram；feat/p2-cache-pcie-opt；feat/p2-cpu-down-pair；feat/p2-cpu-gu-fused；feat/p2-cpu-pool-opt；feat/p2-gated-prior-dynamic-topk；feat/p2-gpu-tq2-ampere；feat/p2-looped-global-elastic-cache；feat/p2-nt-asymmetric-lookahead；verify/p2-batch1；audit/decode-tc-attention；downstream/*；main；其他实际 refs。

注意：此前 global elastic cache 分支曾与生产 HEAD 相同，不能据名称认定有独立实现；verify/p2-batch1 集成不代表实机通过；lean-0165 可用于比较保留/删除的优化；历史 downstream 文档曾无法获取，需明确缺口；旧生产 binary 可能早于源码快照，务必核对 build provenance。

## 历史结果：保留失败，不照搬数值

以下是此前讨论中的历史参考，不是本仓库实测，须回溯原日志确认条件与数字。

| 实验 | 旧证据或现象 | 新模型复测原则 |
|---|---|---|
| 19/20/21/22 workers | 曾为约 72.1/73.8/74.6/73.7 tok/s；23 PAUSE 约52.5，UMWAIT约60.6 | 线程拓扑、FFN、量化、队列改变，重新搜索；p95 优先 |
| DFlash2 confidence | .6 相对 .8 在旧场景有收益 | 目标 drafter/接受率、NT、cache 联合调参 |
| Cache decay | 旧 .85 作为某次生产设置 | 不当通用最优；与 EMA、分布漂移一起测试 |
| Dense L2 prefetch | 2MiB vs 6MiB 工作集竞争，曾略慢 | 测 DRAM/L2/关键路径，不默认打开 |
| TQ vector gather / 展开权重 | 旧方案更慢/工作集变大 | K-quant 只借鉴原理，避免 LUT 扩张 |
| PCIe Balance | CPU 计算变快但 PCIe/host wait 上升 | 端到端关键路径，按实际 overlap |
| F16 prefill tile | 旧实验无明确收益 | 目标 quant 和 shape 分开测试 |
| Down 多行 kernel | 某些 NT 退化 | 按 NT 分布选择 dispatch，不单一平均 |
| K8V4 TC attention | parity 存在显著 divergence | 修复前不得启用；长上下文检索和 logits 验证 |
| Dense sweep #10/#12 | 历史 180 A/B 中仅 2 通过门槛、178 未通过；566 kernel 记录 relative RMS 最大约1.97e-7（待原日志核对） | 区分数值 parity 与端到端收益，不能宣称已有胜者 |
| Tail skip #13/#14 | tail7 重复覆盖曾为46.81%，关闭约5.90%；选择关闭 | 不按虚高 tok/s 判定通过，独立质量实验 |
| QSA history probe | 记录重复使用候选，不是已测加速 | 先核实目标 attention 是否适用 |
| 长会话 RAM pressure | 旧192–213K 附近出现 order-0 allocation failure；旧 parked limit 8GiB | 真实 pinned/RSS/reclaim 及会话峰值重新建模 |
| SM86 #29 | 旧 CUDA 编译/寄存器门禁证据不足 | 真机 compile/ptxas/sanitizer/parity 再 E2E |

## 上游去重及目标差异

- 旧 Gyro-M 参考 geometry：hidden2560、FFN640、48 physical 层，实际 pruned 384 experts（编译默认可能512）、top10、Loop T2 64 visits。新目标参考为 hidden2048、FFN512、40 层、256 experts、top8；必须以真实版本和 metadata 核对。
- 旧 TQ2_T 专家约 1,305,600 bytes；纯 Q4_K 理论示例约 1,769,472 bytes（仅按已讨论 shape 估算，非 XL 实测）。UD-Q4_K_XL 逐层混合类型和真实 blob 才决定 RAM/cache/PCIe。
- 上游 GGUF 参考转换 qwen4_split_gguf.py、iq_pack.py、mtp_qwen4_rt.py、make_profile.py；验证 byte-exact split、dense trunk、PLE 及 MTP。
- 上游候选路径：q4_lite.hpp、native_expert.cpp、expert_source.cpp、verify.cpp、prefill.cpp、pool.cpp、native_mmvq.cu、verify_kernels.cu、kq_avx2.cpp、kq_avx512.cpp、kq_dots_avx2.cpp；具体路径和行号由 Codex 固定 SHA 验证。
- STRATA_Q4_OPT、STRATA_QFUSE、STRATA_KQ256、STRATA_KQ512_MIN、STRATA_POOL_DEP：确认实际支持、默认值、dispatch；旧 KQ256 证据未显示明确 E2E 增益，不能视为已胜出。
- Qwen4 专属 MTP、DFlash2 和 Loop adapter；不能直接使用 Gyro/Flash-Next drafter 或 adapter 权重。
- 上游 Q4_K_M 2080Ti/WSL2 示例曾讨论 18.16GiB expert arena、13.1GiB pinned PLE、4.08GiB/2299 resident experts、1.99GiB MTP；短 spec2 约90.4、agent 98.8 tok/s，spec4 约77，16K prefill 约1739。仅作为方法参考，须核验 benchmark 原文，不能移植数值到 RTX3080/XL。

## 完整性要求

每项来源记录固定 SHA、文件、函数、行号、PR diff 与 test artifact；通过 [Issue #1](https://github.com/qwer12345qwer12345/strata-qwen4/issues/1) 挖掘全部未列 PR/refs/删除代码。所有历史证据与当前目标证据独立维护，不能凭本文将任何候选标记为目标实测成功。
