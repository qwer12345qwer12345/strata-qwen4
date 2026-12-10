# Gyro 原仓库非 PR 优化、直接提交与历史资产补充审计

2026-12-10：通过 GitHub API 实际重新枚举原仓库 refs、生产直接提交及 downstream 功能包。本文是已有 [80项候选](OPTIMIZATION_INVENTORY.md) 的来源扩充，不能简单相加为独立优化总数。原仓库只读。需 Codex 在本地进行逐 diff/逐调用链覆盖检查。

## 直接提交，不以 PR 为边界

| 固定来源 | 已核对文件/机制 | 迁移审计要求 |
|---|---|---|
| [eddd15d8](https://github.com/qwer12345qwer12345/Strata/commit/eddd15d8e924ede5d481a89e49e4123337b1aa3e) | 大型本地源码快照，包含 app、engine、terminal 等多模块；GitHub commit 文件列表可能截断 | 必须本地 git diff --name-status 与逐模块 diff，不能把所有变化归于 PR 或本地原创；与快照相近上游逐文件核对，找出真正本地差异 |
| [e09564cb](https://github.com/qwer12345qwer12345/Strata/commit/e09564cb50353719464e42899c69b4b0490a189b) | 生产优化直接提交：expert_source、fetch_dampener、fetch_window_diag、inclusive_host、loop_slot_lifecycle、pool、ready_expert_dag、explicit_thread_affinity、tq_avx2/tq_avx2_pair、ple_reader、verify、generate、conversation_file/l2、CMake 与相关测试 | R03–R09、S01–S05、C01–C05、M03–M05/M08/M09；逐 hunks 拆分，追踪实际 dispatch、默认值及运行状态 |
| [07382b23](https://github.com/qwer12345qwer12345/Strata/commit/07382b23468c5fe9aa2c899a63bce02ac9cde65c) | terminal/l2/managed_server.py、reference_controller.py、test_ram_only.py：RAM-only session | M04；测试 RAM 压力、park/restore、退出和缓存命名空间 |
| [452ec6cb](https://github.com/qwer12345qwer12345/Strata/commit/452ec6cb9fe020b2c8dfd5912d14c1edd813608d) | bench/ampere：chat_latency.py、kernel_latency.py、profile、desktop/headless/drafter/long-output results、tq_pascal_bench.cpp | 独立 microbench 与端到端方法复用，原性能不外推 |
| [deb38a8f](https://github.com/qwer12345qwer12345/Strata/commit/deb38a8f859009f411dc4f74318fdafe6c80b045) | downstream/main 中 feature packages、设计、overlay tests、验证、workflow | 按 feature.json 固定 base/patch SHA、独立 apply/test；查较早已删除分支和功能包 |

生产 HEAD 07382b23，main c2347740。三笔生产提交相对 main；其中快照大且来源混合。不能只看 commit title 或 PR。已知生产二进制早于源码快照的可能性仍需查实际机器 build hash、启动 env 和日志。

## downstream 独立功能包（本轮已实际读到索引）

准确路径是 **downstream/downstream/**（不是先前推测的 downstream/）。来源：[feature packages](https://github.com/qwer12345qwer12345/Strata/blob/downstream/main/downstream/downstream/features/README.md)、[branch audit](https://github.com/qwer12345qwer12345/Strata/blob/downstream/main/downstream/downstream/BRANCH_AUDIT.md)、[Ampere Gyro reimplementation](https://github.com/qwer12345qwer12345/Strata/blob/downstream/main/downstream/downstream/design/AMPERE_GYRO_REIMPLEMENTATION.md)。

| ID | 具体技术 | 条件/状态 |
|---|---|---|
| J01 | TQ paired gate/up、STRATA_TQ_AMPERE_ROWS=2、保持每 row reduction 顺序 | 仅适用 trellis、SM86；K-quant 重写，U02 |
| J02 | K8V4 Q*K three-part INT8/IMMA；V gather 仍走 q4_0 | Qwen4 attention 类型核实；区分 prompt parity 与失败 decode 实验，A01/A02 |
| J03 | VEX vpdpwssd AVX-VNNI TQK6/7 row pair | CPU ISA gate 和非 GNU/Clang fallback；新格式重写，C01 |
| J04 | 初始 ExpertCache VMM partial commit | R10/R11；地址稳定、物理 commit、分段槽 |
| J05 | Transactional resize / live slot guards | shrink/grow、in-flight fence、失败回滚；R11 |
| J06 | Host RAM block management | RAM resident blocks 与 pinned cap、分段归还、碎片与 reclaim；单独审计 |
| J07 | MEMORY/ACK/CAPACITY engine-server protocol | 运行时容量变化需事务确认，服务端同步预算/准入；不是单纯 kernel |
| J08 | Server live memory policy / vision reserve 协调 | 统一 expert/KV/vision/context 的实时资源账本，检查异常与版本兼容 |
| J09 | Session Delta Core / runtime KV snapshot provenance | checkpoint 增量保存、base identity/CRC、offset/ranges、减少全量 KV 重写；官方 spill 集成仍待查 |
| J10 | 正常 shutdown RAM session flush / sidecar index / matched restore | host test 曾通过，serve validation 待完成；崩溃一致性、索引校验、匹配拒绝 |
| J11 | L2 V2/V3：SAVEINC、RESTOREP、RESTOREPP、PROBE、PARKED control plane | 旧 archive 与当前 runtime spill 分开；前缀恢复与 full restore、async writer、namespace、异常退出；原单 slot 限制需查 |
| J12 | Feature package contract：独立 selectable patches、base SHA、patch SHA256、test overlays | 移植过程工程治理；测试在 disposable worktree；保留 default-off 与 provenance |

上列历史 feature 包 “active” 表示在 patch stack 登记，不等于生产启用或目标验证。runtime-kv-storage 的 delta core 已有但 runtime spill integration 尚待，shutdown cache host 验证不等于服务端验收。早期 BRANCH_AUDIT 与后续 feature index 状态可能不同，按 commit 时间核对。已删除的 feature/live-memory-cuda、feature/ampere-gyro-reimplementation、feature/live-memory-reimplementation、backup/pre-upstream-sync-main 需查 git 对象/PR refs/本地 reflog；无法恢复明确 blocked。

## 生产文档中不是 PR 标题的细粒度线索

来源：[Gyro 64G speed](https://github.com/qwer12345qwer12345/Strata/blob/prod/looped-gyro-m-opt/docs/gyro-m-64g-speed.md)、[Looped adapter](https://github.com/qwer12345qwer12345/Strata/blob/prod/looped-gyro-m-opt/docs/LOOPED_ADAPTER.md)、[L2 design](https://github.com/qwer12345qwer12345/Strata/blob/prod/looped-gyro-m-opt/docs/l2-design.md)。

- J13：Loop output projection layout on Ampere；检查转置/pack、HC/LoRA/mixer 与 Qwen4 真实 shape，不能照搬旧 adapter。
- J14：cyclic split across recurrent core、per-pass isolated GDN/QSA、m_prev pinned host transfer、auto layer cost 按 T 加权、短显存优先容量；单卡当前不优先但保留未来。原 Loop 禁用 batch/pipeline-windows 等约束需验证。
- J15：热 PCIe probe（STRATA_PCIE_HOT_PROBE），startup/hot readings、explicit pcie-frac 优先，测误差与稳定性。
- J16：CPU cost profile 保存/加载、expert cache replay、decay、pin-by-need，按实际 bytes 和 NT 而非旧参数。
- J17：STRATA_LOOP_STEP_TIMING、STRATA_LOOP_KV_TIMING、STRATA_DECODE_TIMING、STRATA_VERIFY_PROFILE、fetch_window_diag；GPU stamps 可能禁用 fused/overlap，不能把重度 profile 当正常性能。
- J18：dense next-step L2 prefetch（STRATA_L2_PF、L2_PF_MIB），按 execution visit，历史竞争负收益保留。
- J19：STRATA_TQ_AVXVNNI_NARROW fixed NT1/2、TQ2_T wide/paired、build dispatch 与 AVX-VNNI CPU parity；目标 K block 新实现。
- J20：dependency pool 与两阶段 fallback、mode10 ready DAG、worker wait PAUSE/UMWAIT、host P-core、明确 PLE/L2 writer affinity；各核分配/线程能耗/尾延迟独立调参。
- J21：桌面 vs headless VRAM、reserve、专家缓存容量、DFlash2 confidence/cold vs reused 29K/长输出；显存差与 acceptance 同时记录。
- J22：STRATA_NO_LARGEPAGES、mmap-experts/resident-experts、PLE ram/direct、static profile、RAM guard、pinned/locked pressure；重新测目标 64GB，不能套旧 8GiB/256K 参数。
- J23：session checkpoint prefix、异步 writer/增量归档、restore admission 与 reference controller；不得把只恢复 token 视为完整 GDN/KV 状态恢复。
- J24：应用/服务层的 prefix reuse、agent context budget/optimizer、tool/vision guard、request scheduling、tokenizer/template、日志/观测、冷启动和失败恢复；源码快照路径有这些模块，是否属于优化或原样上游代码待逐 diff 核实。
- J25：原 ampere bench 单 kernel/聊天 latency、headless draft/长输出 profile、桌面记录；保留失败、测试噪声和控制变量，比较 raw vs reported throughput。

## 本轮实际枚举的 36 个 refs

```
ampere-gyro-latency 452ec6cb
audit/adapt-fetch-resident eac1392f
audit/decode-tc-attention 17c4d042
audit/tq-f16-prefill cdc24503
audit/0219-patch-validation c23c59f2
codex/adapt-spec-and-fuzzy-verify f2a0f8f7
codex/dense-layout-dispatch 4e74d5e0
codex/hc-persist-q8 2ae4d6c2
codex/lean-0165 c7fa09cf
codex/looped-adapt-spec-fuzzy 2e9079fb
codex/looped-gyro-m-snapshot eddd15d8
codex/looped-inclusive-dampener 4c6c3cf1
codex/looped-ram-cache 8a414b66
codex/looped-ready-dag-affinity 902c1ebf
codex/looped-tq2-vnni-opt bafa505d
codex/patch-hash-lf 2f5a93d6
codex/pr1-fetch-window-diag 6f08ca49
codex/pr2-ready-dag-cluster-draft aba95ff8
codex/pr3-cpu-vnni-iq4 285a24fc
codex/prod-0165-pr6-9 313f14b7
codex/qwen4-ultra-headless-vram 8e82e982
codex/rtx3080-headless-dense-fix-20261124 45fb3cb7
codex/tail-fetch-quality-diagnostic-20261124 5b28d748
codex/tail-skip-zero-fetch2-20261124 ebe341c2
downstream/main deb38a8f
feat/p2-cache-pcie-opt 92f63a54
feat/p2-cpu-down-pair 56d04a6b
feat/p2-cpu-gu-fused d7cc16c1
feat/p2-cpu-pool-opt 75aa730c
feat/p2-gated-prior-dynamic-topk baef40be
feat/p2-gpu-tq2-ampere 1e7c439d
feat/p2-looped-global-elastic-cache 07382b23
feat/p2-nt-asymmetric-lookahead 4676298d
main c2347740
prod/looped-gyro-m-opt 07382b23
verify/p2-batch1 0e67c4d7
```

## 必须执行的无遗漏机制

在本地 checkout 独立 audit worktree，获取全部公开/授权 refs、PR heads、tags，列出 git rev-list --all、git log --all --full-history、git diff --name-status、git range-diff、git patch-id --stable；以各分支真实 upstream merge-base 为基准。不允许只按 commit author 或 PR title 筛选。快照 diff 按目录分页、全部文件对账，扫描 --diff-filter=D/R、git log -S/-G、CMake、STRATA_*、CLI/config、bench、scripts、patch stack、ignored/local production config（仅用户授权范围）。每个 hunk 标识 unrelated/upstream/optimization/bugfix/test/unknown，优化与性能相关正确性修复均入库，重复源保留映射。GitHub API 只读扫描不是全量本地 diff；未覆盖文件/历史对象/生产本机必须单列，禁止声称毫无遗漏。
