# Strata 上游全历史 PR 与直接提交审计规范

## 1. 范围与本次实际进度

2026-12-10 使用 GitHub API 查询 `repo:Niko1221/Strata is:pr`，返回 total_count=4425、incomplete_results=false；最新 PR #9165。Issue 与 PR 共用编号，最大编号不等于真实 PR 数。该统计为当时快照，执行时重新固定 cutoff UTC、实际 refs/HEAD、PR 数量与查询时间。审计必须覆盖 **全部实际 PR**（open / closed / merged / draft / superseded / rejected），不限于 engine 标签或性能标题；还要覆盖未经过 PR 的源码历史、版本 tags 和相关 Issue/评论。原仓库全部直接提交与 36 refs、Basalt、Speedy、NInfer 各分支照旧纳入。

本轮已读取最新 PR 列表、20 组关键词检索样本及 13 个重点 PR 的详情（#9141/#8860/#8948/#9160/#9156/#9153/#9143/#9164/#8782/#9090/#6338/#9040/#9142）。已将技术线索归入 [统一技术目录](UNIFIED_OPTIMIZATION_CATALOG.md) 的 UP01–UP20。**尚未逐个读取 4,425 个 PR 的完整 diff；不得把检索样本或 PR 描述等同于全部覆盖。** 执行工具对单次调用数量及返回内容大小有限制，本次未保存全部关键词检索的原始清单；Codex 须重新枚举。所有速度/质量结果均为作者报告，非目标 RTX3080/UD-Q4_K_XL 的本机证据。

## 2. 重点已发现的上游组合与独立实现

以下用于引导，不是白名单；组合中每项机制独立拆分，来源跨类别映射：

| PR | 机制、边界与证据 |
|---|---|
| [#9141](https://github.com/Niko1221/Strata/pull/9141) | CUDA consolidated stack：包含 #8860、#9021 graph invalidation、#9022 env polarity、#9040 dense arena、#9092 stack cap、#9093 page-cache eviction、#9076 DF2 batch auto、#9082 busy prefill/Green Contexts、#9069 HC SoA128/fused_gr fmaf/GDN Pipe T8、#9037/#8782 elastic slot KV 等；另 #9128 T8 宽度 corruption、#9067 DFlash2 layer split、#9073 register lean、#9072 lookup probe 和 QsaScoreRows 越界修复。作者主要在 5090 报告综合结果，不能当成 3080 结果；每个前置/修复均须回溯原 diff、评论和目标架构。 |
| [#8860](https://github.com/Niko1221/Strata/pull/8860) | 前一版 8 PR 汇总：#8684/#8725/#8734/#8737/#8832/#8836/#8902/#8903；作者描述 Tier1 与 Tier2 区分，后者含 MXFP8、u8xs8 P.V、HC Q8/Q4 等数值变化。旧 PR 已关闭不代表技术失败，追溯 superseded 关系。 |
| [#8948](https://github.com/Niko1221/Strata/pull/8948) | 32 项开关的架构守卫、Tier1 default、Tier2 opt-in、master escape hatch；读取完整 flag 表与默认优先级，逐项验证，不能直接开启组合。 |
| [#9160](https://github.com/Niko1221/Strata/pull/9160) | G≤8 时复用 IMMA 空闲半 tile：高低 radix Q.K/P.V 合并；默认 P2=0 的 0-ULP 声明与 P2=1/2/3/u16/split3(Q) 分离，后者需要质量和误差门槛。 |
| [#9156](https://github.com/Niko1221/Strata/pull/9156) | 空闲 VRAM 优先于专家 cache 让槽；#8326 为共享 KV 同类，partial map failure 清零为正确性修复。报告来自全专家驻留 3090 Ti，12GB 目标不必有同等空闲。 |
| [#9153](https://github.com/Niko1221/Strata/pull/9153) / [#9164](https://github.com/Niko1221/Strata/pull/9164) | .strata q4-lite prompt-end checkpoint 与 solo host lookup/warmup，不能误认为 GGUF 原生路径，研究跨引擎适配。 |
| [#9143](https://github.com/Niko1221/Strata/pull/9143) / [#9142](https://github.com/Niko1221/Strata/pull/9142) | v3 增量追加与 v2 多阶段 SAVE/RESTORE；版本、stage ownership、检查点索引/恢复、reclaim，核对原 Gyro 格式差异。 |
| [#8782](https://github.com/Niko1221/Strata/pull/8782) | SM86 batch device hits、lookup、MTP slot limit、KV grow、checkpoint recycle；与 #8778 Q8_V70/MMVQ_IL_86Q/ATTN_PF/HC_Q8_UP32/MOE_SH9 以及既有 SM86_PERF 比较，部分 placement/window 改变输出，不能混作 bit-exact。 |
| [#9090](https://github.com/Niko1221/Strata/pull/9090) | RMSNorm 寄存器保留 x 与提前 load w；作者说明源于 NInfer #150，需跨源去重；原报告未运行 standalone CUDA parity。 |
| [#6338](https://github.com/Niko1221/Strata/pull/6338) | FP16 conversion 256KiB lookup（4种 AVX2 dot）与 NT2 Q5_1 pool 结果；旧机 Ryzen 5800X3D、非 E2E，实际 XL down type/CPU cache 决定价值。 |
| [#9040](https://github.com/Niko1221/Strata/pull/9040) | 连续 256B aligned native dense slab，减少 cudaMalloc granule 浪费；全驻留 parity 与 partial placement 变化分离，目标显存节省实测。 |
| [#5243](https://github.com/Niko1221/Strata/pull/5243)、[#8428](https://github.com/Niko1221/Strata/pull/8428)、[#8515](https://github.com/Niko1221/Strata/pull/8515)、[#3907](https://github.com/Niko1221/Strata/pull/3907)、[#7889](https://github.com/Niko1221/Strata/pull/7889) | 关键词检索标题线索：CPU 量化/AVX512/ARM、i-quant down、expert warm-up、PLE RAM reserve；仅标题级证据，目标 ISA 和源码尚未核对。 |

## 3. 无遗漏枚举，不以关键词代替全量

1. 用授权的 GitHub CLI/API 获取 `GET /repos/Niko1221/Strata/pulls?state=all&sort=created&direction=asc&per_page=100&page=N` 的全部分页，直到 Link 无 next，记录请求、页数、异常、开始/结束时间；如并发更新造成重复/遗漏，用固定 cutoff、number 去重后重新核对。用独立 `search/issues?q=repo:Niko1221/Strata+is:pr` count 交叉核验，检索接口 1000 条限制不能用作全量分页；如需 search，按 created 日期递归分片且每片小于 1000。实际列表与统计可能因截止时间不同，明确原因。
2. 每个 PR number 创建 PR_LEDGER.csv 一条元数据，记录 title/body/state/draft/merged/created/updated/closed/base/head/merge SHA/files_count/作者、关联 issue、superseded_by、review/validation refs。抓取 /files（分页）、/commits（分页）、/comments、/reviews、issue comments；对 API 文件 patch 截断、超过 3000 files、删除分支或二进制产物，使用可访问 git objects、refs/pull/N/head、base...head、本地 diff/patch、commit ranges。禁止将截断或读取失败标为已审计。
3. 全部 PR 至少完成 scope triage：结合实际文件路径、diff stat、title/body，分类 relevant / maybe / irrelevant / unavailable。无关纯 GUI/翻译等可记录排除理由，不必逐行阅读，但服务、加载、Agent、内存、状态、编译、性能正确性与跨后端可借鉴机制不能仅按标签排除。相关和不确定 PR 必须看完整差异；源文件/调用路径优先于作者摘要。
4. 对主线、历史 tags、release branches、直接 commits 和原仓库生产 snapshot/patch stack 运行 `git rev-list --all`、`git log --all --full-history`、`git log -S/-G`、`git diff --name-status`、`git log --diff-filter=DR`、`git patch-id --stable` 和 range-diff。未绑定 PR 的 commit 同样必须归档；避免仅按作者或题目筛选。按实际 merge-base 判断已有上游与原创差异。
5. 按 21 技术类别逐模块反向查源：所有 kernel/ISA/geometry/quant dispatch、CMake、STRATA_*、CLI/config、tests/bench/profile、docs、service/agent/control/terminal、模型转换与内存协议；查遗留/删除/回退路径。关键词只用于补漏而非范围限制（如 sm_86、ampere、KQ256、VNNI、IMMA、MMVQ、MMQ、GDN、QSA、KV、VMM、PCIe、PLE、prefill、draft、lookup、cache、session、arena、graph、0-ULP、spill、batch、latency、throughput 等）。
6. 上游多个模型/后端的优化都登记：目标 Qwen4 GGUF 直接匹配；.strata、Flash-Next、Inkling、HY4、CPU/HIP/Metal/SYCL 等以机制借鉴，不能将其他模型/后端/ISA 的硬件指令或收益直接迁移。项目源许可证与第三方代码逐项核对。
7. 每批审计持久化结果，避免上下文耗尽；例如 50–100 PR 元数据一批、相关 diff 分模块逐个读取，保存 cursor/失败/重试。不要因找到很多候选就停止。按具体来源→canonical ID 多对多映射，把复合 PR 拆为独立机制，保留替代实现、不同硬件/量化的 variant、历史负证据。

## 4. 结构化审计交付

在 Issue #1 指定的审计目录增加：
- PR_LEDGER.csv：每个真实 PR 一条；number、state、draft、merged、SHA、metadata_status、files_total/read、diff_status、review_status、triage、reason、category_ids、canonical_ids、source_urls、blocker。
- COMMIT_LEDGER.csv：未经过 PR 的历史 commit、snapshot 及覆盖范围，关联 PR 或 canonical IDs。
- SOURCE_COVERAGE.csv：repo/ref/tag、PR/commit/file/hunk、planned/read/excluded/blocked、证据、未覆盖影响。
- SOURCE_TO_OPTIMIZATION.csv：多对多映射（source repo/type/id/sha/path/symbol/line/hunk -> canonical ID/variant、relationship、evidence grade）。
- LICENSE_MATRIX.md：来源与许可、是否可移植实现、仅借鉴算法、第三方注意事项。
- CATALOG_BY_TECHNOLOGY.md：按统一 21 类（可扩展），每项 canonical 技术仅一个主归属，次级标签和依赖链接，原始项目不作为主目录。
- UPSTREAM_DEDUP.md：目标选定 upstream SHA 中已存在、尚未合并、关闭未合并、被取代、回退、仅在不同 backend 的差异，逐项核对。
- AUDIT_STATE.md 与 COVERAGE.md：每批进度、计数与缺口；所有统计由结构化 ledger 生成，唯一 PR 数、审计完成率、相关 PR diff 覆盖率、独立技术数量分别计算。

完成条件：枚举 PR 集合与统计对账，每个实际 PR 均有 triage 或显式 blocker，每个相关/不确定 PR 的源码差异已检查或 blocked；所有相关直接提交、refs、实际 dispatch、历史失败证据、量化与资源模型完成；无缺口才称覆盖完成。不得用 95 技术族、258 来源记录或 PR 总数冒充独立优化数量。只整理、审计和设计验证，不执行生产变更或未经授权的测试。
