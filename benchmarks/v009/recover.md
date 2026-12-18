# 给检索模型的提示词 · 版本管理前的优化缺口

只做只读考古。目标是找出进入版本管理前已经实现或测过、后来可能遗失的 Strata Qwen4 优化。不要改引擎、跑消融、构建、部署、访问生产会话或采集凭据。只在新建的工作目录写报告。不要另开代理。中文输出。

## 锚点

以 qwer12345qwer12345/strata-qwen4 的 PR #11 为比较对象。先核对 upstream/strata-v0.2.29/engine 的 Git 树 66acb00250c0ee5c9e982ebf31d74f3e1170223a。只读 benchmarks/v009/README.md、algorithms/README.md、docs/optimization/UNIFIED_OPTIMIZATION_CATALOG.md 的索引和需要的条目。v001/v002、v006/v007 各有相同二进制，模型变化与引擎变化分开。v008 有多个摘要。不要把版本号当源码身份证。

本机如存在，先读 /tmp/strata-handoff-2026-12-18.md、strata-audit-20261215/round3 下 source-tree-inventory、inheritance-audit、research-inventory、unresolved-issues、experiment-evidence-index 的相关行，以及 strata-manager-governance/optimizations 索引。再按其中给出的路径找旧源树、未提交补丁、构建清单和经授权的研究笔记。只读用户授权的项目资料，不遍历私人目录或原始聊天数据库。缺路径就列出，禁止编造。网络优先直连，失败只重试 http://127.0.0.1:7897，再失败就报告。

## 分三轮省上下文

1. 先列各源树、可见最早提交、时间范围、提交 ID、是否脏、未跟踪文件与构建目录。使用 git --no-optional-locks status --short、git log --all --reverse、git reflog --all、git stash list、git ls-files --others --exclude-standard 和定向文件清单。不要 checkout、reset、clean、gc、写 reflog 或解开 stash。区分首次记录、首次构建与首次上线。
2. 以编译清单为线索，查 CMakeCache、build.ninja、compile_commands、依赖 .d、链接清单、旧 .patch/.diff、备份源文件和离线二进制。仅用只读命令查看哈希、符号或字符串，禁止执行未知二进制。先按文件 SHA 去重，再按算法语义聚类。每次只读命中处前后约 20 行，优先找“构建引用但没进 Git”“入口仍设开关但代码不再读”“实现编入却无调用”“同名换了算法”“回退前实验有证据”。不受 .gitignore 限制，但跳过权重、会话、密钥、私人日志、依赖库和大对象内容。
3. 对每条候选在 v009 反查 参数→默认值→构建宏→调用点→形状门→内核→测试→样本。用 git log -S、-G、--follow、git diff --no-index、补丁内容和符号交叉核对。对比同一数学操作、量化类型、布局、GPU 架构、T、上下文和生效条件。改名、内联、融合、重写和仅在另一形状启用都不能仅凭 grep 无命中判遗失。旧记录的 Q5、12/14、14/14 要分开。检查旧构建究竟引用哪棵工作树。源码、编译、选路、实际执行、收益分别举证。

已知 v009 有 Single MMA、mode 8、紧凑跨组、单查询 WC、HC、GDN、PLE、ready DAG 与缓存保护。它们可用作检索流程的正对照，只有发现未覆盖的子机制才列新增项。失效或有害的实验也保留原因，不建议直接复活。不得重跑历史 qsa-20261213。

## 交付

写 findings.md、candidates.csv 和 coverage.md。每个算法一行，包含稳定 ID、原始公式或伪代码、优化了什么量、旧路径及行号或摘要、最早与最后证据、编译和执行证据、适用域、v009 对应实现及反证、状态、证据强弱、历史测量与负结果、最小验证建议。状态只能选“已保留、等价替换、部分缺失、疑似遗失、确认遗失、主动淘汰、证据不足”。

确认遗失需同时给出旧实现的直接证据、旧构建或运行关联、v009 同一适用域确无等价路径的反查记录。只有环境变量、名字或速度传闻时最多列线索。把历史实际部署与仅研究树存在的候选分栏。coverage 要写搜过的路径、时间、关键词、不可读范围和未解决问题。最终按证据强度与潜在影响列前五项，不凑数。所有报告脱敏，不复制聊天、密钥或正式请求，不推送。
