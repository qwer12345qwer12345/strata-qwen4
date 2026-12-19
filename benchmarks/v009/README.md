# v009 · Sakura Q6_K / SM86

本分支面向 RTX 3080 12 GB 和 Qwen4-35B-A3B 的 q4_lite 几何。q4_lite 确定形状，量化由模型决定。实机 pack 的 40 行路由专家都是 14/14，即 gate、up、down 均为 Q6_K。

## 分叉和取舍

| 发布 | 二进制 SHA-256 前缀 | 可追溯的差异 |
|---|---|---|
| v001 / v002 | 97e3728d | v0.2.29 上的 20b164a39 工作树。构建目录还含未提交的 fixed_k.cu、verify、CMake 和缓存预算改动。两版共用引擎，v002 使用 Q5。 |
| v003 / v005 | b5884af3 | 从另一棵上游树重建。QSA KEYI8 线继续演进，PLE、HC、GDN、ready DAG 等本地增量没有全部带过来。 |
| v004 | 40c14c44 | 中间构建。缺少逐文件构建证明，未用它推断性能。 |
| v006 / v007 | a3ccb146 | 8b1137a 上叠加 Single MMA，含键存储、打分、快照和恢复。v007 切模型，二进制不变。 |
| v008 | b2ae8003 → df6554ac | 引入 clean，后来加入 READY 后的 profiler 钩子。主机当前构建与后一个摘要一致。实验单元 CLEAN=0，生产单元 CLEAN=1。 |

v008 的 clean 在 LDS 之前返回。历史 12/14 微基准测得 multi 28.51 µs、clean 约 16.4 µs、mode 8 LDS 约 13.6 µs。比较对象不同，且历史格式与实机不同。仅凭上述数据无法给出 14/14 的收益。

* v009 对完整网格优先选择 mode 8 的融合 gate/up 和 LDS down。SM86 14/14 紧凑网格新增两段跨组循环，按 y、y + gridDim.y 的顺序遍历，避免少算尾组。clean 仍可在 mode 0 对照中测试。
* QSA 沿用 v007 的 16 行、2112 字节布局。保留 DX、批量 TC、长窗口 top-k 和按完整 tile 复用快照前缀。单查询 INT8 K/V 用 v002 的整块 cp.async，排除 FP8、lane-cell 和显式实验路径。历史 T≥2 下整块暂存降低并发度，因此多查询保留原实现。
* PLE 默认用辅助线程。预测读取只有覆盖完整实际窗口时才可复用。保留 HC 双行读取、SM86 三 token Q8 GDN fixed-K、显式缓存预算、可选 ready DAG、诊断和 profiler。未带入已出现输出损坏的共享专家 Cut C 融合。ready DAG 仍需独立对比，未强制开启。

## 构建和验证

在仓库根目录执行，CUDA 工具链需在 PATH 中。实测使用 CUDA 13.5.37、GCC 16.2.1 和 CMake 4.5.1。

```bash
benchmarks/v009/build.sh /path/to/build-v009
```

专用构建默认使用 KEYI8=2 和 Single MMA。管理器会移除暂存候选继承的 SINGLE_MMA，因此要核对实际日志。显式 SINGLE_MMA=0 仍可用于对照。通用构建和基准程序保持原默认值。禁用混用不同 QSA 布局的会话快照。实验使用 cold 缓存。

复测时用 strata-lab stage 得到的摘要替换两个模板中的 @SHA256@（只填 64 位十六进制）。先 validate，取得实验窗口后再 submit。两个任务都显式声明 CLEAN=1，用于检查旧配置对新调度的影响。其余由实验单元提供，包括 EXP_MODE=8、HC_DOWN_Q4=1、GDN_FIXED_K=1 和 SH_FORK_LATE=0。运行完成后检查结果字段及 PRODUCTION_READY。独立 GPU 测试需要管理器登记相应版本的基准程序。

## 本次验证

- 引擎源码树 Git 对象为 `66acb00250c0ee5c9e982ebf31d74f3e1170223a`。从固定上游依次重放 16 个补丁得到同一个对象。构建主机逐一核对 2,887 个文件的 SHA-256。
- 暂存候选 SHA-256 为 `dd9659a550358202347ad0c935e170df45ca9d6ce5aa4c039d0d16fc464f42e5`。管理器记录的 release=v008 表示加载的生产模型与配置，实际引擎由候选摘要标识。该摘要没有独立注册的参数契约。
- CPU 构建的 12 项定向测试通过。CUDA 构建复跑其中 5 项主机测试通过。qsa_single_parity、q6k_down_clean_parity 和 expdec_bench 均已编译。管理器的同名独立基准指向旧二进制，未将其结果计入 v009。
- 32K 检索每例实际输入 32,696 tokens，深度 10%、50%、90% 的 exact_answer 和 needle_present 全部为真，均正常停止。三次预填分别为 3075.3、3292.3、3503.0 tok/s。每次只生成 7 tokens，不用来估算持续解码速度。
- 持续解码输入 32,248 tokens，预填 3455.6 tok/s，首 token 9374 ms。512 tokens 用时 3177 ms，解码 161.1 tok/s。达到生成上限，finish=length，truncated=true。该任务只检查非空输出和吞吐。222 个窗口，草稿接受 290/444，峰值显存 11,713 MiB。
- 两次实验都记录到 Single MMA 的 DX 和 TC 调用，以及 mode 8 LDS 的主机选择。日志也记录到 HC 和单查询 cp.async 的选择。图捕获时的调度日志无法证明每个分支都回放过，尤其没有单独计数紧凑网格和 GDN fixed-K。

[实测样本与作业 ID](results.json) 仅对应上述候选。未做跨引擎 ABBA、128K 长上下文、PPL 或 KL 对比，因此没有相对 v008 的提速比例或全局最优结论。两项实验结束时均恢复 v008。

## 生产晋级与后续验证

2026-12-18 22:46:29 UTC+8，生产指针切至 v009 后，管理器验证推理回答 OK 并恢复 1161 个会话 token，状态 PRODUCTION_READY。运行进程路径和二进制摘要与上述候选一致。保留 KEYI8=2、Single MMA=1、EXP_MODE=8、CLEAN=1。参数契约随晋级更新，候选实验时的原始记录保持不变。

- [完整计算流程与分模块数学说明](algorithms/README.md)及[离线数学复算结果](math-results.json)。复算命令为 `python3 benchmarks/v009/check_math.py`。
- [逐批消融提示词](ablate.md)与[14 份计划](ablations/)。[分周期消融与证据范围](ablation-results.md)收录 148/156 个主计划样本。ready 两臂都采用静态切片，host 未提交。旧失败任务另有 3 条记录。
- [版本管理前的定向检索提示词](recover.md)。本次未开展该检索。
