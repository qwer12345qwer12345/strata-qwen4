# v009 一次解码窗口如何工作

本文使用 Sakura Q6_K、SM86 和 q4_lite 的实际形状。引擎树为 `66acb00250c0ee5c9e982ebf31d74f3e1170223a`。各章先解释模型如何计算，再说明哪些中间结果可以重用、哪里引入近似、现有对照能证明什么。源码路径相对 [engine](../../../upstream/strata-v0.2.29/engine)。

## 从候选 token 到已提交前缀

[从预填到草稿验证和前缀提交](window.md)用跨块例子解释各层如何共享同一个历史边界。草稿模型提出候选，目标模型一次验证 T 行。窗口内每个位置只能读自己的可见前缀。预填可以一次处理很多位置，解码时还要考虑窗口尾部可能被拒绝。下面按数据依赖阅读。不同层使用不同混合器，PLE 在模型指定的位置注入。

| 要回答的问题 | 输入、计算与结果 | 关键正确性条件 |
|---|---|---|
| [PLE 如何引入短期上下文](ple.md) | token 历史 → n-gram 行号 → 外置嵌入 → 门控与因果卷积 → 残差更新 | 行号覆盖整个实际窗口，卷积历史保存归一化值 |
| [HC 如何组织残差](hc.md) | 四条流 → 门控混合 → 子层 → 分流写回 | 低秩投影的缩放顺序与写回权重 |
| [QSA 如何查找历史](qsa.md) | 可见前缀 → 建键与定标 → 相关性 → 位置选择 → 分页 K/V → 注意力输出与快照 | 不读未来位置，索引布局一致，尾块与同分规则正确 |
| [GDN 如何更新历史](gdn.md) | 投影与因果卷积 → 衰减 → 预测误差 → 秩一更新 → 门控读出 | 先衰减再写入，提交相同前缀的递归状态 |
| [路由专家如何执行前馈网络](experts.md) | 路由 → 权重驻留与分组 → 门控投影 → 量化和降维 → 按 token 合并 | CPU 与 GPU 保持相同路由归属，所有组恰好计算一次 |

验证结束后只推进已接受前缀。若两条实现首次在某个位置分歧，先检查进入该层的状态，再比较该章列出的中间量。量化可能改变后续生成内容和草稿接受数，即使某个核逐位不变，整窗工作量也可能不同。

## 如何解释吞吐

一次请求生成 N 个 token，经历 W 个窗口，总解码时间为 D 毫秒。解码速率为 1000N/D，也等于 1000×(N/W)/(D/W)。减少窗口数和缩短每窗时间都能加速。不同请求的中位数之间不必严格满足这个恒等式。

以 Single MMA 为例，512 token 长解码第一周期每窗耗时从 14.15 增至 14.53 ms，但窗口数中位从 250.5 降至 222，解码从 144.45 增至 158.80 tok/s。96K 长图对照则是每窗耗时两轮都下降。这两种现象应分别检验候选接受情况与每窗执行时间。

[完整分周期数据和限制](../ablation-results.md)覆盖 148/156 条主计划样本。另有 [离线数学复算](../check_math.py)和[合成数据结果](../math-results.json)。主机选路、图捕获、设备回放和端到端收益各自需要证据。编译几何修正、计时和 profiler 属于验证设施。曾出现输出损坏的共享专家 Cut C 未纳入本版。

## 实现索引

下列名称省略 STRATA_ 前缀。一个开关可能改变多个计算步骤，一步也可能横跨多个开关。

| 语义 | 实现位置 | 实验入口 |
|---|---|---|
| QSA | single.cuh、qsa_keyi8.cu、qsa_select.cu、qsa_decode_attn.cu | SINGLE_MMA、QSA_KEYI8、SELECT_LONG、TOPK_MULTI、ATTN_WC |
| 专家与缓存 | generate.cpp、iq_kernels.cu、pool.cpp | EXP_MODE、SM86_Q6K_DOWN_CLEAN、POOL_READY、POOL_READY_HOST。L3_PF 尚未登记 |
| HC | fused_gr.cu | HC_DOWN_Q4 |
| GDN | verify.cpp、fixed_k.cu | GDN_FIXED_K |
| PLE | ngram.hpp、ple.hpp、verify.cpp | PLE_EG |

## 离线检查

在仓库根目录运行下列命令。第一项用显式位置排序对照按块计票，检查分块 softmax 合并、GDN 完全写入、HC 零注入及 PLE 短预测。第二项覆盖量化误差、网格、投影和缓存边界。两项都使用独立标量模型，不代表 GPU 实现已通过逐位比对。

```bash
python3 benchmarks/v009/check_semantics.py
python3 benchmarks/v009/check_math.py
python3 benchmarks/v009/summarize.py
```
