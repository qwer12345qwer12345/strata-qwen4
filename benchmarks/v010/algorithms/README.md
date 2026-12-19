# v010 相对 v009 的算法与补丁变更

在 PR #11 (`perf/v009`, `0015`–`0029`) 之上的早期改动如下，后续 FB70 实验见文末：

## `0030-adapt-persist-and-overrides.patch` (`src/program/generate.cpp`)

1. **持久 `adapt_worker` (`JobThread`, `STRATA_ADAPT_PERSIST=1` 默认开启)**
   - **根因**：`nsys` node-level trace (`v009-base` / `v009-nodes`) 发现引擎每 2 个窗口新建一个 `strata-adapt` OS 线程执行 `cudaMemcpyAsync` H2D；新线程首次进入 CUDA 驱动存在 `1.4–8.4 ms` 阻塞（`v009-base`: 148 次 `>200 µs`、合计 **`789.72 ms`**；`v009-nodes`: 109 次、合计 **`153.79 ms`**）。常驻 `JobThread` 同口径仅 **`1.7 µs` 中位**。
   - **效果**（`v010-p1` `nsys`）：2 个常驻线程、**`0` 次 `>200 µs`**、全部 `cudaMemcpyAsync` 合计 `24.32 ms`（均值 `1.9 µs`，最大 `195.9 µs`），`adapt join = 0.00 ms`。
2. **显存与调度参数环境变量覆写**
   - `STRATA_LATE_ALLOC_MIB`：覆写 `auto_cache_slots` 中的 `kLateAllocMib`（默认 `256 MiB`，实测仅用 ~`22 MiB`）。设为 `64` 回收 `192 MiB`，增加 **`+78` 个 Q6_K 专家槽（`2610 → 2688`）**，32K 峰值显存 `11907 / 12288 MiB`（仍留 `381 MiB` 空余，无图驱逐）。
   - `STRATA_POOL_WORKERS` / `STRATA_VRAM_RESERVE_MIB`：置于 CLI 参数解析后立即生效（确保影响 `low_vram_rules`、`auto_cache_slots` 与线程池创建）。
   - `STRATA_ADAPT_ASYNC` / `STRATA_ADAPT_EVERY` / `STRATA_ADAPT_SWAPS` / `STRATA_ADAPT_MIN_GAIN` / `STRATA_ADAPT_DECAY` / `STRATA_ADAPT_MIN_U`：便于无重编译消融自适应策略。

## `0031-dense-tc-min-out-and-q8-warp.patch` (`src/kernels/cuda/native_mmvq.cu`)

1. **`STRATA_DENSE_I8_TC_MIN_OUT`（默认 `256`，v010 推荐 `1024`）**
   - **根因**：`v009-nodes.sqlite` vs `v010-p1.sqlite` 对比显示，`STRATA_DENSE_I8_TC=1, MIN_T=3` 在 `lm_head`（`864–1092 → 644.8 µs`，`837 GB/s`）、`draft_head`（`396.5 → 284.4 µs`，`812 GB/s`）与 `2048`-row 投影（`14.62 → 8.83 µs`）大幅胜出，但在 `512`-row 投影（`grid=32 < 70 SMs`）反而劣于 `native_mmvq_multi`（`6.66 vs 5.05 µs`，`+1.61 µs × ~50 calls/win`）。
   - 设 `MIN_OUT=1024` 保留所有大/中矩阵 Tensor Core 加速，同时回退 `512`-row 投影至 `native_mmvq_multi`。
2. **`q8_0_warp_gemv_kernel`（`STRATA_Q8_WARP_T`, 默认 `0` 关闭）**
   - 1-warp/row 合并读实验核；实测在 `T>=3` 上弱于 `dense_i8_tc`（`-3.5%`），保持默认关闭，仅作消融留档。

## `0032-gdn-fixed-k-extend.patch` (`src/core/verify.cpp`)

- `STRATA_GDN_FIXED_K=2` 将 `k2048<T>` 扩展至 `n=2..8` 并绕过 `!prof_on_` 门控供消融测试（默认 `1` 保持 v009 `n=3` 行为）。实测与 `MIN_OUT=1024` 搭配下未显著优于 `FIXED_K=1`（`m29 13.29 vs 13.27`），v010 生产配置保留 `STRATA_GDN_FIXED_K=1`。

## 既有隐藏开关（零代码新增，仅通过 v010 服务配置启用）

- `STRATA_HC_Q8_Q4=1` + `STRATA_HC_Q8_FAST=2`（`gr_up_q8_tc_q4_fast_kernel`）：`gr_up` 在 `T=3..6` 下实测加速 **`-27% ~ -36%`**（`T=3: 9.46 → 6.87 µs`, `T=4: 10.34 → 7.06 µs`, `T=5: 12.12 → 7.80 µs`, `T=6: 11.20 → 7.49 µs`）。
- `STRATA_DMA_BATCH=1`（`cudaMemcpyBatchAsync`）：批量提交自适应换入拷贝，降低驱动提交开销（`p3_dma_batch1`: `m29 13.34`，`gw 6.73`）。

## QSA 检索与验证图驻留

检索先对池化键评分，再选取 top-k。Single MMA 决定整数键的评分路径，多 CTA 决定如何并行求 top-k。把候选块按 CTA 分区后，每轮对各分区的桶计数求和，得到全局计数，再缩小第 k 个分数所在区间。长图会增加直方图、计数和写出等内核的启动开销。启动日志只能证明图捕获，不能证明每个窗口的执行路径。

单请求线性图按上下文分组 b、窗口宽度 T 和归约模式缓存。设图占用 m(b,T)，可用预算 M。若两组图占用之和超过 M，但活跃组单独可装下，反复从活跃组淘汰会让已经用过的 T 再次缺页。总时间包含每次重建的开销，故只看 GPU 等待会误判。

补丁 0034 在单阶段实例化缺显存且已尝试释放批图后，先查相同归约模式下另一组的最大可释放宽度。另一组同宽图可释放，预启动宽度在两组都受保护。无候选才沿用原规则。同步流后销毁选中图，并清空对应的首次启动标志。两组都装不下、请求频繁跨阈值时仍可能重建。单组预热是另一个独立对照，不能用它的成绩代替淘汰策略的测量。

## 线性 DFlash2 的候选长度与目标校验

补丁 0035 只对显式启用的单阶段服务请求改变候选长度。对最多七个猜测，令 qⱼ 为此前全部命中时第 j 个猜测继续命中的估计概率。窗口至少产出一个目标 token，忽略提前停止时

    E[N(T)] = 1 + Σ_{j=1}^{T−1} ∏_{i=1}^j qᵢ
    C(T) = (12 × (9.1 + 1.59 T) + Σ clipped_ms) / (12 + n_T)
    T* = argmax E[N(T)] / C(T)

成本先验以毫秒计，斜率沿用前期 SM86 数据，截距是近似值。每个宽度的实测更新限于先验的 0.5 至 1.5 倍，报告保留原始慢样本。STRATA_DF2_YIELD 缺省为 0，保留原阈值。1 直接取草稿置信度 pⱼ，2 按深度和八个等宽概率桶取 (8pⱼ + 命中次数)/(8 + 检验次数)。首次拒绝计一次失败，之后未验证的候选不计。统计仅在请求内有效。草稿置信度可能失准，窗口变化也可能改变浮点轨迹，必须同时检查实测吞吐、每窗产出和检索质量。目标采样和提交规则保持原样。

[FB70 实机对照、适用范围和样本](../fb70/README.md)

## 解码耗时的归因

补丁 0036 分开记录验证宽度、后缀复用和输出内部的精确重复。实际 32K 吞吐排名随输出翻转，96K 则存在相同输出、相同窗口数的直接对照。详见[机制分析、宽度加权及上下文容量实测](../fb70/mechanism.md)。
