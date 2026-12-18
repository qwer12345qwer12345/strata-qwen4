# v010 相对 v009 的算法与补丁变更

在 PR #11 (`perf/v009`, `0015`–`0029`) 之上新增 3 个原子补丁：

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
