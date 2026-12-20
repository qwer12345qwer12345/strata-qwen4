# v010 SM86 解码优化基准与服务配置

基线为 PR #11 (`perf/v009`, SHA-256 `dd9659a550358202347ad0c935e170df45ca9d6ce5aa4c039d0d16fc464f42e5`)。
目标硬件：RTX 3080 12 GB (SM86, 70 SM, 6 MB L2, P2 ~888 GB/s) + Intel Core Ultra 7 270K (8P+16E) + DDR5-6000 (96 GB/s)，模型 `sakura-qwen4-35b-a3b-abliterated-ud-q6_k_xl`。

[固定回放、长文草稿和中间压缩](replay/README.md)补充了 400K 的同序列验证。自由生成的每窗接受量增益未在固定文本上复现。

Sakura v010-fb70 已切换 409,600 上限和常驻长图，[增量实测与基线配置](fb70/README.md)单独记录。下文保留早期 v010 对 v009 的实验结果。

## 早期 v010 服务配置（与 v009 生产差异）

在保留 v009 既有参数（`STRATA_ADAPT_FETCH=0`、`STRATA_QSA_KEYI8=2`、`STRATA_EXP_MODE=8`、`STRATA_SM86_Q6K_DOWN_CLEAN=1`、`STRATA_HC_DOWN_Q4=1`、`STRATA_GDN_FIXED_K=1`、`STRATA_SH_FORK_LATE=0`、`--pool-workers 19`、`--vram-reserve-mib 128`、`--adapt-every 2 --adapt-swaps 192 --adapt-decay 0.92 --adapt-min-gain 1.5`）的基础上，新增：

```json
{
  "STRATA_ADAPT_PERSIST": "1",
  "STRATA_DENSE_I8_TC": "1",
  "STRATA_DENSE_I8_TC_MIN_T": "3",
  "STRATA_DENSE_I8_TC_MIN_OUT": "1024",
  "STRATA_HC_Q8_Q4": "1",
  "STRATA_HC_Q8_FAST": "2",
  "STRATA_LATE_ALLOC_MIB": "64",
  "STRATA_DMA_BATCH": "1"
}
```

> 说明：`STRATA_ADAPT_PERSIST=1` 为代码默认（纯工程修复，消除每 2 窗创建新 `strata-adapt` 线程引发的 `cudaMemcpyAsync` 驱动停顿）。其余参数均支持环境变量显式覆写回 `0` / `256` 以便 ABBA 消融。

## 最终验证摘要（同二进制 `03813393...` ABBA，未覆盖生产 v009）

- 候选二进制 SHA-256：`038133938c2a26d600bc2b276a6ae7703760d99e56ad9db6ff6e699a8725fce6`
- **32K 长解码（`v010-final-32k-v2`，`cycles: 2`，512 out，冷启动）**：
  - `ms/window`：`14.98 → 13.94 ms`（`-1.04 ms/w`，`-6.9%`）
  - `ms@T2.9`（按 `T` 线性归一化）：`14.51`（`14.44–14.58`）→ `13.64 ms`（`12.95–13.93`，**`-0.87 ms/w`，4/4 胜**）
  - `CPU wait`：`4.19 → 3.61 ms`（`-0.58 ms/w`，`-13.8%`）
  - `GPU-reach wait`：`7.60 → 7.41 ms`（`-0.19 ms/w`）
  - `draft()`：`1.17 → 1.08 ms`（`-0.09 ms/w`，`-7.7%`，**4/4 胜**）
  - `expert_cache_hit`：`82.7%`（2610 槽）→ `84.0%`（2688 槽，**`+78` 槽 / `+1.3%`**）
  - `decode_tps`：均值 `155.9 → 170.5 tok/s`（`+9.4%`，峰值 `223.0`）；中位数 `155.1 → 155.0`（Cycle 1 贪心接受率差异：`tpw 2.03 vs 2.30`，详见 [ablation-results.md](ablation-results.md)）
- **32K 三深度检索门控（`v010-final-32k-needle`，`0.1 / 0.5 / 0.9`）**：
  - `v009_baseline`：`12/12` 精确命中，截断 `0`
  - `v010_clean`：`12/12` 精确命中，截断 `0`

## 文件清单

- [ablation-results.md](ablation-results.md)：完整证据链、拒绝项与有损进阶讨论项
- [algorithms/README.md](algorithms/README.md)：相对 v009 的补丁与算法变更说明
- [samples.csv](samples.csv)：13 个已完成 `strata-lab` 任务、136 条脱敏样本
- [cycles.csv](cycles.csv)：`python3 benchmarks/v010/summarize.py` 可复算汇总
- [results.json](results.json)：结构化核心结果
- [ablations/](ablations/)：全部 `strata-lab` YAML 测试计划
