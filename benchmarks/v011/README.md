# v011 Batch 1 与 v012 单卡长窗解码

适用于 Agentic387 UD-Q6_K_XL。Sakura 与早期 Agentic387 对照见 [v010](../v010/replay/README.md)。这里把权重驻留、HC 混合和 MTP 草稿分别验收。

- [算法、源码锚点与未采用的设计](algorithms/README.md)
- [核级计时、96K 固定回放、自由代码生成和对数概率](replay/README.md)
- [逐样本数据](replay/samples.csv)与[微测数据](replay/kernels.csv)

## 构建与分派

以 `upstream/strata-v0.2.29/engine` 为源码根目录。实机使用 CUDA 13.5.37，Ninja，Release，SM86。以下列出关键 CMake 配置。二进制摘要只标识实机产物，编译器、依赖库和目录布局变化可能改变字节。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_V009_SM86=ON
ninja -C build -j2 strata gr_parity qsa_merge_daily_parity
```

| 增量 | 提交 | 作用 |
|---|---|---|
| 0039 | f48c781 | GGUF 加载后释放文件页建议、MTP 专家和草稿头压缩与显存预算 |
| 0040 | 1f7a94c | 单 CTA 输出完整 HC 量化组，分离跨实现误差与图一致性 |
| 0041 | 14b578b | 单查询分块、按维度分带合并与合成数据验证 |
| 0042 | d7dd458 | 输出实际分派，允许在固定 MTP 启动行下用 STRATA_MTP_SPEC 比较深度 2 和 3 |

四个补丁在 77de9ed 上依次重放，所得源码与发布构建的 engine Git tree 均为 `1c4c54154f335589502416f6faaf4bc0018b6571`。实机独立源码仓对应 dafcac4。早期实验树与 PR 的图诊断代码不同，最终 ship 直接测发布文件。STRATA_MTP_SPEC 只对已指定 MTP 且原深度为 2 或 3 的运行生效，非空值只接受 2 或 3。服务使用 CLI，未设置测量覆写。

## 与 v010-agentic387-mtp2 的服务差异

| 机制 | 选择 |
|---|---|
| 文件页与预算 | STRATA_ARENA_FADV_DONTNEED=1，预留 192 MiB，STRATA_LATE_ALLOC_MIB=64 |
| 草稿专家及头 | STRATA_MTP_EXPERTS_Q=q4k，STRATA_MTP_Q4_HEAD=1 |
| HC | STRATA_HC_Q8_Q4=1，STRATA_HC_Q8_FAST=2，STRATA_HC_SM86_OPT=1 |
| MTP 单查询 | STRATA_MTP_ATTN=3，--mtp-window 32768 |
| 主干 | --max-context 409600，--kv int8，STRATA_ROUTE_TAIL_SKIP=0，19 workers |
| 会话 | --prompt-cache 16，--prompt-cache-spread，--conversation-cache-min-tokens 16384 |

微测可单独切换每项。服务启动时核对 Q4_K 专家 432 MiB、Q4_0 头 116.8 MiB、专家槽数、HC T=1..4 以及 MTP 首次实际调用的容量。日志中的 `window sizes` 包含后缀候选，MTP 深度以 `MTP windows up to` 为准。

## 发布结果

生产选择 `v012-agentic387-mtp3`，`--spec 3`。同一发布二进制、98,304 输入和 2,048 固定续写，Batch 1 → HC → HC 加注意力 → 深度 3 分别为 161.30、162.85、163.55、166.75 tok/s。早期实验中同窗自由代码生成从 172.65 提升到 180.40 tok/s。详见[账本与质量限制](replay/README.md)。

- 二进制 SHA-256 为 `bd9f80a417c06bce79d1ccf0369a376e8ac727db49bb88cf559cd052000562fb`。
- 当前服务日志确认 2801 槽、Single MMA、HC 短窗四个实例、MTP int8 单查询及两项草稿量化。管理器在 8080 完成推理，收到 OK 后恢复原会话，状态 PRODUCTION_READY。
- 部署复用静态文件的硬链接。引擎、启动配置、虚拟环境路径与清单独立替换。专家运行画像与会话分别复制。保留 v010-agentic387-mtp2 与 v011-agentic387-mtp2 原目录及各自运行状态。服务选择器接受 agentic-v010、agentic-v011、agentic-v012。切换会加载所选版本自己的会话。
