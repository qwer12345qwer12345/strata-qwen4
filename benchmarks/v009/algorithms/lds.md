# mode 8 的 LDS down

每个路由条目 j 的输出是 yⱼ = Wd Q8_1(hⱼ)。同一专家的 m 条路由共用 Wd。逐条读权重时同一权重片可请求 m 次。把最多 4 条激活放进共享内存，让一份权重服务一个小批次，理想请求次数降为 ⌈m/4⌉。m=1 时这项复用收益为零。缓存、同步和占用率决定实际延迟。

`src/kernels/cuda/iq_kernels.cu` 的 `native_down_lds_kernel` 使用 LDS_NT=4、LDS_RB=64。512 维时每 CTA 的激活暂存为 4 × (512/32) × 36 = 2304 B。每条输出仍写回自己的 ent_dst，末批只读有效条目。代数不变，实际累加顺序与舍入要用设备 parity 核实。

完整网格经 use_lds_down 检查模式、格式及 n_ff≤4096。紧凑网格另受[严格谓词](stride.md)约束。v008 的 clean 抢先返回导致 mode 8 失效。v009 先试可用的 LDS，再考虑 clean。实验 6c6f10aba470462295b95a127ff6b9b4 在 CLEAN=1 时记录到 mode 8 选择。

## 消融

[首批 v009 分周期结果](../ablation-results.md)已收录整机比较，单核归因仍需独立验证。

历史 MODE8_RESULTS 的 12/14、T=1 down 约 13.6 µs，clean 约 16.4 µs，multi 28.51 µs。该表不代表 14/14。[mode8](../ablations/mode8.yaml) 用 8 与 0 比较整体。下钻要固定 gate/up，按 m=1、2、4、5 分桶，记录 down 耗时、权重读取和重放次数。仅在 mode 8 下翻转 CLEAN 可能两臂同核。
