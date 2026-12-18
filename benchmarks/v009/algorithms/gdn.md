# GDN 侧投影 fixed-K

`src/core/verify.cpp` 中 gdn_fk 只替换 QKV 和 Z 两个线性投影，不改变递归。K=2048 分为 64 个 32 元素块。yᵣₜ=Σᵦ dWᵣᵦ dXₜᵦ Σᵢ wᵣᵦᵢ xₜᵦᵢ。Q8_0 块为 34 B，Q8_1 为 36 B。两者尺度不同，不能把整数总和最后统一乘一个尺度。

`src/kernels/cuda/fixed_k.cu` 用 128 线程处理一行。线程 j 取块 ⌊j/4⌋ 和 ⌊j/4⌋+32，各取偏移 8(j mod 4) 开始的 8 项。128×2×8=2048，分片互斥且完备。两次 dp4a 得到一个局部和，权重在 T 列间复用。先合并四个 warp 对应 lane，再作蝶形规约。覆盖证明不包含浮点重排误差。

生产入口要求编入 STRATA_FIXED_K_CUDA、GDN_FIXED_K 非零、SM86、T=3、N/C/ZV=2048/8192/4096、两权重 native_type=8、非 batch_rec、非 prof、无交错投影接管。当前 native_mmvq_il_supported 的类型白名单不含 8。模板实例 2…8 不代表入口启用这些 T。

## 消融

[gdn](../ablations/gdn.yaml) 固定其他分派，先核实权重和 T 分布，再看 k2048<3> 执行次数、两矩阵各自输出及耗时。若观测手段开启 prof_on_，该实验会关闭被测路径。当前未独立证明命中，不能报收益。
