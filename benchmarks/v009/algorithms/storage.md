# 分组 INT8 键与 dp4a 消费

基准对每个完整块的 128 维 pooled key k 计算 S(k)=Σₕ max(0, qₕᵀk)，共 4 个头。每个头先取正部，再相加。未满块另由 tail 路径和掩码处理。`src/kernels/cuda/qsa_keyi8.cu` 中 KEYI8=1、2 与本页相关，须显式 SINGLE_MMA=0。

原 FP32 行为 512 B。每 32 元素用尺度 d=max|kᵢ|/127，存舍入后的 INT8 和 FP16 尺度，零组编码为零。128+4×2=136 B 有效载荷按 160 B 行距访问。模式 1 解量化后走半精度消费，模式 2 的 DX 对 query 每 8 元素量化。后者每头近似为 Σⱼ d⌊ⱼ/₄⌋ aⱼ Σᵢ∈ⱼ uᵢvᵢ。每组两次四元素整数点积，8×127² 远小于 INT32 上限。量化和尺度舍入有损。

专用 DX 的共享行宽为 36 个 32 位字。连续 8 行的起始 bank 为 (4r+c) mod 32，128 位访问的 8 组各占 4 个 bank。原宽 32 时全部同起点。这里的 144 B 是片上行距，与外存的 160 B 分开。参见 block_scores_dx_i8_kernel。

## 消融

历史 KEYI8=2 parity 中位 Jaccard 0.9942，0 个越界交换。[storage](../ablations/storage.yaml) 与[检索](../ablations/storage-needle.yaml)仅比较 2、0，同时改变存储和消费精度。模式 1 仅有旧 DX 实现，在 v009 整机启动时被通用路径拒绝，见[失败定位](../ablation-results.md)。要拆出 padding 效应需固定打分顺序另做 bank 冲突计数。这里只保留旧链作实验对照，生产用 [Single MMA](single.md)。
