# Q6_K clean 对照

`src/kernels/cuda/iq_kernels.cu` 的 `sm86_down_q6k_clean_kernel` 针对单条激活。每个 256 元素 Q6_K 块由低四位、高两位、分组尺度及块尺度组成。令 q = low + 16 high − 32，则对应点积为各组的 dW · s组 · dX · Σ(qᵢ xᵢ) 之和。必须按原布局配对高低位、符号、16 元素权重尺度和 32 元素激活尺度。

通用 multi 保留多列状态。clean 特化单列，模式 1 暂存、2 直读、0 关闭。减小活跃寄存器集合可放宽驻留上限，不保证内存等待更短。目标是逐位保持原点积与规约。只在 SM86、down=14、2048/512、行长 420、无 Hadamard/gu_nib/tail、相关拆分允许且前面路径没有接管时适用。

## 消融

[首批 v009 分周期结果](../ablation-results.md)已收录整机比较，单核归因仍需独立验证。

旧 W7 记录寄存器 80→40。旧引擎作业 d58ffbb8d71547afa143589da9fc2e30 两周期预填比 1.0005、0.9999，解码约 1.044、1.0034，幅度不稳定。查看[三臂对照](../ablations/clean.yaml)，固定 mode 0，再比较 1、0、2。需核实 clean launch 计数和逐位结果。不能由 clean 胜过 multi 推导它胜过 LDS。
