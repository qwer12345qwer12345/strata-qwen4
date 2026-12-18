# 单查询 INT8 KV 整块注意力

原路径逐单元读选中的 K、V。令 sᵢ=qᵀkᵢ/√d（实际使用传入 scale），每块 c 计算 m_c=max sᵢ、l_c=Σexp(sᵢ−m_c)、a_c=Σexp(sᵢ−m_c)vᵢ。取 m=max m_c，则输出为 Σexp(m_c−m)a_c / Σexp(m_c−m)l_c。只对有效单元求和，空块跳过。该式来自分子分母同乘 exp(−m)。

`src/kernels/cuda/qsa_decode_attn.cu` 的 attn_chunk_q8_wc_kernel 将整块代码和每 64 维尺度用 cp.async 预取到共享内存，等待完成再消费。只改变取数调度，须验证 mask、尺度、尾块及规约。默认 SM86、q4_lite、n_q=1、INT8 K 和 V、非 FP8、非 lane-cell、未显式指定研究核。ATTN_WC=1 仍受这些形状门约束。

## 消融

历史 PR #6 的 T=1 记录约 34.8–35.6→29.7–30.3 µs。T≥2 共享内存挤占并发度，历史表现反向，因此该区间维持多查询实现。v009 有单查询选路日志。[wc](../ablations/wc.yaml) 应按 n_q 分层计数，T≥2 为负对照。比较输出误差、等待周期及整体解码，不将 T=1 的局部收益外推至所有窗口。
