# 长窗口图与多 CTA top-k

短序列每查询由一个线程块选取。长序列将有效区间划分给多个 CTA。对于当前前缀下的下一个 8 位数字 d，各分片直方图相加 H(d)=Σᵣ Hᵣ(d)。从高到低累计找到包含剩余第 k 名的桶，扣掉严格更大的数量，再细化下一字节。四轮确定阈值 τ，保留全部 >τ 项，并按原顺序补足 k−#{s>τ} 个等分项。整数计数可交换，等分时需保留原有次序。固定分数与有效掩码时目标为相同 ID。

`src/core/verify.cpp` 在 SELECT_LONG 开启且 pos0+T≥65536（默认阈值）时切换图。`src/kernels/cuda/qsa_select.cu` 中 qsa_block_topk_long 还需 scratch、active_blocks≤0、查询数和 cap 合法、未强制旧路径。TOPK_MULTI 未设时按容量自动判断，1 强制尝试，0 禁用。四次直方图加 count、emit 增加启动开销，短窗口未必受益。

## 消融

[long](../ablations/long.yaml) 比较两套图的总体成本，[topk](../ablations/topk.yaml) 固定长图强制开关多 CTA。二者用 96K 避开 32K 未过阈值的假对照。核实格点数、实际 pos0 和命中。测试全等分、边界并列、空片、尾块，逐项对齐 ID。未获 v009 设备对照。
