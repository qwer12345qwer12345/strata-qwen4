# Microbenchmark run — 2026-12-09

This is the final boot-time probe batch recorded on 2026-12-09. All nine commands exited zero (`summary.tsv`). The original paths were replaced with repository-relative artifact names.

| Probe | Result snapshot | Scope / limitation |
|---|---|---|
| DFlash2 bandwidth | reported 834.5–987.2 GB/s across tested sizes | Benchmark-reported throughput; not a claim about sustained card DRAM bandwidth. |
| DFlash2 launch | CUDA Graph chained-kernel cost 0.88–1.78 µs/kernel; stream path 1.51–2.42 µs/kernel | Synthetic launch probe. |
| DFlash2 GEMM | Q4 gate/up, down, and QKV benchmark variants completed; output marks tested variants `bitwise` | Synthetic shapes, not end-to-end model throughput. |
| DFlash2 attention | 49.9–52.2 µs/call across four variants | Some work is marked “part skipped”; this is not a full parity proof. |
| QSA selector at 512K | top-k 1.217→0.354 ms (3.4×); scores 5.065→0.813 ms (6.2×); selections identical 64/64 | Synthetic benchmark; accuracy check against FP64 passed in the tool output. |
| QSA row kernels at 512K | Qwen4 geometry confirmed; 8 parity cases, 0 differences; T=4 score stage 262.5→170.9 µs | Benchmark-only kernel comparison. |
| Q4_K/Q5_K, Q4_K/Q6_K, Q5_K/Q6_K prefill paths | six cells ran; fused path was faster in these samples | Synthetic 2048×512 shape; fused outputs have non-zero error relative to FP16 and differing hashes, so speed is not evidence of model-quality parity. |
| CPU Q4_K quant | AVX2 path: 26.58 GB/s DRAM-set, 35.53 GB/s L2-set | One short run; benchmark-defined working sets. |
| CPU expert rows | all three quant-pair cases ran, 5-round medians | Output explicitly says bits were not checked on this ISA; `all rows identical` is not a numerical reference-parity result. |

## Commands

Commands were run from the Release build on the headless boot. Each ran under `taskset -c 0-19`; GPU probes were admitted only when at least 6,000 MiB free was detected.

```text
dflash2_bw_bench
dflash2_launch_bench 32
dflash2_gemm_bench 8 q4 q4lite
dflash2_attn_bench 32 2047
qsa_select_bench 524288 64 3 524288
qsa_rows_bench --iters 12 --ctx 524288 --max-context 524288 --rows
prefill_expert_paths_bench --shape=2048,512,256,8 --only=Q4_K/Q5_K --only=Q4_K/Q6_K --only=Q5_K/Q6_K --tokens=512,2048 --repeats=3 --warm-ms=250 --sample=24
quant_bench --type q4_K --mb 64 --reps 3 --n 2048
pool_rows_bench --embd 2048 --ff 512 --experts 32 --rounds 5 --nt 1,2,4,6 --pair q4_K/q5_K --pair q4_K/q6_K --pair q5_K/q6_K
```

Raw command output is in [`logs/`](logs/). This batch does not include a CTest run or a full-model multi-repeat kernel A/B.
