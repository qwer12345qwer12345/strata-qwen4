# Inference timing probe — 2026-12-09

This report compares one unprofiled run with one run using `STRATA_DECODE_TIMING=1` and `STRATA_VERIFY_PROFILE=1`. Each server was restarted between modes. It is a diagnostic pair, not a repeated or randomized performance A/B. The prompts and generated text are intentionally omitted; only token counts and timing summaries are retained. Sanitized engine excerpts are in [`profile-excerpts.txt`](profile-excerpts.txt).

## Engine and model setup

- Source: Strata `v0.2.29`, commit `3f72fa282604d2405e00a73c928c5076bc0c0df0`; engine logs report `0.1.77`.
- Model: Unsloth Qwen4-35B-A3B UD-Q4_K_XL, Q8_0 PLE, DFlash2 Q4_0 SELQ4. The weights and draft assets are not in this repository.
- Reported architecture: `qwen4exp_q4_lite`; RTX 3080 SM86.
- Common observed options: max context 524,288; INT8 KV, resident KV 16,384; prefill chunk 4,096; 19 pool workers; VRAM reserve 128 MiB; DFlash2 `--spec 6 --draft-conf 0.35`; verify windows up to 8.
- The compared runs used the same engine arguments. The profiled run added only the two timing environment variables above.

## Request-level results

| Request | Mode | Prompt tokens | Generated | Prefill | Decode | Expert-cache hit | Draft accepted | Finish |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Short code | Baseline | 61 | 768 | 281 tok/s | 207.5 tok/s | 86.9% | 490/808 (60.6%) | length cap |
| Short code | Profile | 61 | 768 | 306 tok/s | 187.9 tok/s | 86.8% | 484/798 (60.7%) | length cap |
| Long prompt | Baseline | 28,036 | 512 | 4,374 tok/s | 170.0 tok/s | 87.7% | 280/519 (53.9%) | length cap |
| Long prompt | Profile | 28,036 | 512 | 4,289 tok/s | 162.0 tok/s | 87.3% | 286/503 (56.9%) | length cap |

The profiled rows were about 9.4% slower on short decode and 4.7% slower on long decode; long-prompt prefill was about 1.9% slower. With one run per condition, these differences cannot distinguish instrumentation cost from ordinary clock, thermal, and run-order variation.

## What the probe recorded

- Short-code profiled request: 14.39 ms/window; verify 13.12 ms, including 8.32 ms in the engine's `GPU-reach wait` category and 3.90 ms in per-layer host work; measured CPU expert category 2.95 ms/window; draft 1.13 ms/window.
- Long-prompt profiled request: 13.98 ms/window; verify 12.67 ms, including 8.82 ms in `GPU-reach wait` and 3.02 ms per-layer host work; measured CPU expert category 2.38 ms/window; draft 1.21 ms/window.
- These are nested/overlapping timing lanes as emitted by Strata; they should not be summed as independent hardware execution times. `GPU-reach wait` is an observed wait category, not a direct GPU-compute duration. The pair points to time spent waiting for verify progress plus CPU-side expert work, but does not by itself prove which resource is the root cause.
- Expert-cache hit rates were similar across this pair (about 87% on the measured generation requests); KV streaming reported 97.4–99.8% VRAM block-read hits.

No response bodies, prompts, local paths, server configs, or raw request JSON are included.
