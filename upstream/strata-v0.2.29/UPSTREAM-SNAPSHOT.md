# Upstream source snapshot

- Upstream repository: `Niko1221/Strata`
- Release tag: `v0.2.29`
- Tag target commit: `3f72fa282604d2405e00a73c928c5076bc0c0df0`
- The snapshot is placed under this directory to preserve the existing research documents at the repository root.
- One local benchmark-only change is applied to `engine/src/kernels/qsa_rows_bench.cpp`: use the compiled model geometry instead of hard-coded Flash-Next geometry. The patch is recorded in [`../../patches/0001-qsa-rows-bench-use-compiled-geometry.patch`](../../patches/0001-qsa-rows-bench-use-compiled-geometry.patch). No inference kernel or production algorithm was changed.
- Model weights, tokenizer/drafter assets, local configuration, build output, and executable are intentionally excluded.

## Build provenance

- Build type: CMake `Release`
- CUDA architecture: `86` (RTX 3080, SM86)
- CUDA compiler: `nvcc 13.5.37`
- Engine version reported by run logs: `0.1.77`
- Local executable SHA-256 (the executable used for these runs; executable not included): `3f04c9efee55f2c6da79fc58cfb97a2a451a8897f54a782cc1e9f95fe3a3646d`
- The engine logs report verify windows up to 8 tokens.
