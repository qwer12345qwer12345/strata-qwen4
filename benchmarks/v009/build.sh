#!/usr/bin/env bash
# Build only. GPU measurements run in an isolated Strata Lab window.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
build=${1:-"$root/build/v009-sm86"}
cmake -G Ninja -S "$root/upstream/strata-v0.2.29/engine" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_V009_SM86=ON
cmake --build "$build" --parallel "${JOBS:-4}" --target \
  strata expdec_bench qsa_single_parity q6k_down_clean_parity v009_test ready_expert_dag_test
ctest --test-dir "$build" --output-on-failure -R '^(ready_expert_dag_test|v009_.*)$'
sha256sum "$build/strata"
