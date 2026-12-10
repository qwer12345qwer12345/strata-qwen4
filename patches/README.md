# Local source delta

`0001-qsa-rows-bench-use-compiled-geometry.patch` is the only local source delta from upstream tag `v0.2.29`. It fixes benchmark geometry for Qwen4 `q4_lite` (16 query heads, 2 KV heads, head dimension 256, 4 indexer heads, indexer dimension 128). It does not alter inference kernels. The updated benchmark emitted the same geometry in the test log.
