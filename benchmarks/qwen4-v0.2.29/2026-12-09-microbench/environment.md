# Test environment snapshot

Captured at the start of the microbenchmark run on 2026-12-09.

- OS/kernel: CachyOS, Linux `7.3.6-3-cachyos`
- CPU: Intel Core Ultra 7 270K Plus, 24 online CPU IDs, one thread per core
- GPU: NVIDIA GeForce RTX 3080, compute capability 8.6, 12,288 MiB reported total
- At the recorded snapshot: 11,931 MiB free, 1 MiB used, GPU utilization 72%; `nvidia-smi` listed no compute process. This utilization snapshot means the measurements should not be treated as a fully idle-GPU laboratory run.
- RAM: 62 GiB shown by `free`, about 60 GiB available at snapshot; swap was 0 B
- CUDA compiler: 13.5.37
- Build: CMake Release, CUDA architecture 86
- Test tasks were CPU-affined to CPU IDs `0-19`; the CPU row benchmark itself reports one worker/thread.

Machine hostname, local filesystem paths, model files, and request text are not included.
