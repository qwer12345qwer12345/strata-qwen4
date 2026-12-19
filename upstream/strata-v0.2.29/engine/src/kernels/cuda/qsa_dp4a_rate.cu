// src/kernels/cuda/qsa_dp4a_rate.cu - pure-compute rate probe (NO memory traffic inside the loops): the
// ops/clk/SM ceiling of FFMA vs IDP.4A (__dp4a) on this GPU, deciding whether the int8 DX scorer's achieved
// 0.84 IDP.4A/clk/SM (512K, nq4, perf_classify.md) is a hardware ceiling or a dependency-chain artifact.
//
//   (a) ffma8 : 8 independent FFMA chains per thread          -> the FP32 FMA peak rate
//   (b) idp1  : 1 dependent __dp4a chain per thread           -> the DX kernel's accumulator structure
//   (c) idp4  : 4 independent __dp4a chains per thread        -> ILP variant; idp4/idp1 = chain-latency gain
//   (d) mix8  : 4 FFMA + 4 IDP.4A chains interleaved          -> issue-slot contention (total inst rate)
// Per kernel it prints iters, threads, CTAs, µs (cudaEvent, best of 3 warmed runs) and ops/clk/SM at the
// nvidia-smi SM clock read at start (a context note: the clock can move during the run; rates scale
// inversely with it).  No ncu, no counters - timing and arithmetic only.
//
//   qsa_dp4a_rate [--device N] [--iters 4096] [--ctas-per-sm 8]
//   exit 0 (77: no GPU; 2: bad argument)
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define SMS 68   // RTX 3080 (GA102); printed next to every rate so a wrong-SM assumption is visible

__global__ void ffma8_kernel(float* __restrict__ out, int iters) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const float x = __int_as_float(((tid * 2654435761u) & 0x003FFFFFu) | 0x3F000000u);   // [0.5, 1)
    const float b = __int_as_float(((tid * 40503u + 7u) & 0x007FFFFFu) | 0x3F000000u);
    float a0 = x, a1 = x, a2 = x, a3 = x, a4 = x, a5 = x, a6 = x, a7 = x;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, x, b); a1 = fmaf(a1, x, b); a2 = fmaf(a2, x, b); a3 = fmaf(a3, x, b);
        a4 = fmaf(a4, x, b); a5 = fmaf(a5, x, b); a6 = fmaf(a6, x, b); a7 = fmaf(a7, x, b);
    }
    out[tid] = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

__global__ void idp1_kernel(int* __restrict__ out, int iters) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = (int) ((tid * 2654435761u) & 0x7F7F7F7Fu);   // four int8 lanes in [0, 127]
    const int b = (int) ((tid * 40503u + 7u) & 0x7F7F7F7Fu);
    int acc = 0;
    for (int i = 0; i < iters; ++i) acc = __dp4a(a, b, acc);   // one dependent chain - the DX structure
    out[tid] = acc;
}

__global__ void idp4_kernel(int* __restrict__ out, int iters) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = (int) ((tid * 2654435761u) & 0x7F7F7F7Fu);
    const int b = (int) ((tid * 40503u + 7u) & 0x7F7F7F7Fu);
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int i = 0; i < iters; ++i) {
        c0 = __dp4a(a, b, c0); c1 = __dp4a(a, b, c1); c2 = __dp4a(a, b, c2); c3 = __dp4a(a, b, c3);
    }
    out[tid] = ((c0 + c1) + (c2 + c3));
}

__global__ void mix8_kernel(float* __restrict__ outf, int* __restrict__ outi, int iters) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const float x = __int_as_float(((tid * 2654435761u) & 0x003FFFFFu) | 0x3F000000u);
    const float b = __int_as_float(((tid * 40503u + 7u) & 0x007FFFFFu) | 0x3F000000u);
    const int ia = (int) ((tid * 2654435761u) & 0x7F7F7F7Fu);
    const int ib = (int) ((tid * 40503u + 7u) & 0x7F7F7F7Fu);
    float f0 = x, f1 = x, f2 = x, f3 = x;
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int i = 0; i < iters; ++i) {
        f0 = fmaf(f0, x, b); d0 = __dp4a(ia, ib, d0);
        f1 = fmaf(f1, x, b); d1 = __dp4a(ia, ib, d1);
        f2 = fmaf(f2, x, b); d2 = __dp4a(ia, ib, d2);
        f3 = fmaf(f3, x, b); d3 = __dp4a(ia, ib, d3);
    }
    outf[tid] = ((f0 + f1) + (f2 + f3));
    outi[tid] = ((d0 + d1) + (d2 + d3));
}

static double sm_clock_ghz(double* mhz_out) {
    FILE* p = popen("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits", "r");
    if (p == nullptr) return 0.0;
    int mhz = 0;
    if (fscanf(p, "%d", &mhz) != 1) mhz = 0;
    pclose(p);
    *mhz_out = (double) mhz;
    return (double) mhz / 1000.0;
}

struct Row { const char* name; double ops; double us; };

int main(int argc, char** argv) {
    int device = 0, iters = 4096, ctas_per_sm = 8;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ctas-per-sm") == 0 && i + 1 < argc) ctas_per_sm = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: qsa_dp4a_rate [--device N] [--iters 4096] [--ctas-per-sm 8]\n");
            return 2;
        }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::puts("SKIP: no GPU"); return 77; }
    if (cudaSetDevice(device) != cudaSuccess) { std::fprintf(stderr, "qsa_dp4a_rate: cudaSetDevice failed\n"); return 2; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);
    double mhz = 0.0;
    const double ghz = sm_clock_ghz(&mhz);
    std::printf("device %d (%s %d.%d), %d SMs assumed, nvidia-smi SM clock at start: %.0f MHz "\
                "(context note - the clock can move during the run; rates scale inversely with it)\n",
                device, prop.name, prop.major, prop.minor, SMS, mhz);
    if (ghz <= 0.0) std::fprintf(stderr, "qsa_dp4a_rate: no SM clock from nvidia-smi; rates use 1.0 GHz\n");
    const double clk = ghz > 0.0 ? ghz : 1.0;

    const int threads = 256, ctas = SMS * ctas_per_sm, ntid = threads * ctas;
    float* of = nullptr;
    int* oi = nullptr;
    if (cudaMalloc((void**) &of, (size_t) ntid * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &oi, (size_t) ntid * sizeof(int)) != cudaSuccess) {
        std::puts("qsa_dp4a_rate: alloc failed");
        return 2;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    Row rows[4] = {};
    auto time_it = [&](int idx, const char* name, double ops, auto launch) {
        double best = 1e30;
        for (int r = 0; r < 3; ++r) {
            launch();                                   // warm
            cudaEventRecord(e0);
            launch();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            best = std::min(best, 1000.0 * (double) ms);
        }
        rows[idx] = {name, ops, best};
        std::printf("  %-6s iters %6d  threads %7d  CTAs %5d  %9.1f us  %8.2f ops/clk/SM  (%7.1f Gop/s)\n",
                    name, iters, ntid, ctas, best, ops / (best * 1e-6 * clk * 1e9 * SMS), ops / (best * 1e-6) / 1e9);
    };
    const double ops_f = (double) iters * 8 * ntid;   // ffma8: 8 FMA/iter/thread; mix8: 4+4 inst/iter/thread
    const double ops_d = (double) iters * ntid;       // idp1: 1 dp4a/iter/thread; idp4: 4
    time_it(0, "ffma8", ops_f, [&] { ffma8_kernel<<<ctas, threads>>>(of, iters); });
    time_it(1, "idp1", ops_d, [&] { idp1_kernel<<<ctas, threads>>>(oi, iters); });
    time_it(2, "idp4", ops_d * 4, [&] { idp4_kernel<<<ctas, threads>>>(oi, iters); });
    time_it(3, "mix8", ops_f, [&] { mix8_kernel<<<ctas, threads>>>(of, oi, iters); });
    const double r_ffma = rows[0].us > 0 ? rows[0].ops / rows[0].us : 0.0;
    const double r_idp1 = rows[1].us > 0 ? rows[1].ops / rows[1].us : 0.0;
    const double r_idp4 = rows[2].us > 0 ? rows[2].ops / rows[2].us : 0.0;
    std::printf("  IDP.4A:FFMA per-instruction rate ratio: idp1 %.3f, idp4 %.3f (1.0 = same issue rate, 0.5 = half)\n",
                r_ffma > 0 ? r_idp1 / r_ffma : 0.0, r_ffma > 0 ? r_idp4 / r_ffma : 0.0);
    std::printf("  chain-latency gain idp4/idp1: %.2fx   (0.84/clk/SM in the real kernel vs idp1's rate here "\
                "= the recoverable headroom)\n", r_idp1 > 0 ? r_idp4 / r_idp1 : 0.0);
    cudaFree(of);
    cudaFree(oi);
    return 0;
}