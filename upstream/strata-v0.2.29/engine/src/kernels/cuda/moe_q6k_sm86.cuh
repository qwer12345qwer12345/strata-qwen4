// Included in strata::kernels after the native Q6 and Q8 helpers.
#pragma once
namespace sm86_q6 {
using Ptr = unsigned long long;
// Self-resetting arrival counters (4 KB): the second arrival of each tile
// pair resets its slot to zero, so replays need no per-launch memset.
__device__ unsigned g_arrivals[64 * 16];
struct Plan {
    const Ptr *weights;
    const int *start, *count, *token, *dst;
    const block_q8_1 *x;
    block_q8_1 *h;
    float *out;
};

// No cross-byte carry: each 6-bit value plus 96 fits in a byte.
__device__ __forceinline__ int center(unsigned x) { return (x + 0x60606060u) ^ 0x80808080u; }

__device__ __forceinline__ float swiglu_value(float gate, float up) {
    return __fmul_rn(gate / (1.f + __expf(-gate)), up);
}
__device__ __forceinline__ void quant_value(float v, block_q8_1 *h) {
    int l = threadIdx.x & 31;
    float m = fabsf(v), s = v;
#pragma unroll
    for (int i = 16; i; i >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(~0u, m, i));
        s += __shfl_xor_sync(~0u, s, i);
    }
    float d = q8_1_finite(m / 127.f);
    h->qs[l] = q8_1_quant(v, d, m);
    if (!l)
        h->ds = q8_1_ds(d, s);
}

__device__ __forceinline__ void quant(float gate, float up, block_q8_1 *h) {
    quant_value(swiglu_value(gate, up), h);
}
template <bool ODD, bool CACHE_EVICT> __device__ __forceinline__ unsigned word(const uint8_t *src, int i) {
    const unsigned *p = reinterpret_cast<const unsigned *>(src - (ODD ? 2 : 0)) + i;
    unsigned a = CACHE_EVICT ? __ldcs(p) : *p;
    if constexpr (!ODD)
        return a;
    unsigned b = CACHE_EVICT ? __ldcs(p + 1) : p[1];
    return __byte_perm(a, b, 0x5432);
}

// Register-cached activations: four quantized words plus their scales, so
// the REG dot loop never re-reads h from global memory. DS_F32 keeps the
// scales as float4 (one entry); the half2 pair serves two-entry batches at
// 12 registers with zero SMEM staging.
template <bool DS_F32> struct RegAct;

template <> struct RegAct<true> {
    int4 q;
    float4 ds;
    __device__ __forceinline__ static RegAct load(const block_q8_1 *h, int lane) {
        const int o = 4 * (lane / 16) + (lane % 16) / 8;
        const int qi = lane & 7;
        return {
            make_int4(get_int_b4(h[o + 0].qs, qi), get_int_b4(h[o + 2].qs, qi),
                      get_int_b4(h[o + 8].qs, qi), get_int_b4(h[o + 10].qs, qi)),
            make_float4(__low2float(h[o + 0].ds), __low2float(h[o + 2].ds),
                        __low2float(h[o + 8].ds), __low2float(h[o + 10].ds))
        };
    }
    template <bool O, int D> __device__ __forceinline__ float scale() const {
        if constexpr (!O) return D == 0 ? ds.x : ds.y;
        else              return D == 0 ? ds.z : ds.w;
    }
};

template <> struct RegAct<false> {
    int4 q;
    half2 d01, d23;
    __device__ __forceinline__ static RegAct load(const block_q8_1 *h, int lane) {
        const int o = 4 * (lane / 16) + (lane % 16) / 8;
        const int qi = lane & 7;
        return {
            make_int4(get_int_b4(h[o + 0].qs, qi), get_int_b4(h[o + 2].qs, qi),
                      get_int_b4(h[o + 8].qs, qi), get_int_b4(h[o + 10].qs, qi)),
            __halves2half2(__low2half(h[o + 0].ds), __low2half(h[o + 2].ds)),
            __halves2half2(__low2half(h[o + 8].ds), __low2half(h[o + 10].ds))
        };
    }
    template <bool O, int D> __device__ __forceinline__ float scale() const {
        if constexpr (!O) return D == 0 ? __low2float(d01) : __high2float(d01);
        else              return D == 0 ? __low2float(d23) : __high2float(d23);
    }
};

// Row bases are 4-byte aligned. Odd blocks straddle two words, but
// neither adjacent load goes outside the row (qh ends before scales).
template <int K, int N, bool EVICT, bool WAIT = false, bool REG = false, int UNROLL = 1, bool DS_F32 = true>
__device__ __forceinline__ void direct_dot(const block_q6_K *w, const block_q8_1 *x, float (&sum)[N],
                                           const RegAct<DS_F32> *xreg = nullptr) {
    static_assert(!REG || (K == 2 && N <= 2));
    const int l = threadIdx.x & 31;
    const int sc = (l >> 4) * 8 + ((l & 15) >> 2);
#pragma unroll UNROLL
    for (int k = 0; k < K; k += 2) {
        auto part = [&](auto odd) {
            constexpr bool O = decltype(odd)::value;
            const auto &b = w[k + O];
            unsigned lo = word<O, EVICT>(b.ql, l);
            unsigned hi = word<O, EVICT>(b.qh, (l >> 4) * 8 + (l & 7)) >> ((l & 8) >> 2);
            // Finish staging activations after issuing the first ql and qh loads.
            if constexpr (WAIT && !O)
                __syncthreads();
            Split<14>::W a;
            a.vi[0] = center((lo & 0x0f0f0f0f) | ((hi << 4) & 0x30303030));
            a.vi[1] = center(((lo >> 4) & 0x0f0f0f0f) | (hi & 0x30303030));
            a.sc[0] = b.scales[sc];
            a.sc[1] = b.scales[sc + 4];
            a.d = __half2float(b.d);
#pragma unroll
            for (int j = 0; j < N; ++j)
                if constexpr (REG) {
                    // Accumulate in Split<14>::apply's order: a single a*b+c
                    // expression lets ptxas contract an FMA, which diverges
                    // from apply's rounded mul+add chain under cancellation.
                    const auto &xr = xreg[j];
                    const int u0 = O ? xr.q.z : xr.q.x;
                    const int u1 = O ? xr.q.w : xr.q.y;
                    float value = 0.f;
                    value += xr.template scale<O, 0>() * (__dp4a(a.vi[0], u0, 0) * a.sc[0]);
                    value += xr.template scale<O, 1>() * (__dp4a(a.vi[1], u1, 0) * a.sc[1]);
                    sum[j] += a.d * value;
                } else
                    sum[j] += Split<14>::apply(a, x + (j * K + k + O) * 8, l);
        };
        part(std::false_type{});
        part(std::true_type{});
    }
}

// A 32-row tile owns one complete Q8_1 block. For a 16-row tile the
// second arrival quantizes both halves, without a grid-wide barrier.
template <int THREADS, int ROWS_PER_CTA, int MAX_REGS = 64, bool CACHE_EVICT = true, int K_UNROLL = 1>
__global__ __launch_bounds__(THREADS, 65536 / (THREADS * MAX_REGS)) void gu_stream_q6k(Plan p, float *partial,
                                                                                       unsigned *flags) {
    constexpr int R = ROWS_PER_CTA, W = THREADS / 32;
    static_assert(THREADS % 32 == 0);
    static_assert((R == 16 || R == 32) && W >= 4 && R % W == 0);
    int g = blockIdx.y;
    if (g >= *p.count)
        return;
    int e = p.start[g], end = p.start[g + 1];
    int t = threadIdx.x, warp = t / 32, l = t % 32, row = blockIdx.x * R;
    extern __shared__ int4 xwords[];
    __shared__ float res[4][2 * R];
    const auto *base = reinterpret_cast<const block_q6_K *>(p.weights[g]) + row * 8;
    for (; e < end; e += 4) {
        int n = min(4, end - e);
        for (int j = 0; j < n; ++j) {
            auto src = reinterpret_cast<const int4 *>(p.x + p.token[e + j] * 64);
            for (int i = t; i < 144; i += THREADS)
                xwords[j * 144 + i] = src[i];
        }
        __syncthreads();
        auto run = [&](auto count) {
            constexpr int N = decltype(count)::value;
#pragma unroll 1
            for (int r = warp; r < 2 * R; r += W) {
                const auto *w = base + 8 * (r + (r >= R ? 512 - R : 0));
                float sums[N] = {};
                direct_dot<8, N, CACHE_EVICT, false, false, (N == 1 ? K_UNROLL : 1)>(
                    w, reinterpret_cast<const block_q8_1 *>(xwords), sums);
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    float v = warp_sum(sums[j]);
                    if (!l)
                        res[j][r] = v;
                }
            }
        };
        switch (n) {
        case 1:
            run(std::integral_constant<int, 1>{});
            break;
        case 2:
            run(std::integral_constant<int, 2>{});
            break;
        case 3:
            run(std::integral_constant<int, 3>{});
            break;
        default:
            run(std::integral_constant<int, 4>{});
        }
        __syncthreads();
        if (warp < n) {
            int b = (e + warp) * 16 + row / 32;
            if constexpr (R == 32) {
                quant(res[warp][l], res[warp][32 + l], p.h + b);
            } else {
                float *z = partial + b * 32;
                if (l < 16)
                    z[(row & 16) + l] = swiglu_value(res[warp][l], res[warp][16 + l]);
                // Publish all 16 lanes through lane 0. The second arrival
                // acquires the other half before its warp reads all 32 values.
                // A null flags buffer falls back to the self-resetting
                // g_arrivals counters, removing the per-launch memset.
                __syncwarp();
                unsigned *fl = flags ? flags : g_arrivals;
                unsigned prior = 0;
                if (l == 0) {
#if __CUDA_ARCH__ >= 700
                    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                 : "=r"(prior)
                                 : "l"(fl + b)
                                 : "memory");
#else
                    __threadfence();
                    prior = atomicAdd(fl + b, 1u);
                    __threadfence();
#endif
                }
                prior = __shfl_sync(~0u, prior, 0);
                __syncwarp();
                if (prior) {
                    if (l == 0)
                        fl[b] = 0u;
                    quant_value(z[l], p.h + b);
                }
            }
        }
        if (e + 4 < end)
            __syncthreads();
    }
}

template <int THREADS = 128, int ROWS_PER_CTA = 16, bool CACHE_EVICT = true, int MAX_REGS = 48,
          bool OVERLAP = true, int REG_MAX_N = 1>
__global__ __launch_bounds__(THREADS, 65536 / (THREADS * MAX_REGS)) void direct_q6(Plan p) {
    constexpr int K = 2, W = THREADS / 32, R = ROWS_PER_CTA;
    constexpr int tiles = 2048 / R;
    static_assert(THREADS % 32 == 0);
    static_assert(R % W == 0 && 2048 % R == 0);
    __shared__ int data[4 * K * 72];

    int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int i = blockIdx.x;
    if (i < *p.count * tiles) {
        int g = i / tiles, row = i % tiles * R;
        auto base = reinterpret_cast<const block_q6_K *>(p.weights[g]) + 8192 + row * K;
        int end = p.start[g + 1];
        for (int e = p.start[g]; e < end; e += 4) {
            int n = min(4, end - e);
            if constexpr (REG_MAX_N >= 1)
                if (n == 1) {
                    // Each lane reuses four activation words and their scales
                    // across its output rows; no global ds reads in the loop.
                    RegAct<true> reg[1];
                    reg[0] = RegAct<true>::load(p.h + e * 16, lane);
                    const block_q8_1 *h = p.h + e * 16;
                    const int dest = p.dst[e];
#pragma unroll 1
                    for (int r = warp; r < R; r += W) {
                        float sum[1] = {};
                        direct_dot<2, 1, CACHE_EVICT, false, true>(base + r * 2, h, sum, reg);
                        float val = warp_sum(sum[0]);
                        if (!lane)
                            p.out[dest * 2048 + row + r] = val;
                    }
                    continue;
                }
            if constexpr (REG_MAX_N >= 2)
                if (n == 2) {
                    // Two entries share each weight row; the half2 scale pair
                    // keeps both RegActs at 12 registers, zero SMEM staging.
                    RegAct<false> reg[2];
                    reg[0] = RegAct<false>::load(p.h + e * 16, lane);
                    reg[1] = RegAct<false>::load(p.h + (e + 1) * 16, lane);
                    const block_q8_1 *h = p.h + e * 16;
                    const int dest0 = p.dst[e], dest1 = p.dst[e + 1];
#pragma unroll 1
                    for (int r = warp; r < R; r += W) {
                        float sums[2] = {};
                        direct_dot<2, 2, CACHE_EVICT, false, true, 1, false>(base + r * 2, h, sums, reg);
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            float v = warp_sum(sums[j]);
                            if (!lane)
                                p.out[(j ? dest1 : dest0) * 2048 + row + r] = v;
                        }
                    }
                    continue;
                }
            for (int j = 0; j < n; ++j) {
                auto a = reinterpret_cast<const int *>(p.h + (e + j) * 16);
                for (int v = t; v < K * 72; v += THREADS)
                    data[j * K * 72 + v] = a[v];
            }
            if constexpr (!OVERLAP)
                __syncthreads();
            auto run = [&](auto cn) {
                constexpr int N = decltype(cn)::value;
                auto one = [&](int r, auto wait) {
                    constexpr bool first = decltype(wait)::value;
                    float sums[N] = {};
                    direct_dot<K, N, CACHE_EVICT, first>(base + r * K, reinterpret_cast<const block_q8_1 *>(data),
                                                         sums);
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        float v = warp_sum(sums[j]);
                        if (!lane) {
                            p.out[p.dst[e + j] * 2048 + row + r] = v;
                        }
                    }
                };
                if constexpr (OVERLAP)
                    one(warp, std::true_type{});
#pragma unroll 1
                for (int r = warp + (OVERLAP ? W : 0); r < R; r += W)
                    one(r, std::false_type{});
            };
            switch (n) {
            case 1:
                run(std::integral_constant<int, 1>{});
                break;
            case 2:
                run(std::integral_constant<int, 2>{});
                break;
            case 3:
                run(std::integral_constant<int, 3>{});
                break;
            default:
                run(std::integral_constant<int, 4>{});
            }
            if (e + 4 < end)
                __syncthreads();
        }
    }
}
} // namespace sm86_q6

#ifndef STRATA_Q6K_PROBE
bool sm86_q6k_resident(const NativeExpertLayout &L, const unsigned long long *weights, const int32_t *start,
                       const int32_t *count, const int32_t *dst, const int32_t *tok, int64_t cap, const void *x,
                       void *scratch, float *out, void *stream) {
    static const bool enabled = [] {
        const char *v = std::getenv("STRATA_SM86_Q6K_FAST");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!enabled || cap < 8 || cap > 64 || cap % 8 != 0 || L.gu_type != 14 || L.gu_row != 1680 || L.up_off != 860160 ||
        L.down_off != 1720320 || L.bytes != 2580480 || g_grouped_v1 || g_exp_phase || exp_mode() != 8 ||
        !sm86_q6k_down_clean_ok(L))
        return false;

    static const bool logged = [] {
        std::fprintf(stderr, "strata STRATA_SM86_Q6K_FAST=1 selected resident Q6_K mode 8 GU=256 down=128\n");
        return true;
    }();
    (void)logged;
    auto s = static_cast<cudaStream_t>(stream);
    // Reuse mode 8's existing 256-byte-aligned scratch partition.
    auto h = reinterpret_cast<block_q8_1 *>(static_cast<uint8_t *>(scratch) + 3 * cap * 512 * sizeof(float));
    sm86_q6::Plan p{weights, start, count, tok, dst, static_cast<const block_q8_1 *>(x), h, out};
    strata::dispatch::kernel(strata::dispatch::kExpert, 0, 14, 2048, 512, 14);
    const int tokens = static_cast<int>(cap / 8);
    const size_t x_bytes = std::min(4, tokens) * 64 * sizeof(block_q8_1);
    if (tokens == 1) {
        sm86_q6::gu_stream_q6k<256, 32, 64, true, 2>
            <<<dim3(16, cap), 256, x_bytes, s>>>(p, nullptr, nullptr);
    } else {
        // Mode 8 reserves three float planes before hq. Use one for
        // SwiGLU results; the self-resetting g_arrivals counters remove the
        // per-launch arrival memset entirely.
        auto partial = static_cast<float *>(scratch);
        sm86_q6::gu_stream_q6k<256, 16, 64, true, 4>
            <<<dim3(32, cap), 256, x_bytes, s>>>(p, partial, nullptr);
    }
    check("sm86_q6k_resident/gu");
    // v12-B winner (same-session): REG_MAX_N=2 register-cached two-entry
    // down path; n>=3 keeps the original SMEM staging path untouched.
    sm86_q6::direct_q6<128, 16, true, 48, true, 2><<<cap * 128, 128, 0, s>>>(p);
    check("sm86_q6k_resident/down");
    return true;
}
#endif
