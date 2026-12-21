// Included inside strata::kernels for access to the production BF16 gate body.
namespace gdn_pair_sm86 {
struct W34 {
    half d;
    uint16_t q[16];
};
struct X36 {
    half2 ds;
    int q[8];
};
__device__ int pair16(const uint16_t* a) { return int(unsigned(a[0]) | (unsigned(a[1]) << 16)); }

static_assert(sizeof(W34) == 34 && sizeof(X36) == 36);
// The first CTAs cover 64 gate rows, one warp per row, with the original FP32 activation.
template <int T> __device__ __forceinline__ void gates(GdnPairGates arg, int bx) {
    gdn_ab_body<T, true>(bx, arg.xm, arg.wa, arg.wb, arg.dt, arg.sa, arg.gate, arg.beta, 2048, 32, T, 1);
}
template <int T, int R, bool Tail = false>
__global__ void pair_dp(const W34* w, const W34* w2, const X36* x, float* y, float* z, GdnPairGates arg) {
#if __CUDA_ARCH__ >= 800
    if (!Tail && blockIdx.x < 16) {
        gates<T>(arg, blockIdx.x * 2);
        return;
    }
    int row = (blockIdx.x - (Tail ? 0 : 16)) * R, n = Tail ? 2048 : 8192;
    if (row >= 8192) {
        row -= 8192;
        n = 4096;
        y = z;
        w = w2;
    }
    int i = threadIdx.x, l = i % 32, h = i / 32, u = i % 4 * 2;
    float sum[R][T] = {};
#pragma unroll
    for (int j = 0; j < (Tail ? 4 : 2); j++) {
        int k = i / 4 + j * 32;
#pragma unroll
        for (int r = 0; r < R; r++) {
            auto& a = w[(row + r) * (Tail ? 128 : 64) + k];
            int p, q;
            if constexpr (T == 3 && !Tail) {
                // Even blocks begin with an aligned scale, odd blocks with aligned quants.
                auto bytes = reinterpret_cast<const unsigned char*>(w) + ((row + r) * 64 + k) * 34 + 4 * u;
                auto v = reinterpret_cast<const unsigned*>(bytes + 2 * (k & 1));
                unsigned x0 = v[0], x1 = v[1], x2 = (k & 1) ? 0 : v[2];
                p = (k & 1) ? x0 : __byte_perm(x0, x1, 0x5432);
                q = (k & 1) ? x1 : __byte_perm(x1, x2, 0x5432);
            } else {
                p = pair16(a.q + 2 * u);
                q = pair16(a.q + 2 * u + 2);
            }
#pragma unroll
            for (int t = 0; t < T; t++) {
                auto& b = x[(Tail ? 128 : 64) * t + k];
                int s = __dp4a(q, b.q[u + 1], __dp4a(p, b.q[u], 0));
                sum[r][t] += __half2float(a.d) * __low2float(b.ds) * float(s);
            }
        }
    }
    __shared__ float red[R * T][4][32];
#pragma unroll
    for (int j = 0; j < R * T; j++)
        red[j][h][l] = sum[j / T][j % T];
    __syncthreads();
#pragma unroll
    for (int j = h; j < R * T; j += 4) {
        float s = red[j][0][l] + red[j][1][l] + red[j][2][l] + red[j][3][l];
#pragma unroll
        for (int d = 16; d; d /= 2)
            s += __shfl_xor_sync(~0u, s, d);
        if (!l)
            y[j % T * n + row + j / T] = s;
    }
#endif
}
// Each warp accumulates one of eight K stripes. One stage holds 16 x 256 weights.
// T=8 stages the complete activation once. T=4 streams it alongside the weights.
// Lead uses one extra slot so the next transfer can start before this tile's MMA.
template <int T, int P, bool AB, int K, bool Lead>
__global__ void pair_tc(const W34* w, const W34* w2, const X36* x, float* y, float* z, GdnPairGates arg) {
#if __CUDA_ARCH__ >= 800
    static_assert(P >= 2 && P <= 4 && (T == 3 || T == 4 || T == 8));
    if constexpr (AB) {
        if (blockIdx.x < 8) {
            gates<T>(arg, blockIdx.x * 4);
            return;
        }
    }
    int row = (blockIdx.x - (AB ? 8 : 0)) * 16, n = K == 8 ? (AB ? 8192 : 4096) : 2048;
    if (row >= 8192) {
        row -= 8192;
        n = 4096;
        y = z;
        w = w2;
    }
    __shared__ __align__(16) unsigned char sm[P][4352];
    __shared__ __align__(16) unsigned char sx[T == 8 && AB ? 1 : P][T == 8 && AB ? T * 2320 : T * 304];
    int i = threadIdx.x, h = i / 32, g = i % 32 / 4, u = i % 4;
    auto src = (const uint4*)(w + row * K * 8);
    auto copy = [](void* dst, const void* s) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(s)
                     : "memory");
    };
    // The activation is shared by all row tiles. Keep those transfers in L1.
    auto copy_x = [](void* dst, const void* s) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(s)
                     : "memory");
    };
    auto stage = [&](int j) {
        int a = i / 16, b = i % 16;
        copy(sm[j % P] + a * 272 + b * 16, src + a * K * 17 + j * 17 + b);
        if (i < 16)
            copy(sm[j % P] + i * 272 + 256, src + i * K * 17 + j * 17 + 16);
        if constexpr (!(T == 8 && AB))
            if (i >= 32 && i < 32 + T * 18)
                copy_x(sx[j % P] + ((i - 32) + (i - 32) / 18) * 16,
                       ((const uint4*)x) + ((i - 32) / 18 * K + j) * 18 + (i - 32) % 18);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // Keep eight input rows resident for the front projection. Pad by one uint4 per token.
    if constexpr (T == 8 && AB) {
#pragma unroll
        for (int j = i; j < T * K * 18; j += 256)
            copy_x(sx[0] + (j + j / (K * 18)) * 16, ((const uint4*)x) + j);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    constexpr int D = P - Lead;
#pragma unroll
    for (int j = 0; j < D; j++)
        stage(j);
    float s[4] = {};
#pragma unroll
    for (int j = 0; j < K; j++) {
        if (j <= K - D)
            asm volatile("cp.async.wait_group %0;" ::"n"(D - 1) : "memory");
        else if (j == K - 3)
            asm volatile("cp.async.wait_group 2;" ::: "memory");
        else if (j == K - 2)
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (Lead && j + D < K)
            stage(j + D);
        int k = h;

        auto &a = ((W34*)sm[j % P])[g * 8 + h], &b = ((W34*)sm[j % P])[(g + 8) * 8 + h];
        auto xx = [&](int t) -> const X36& {
            if constexpr (T == 8 && AB)
                return ((const X36*)(sx[0] + t * 2320))[j * 8 + k];
            else
                return ((const X36*)(sx[j % P] + t * 304))[k];
        };
        auto& v = xx(g % T);
        int d0, d1, d2, d3;
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{0,0,0,0};"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(pair16(a.q + 2 * u)), "r"(pair16(b.q + 2 * u)), "r"(pair16(a.q + 2 * u + 8)),
              "r"(pair16(b.q + 2 * u + 8)), "r"(v.q[u]), "r"(v.q[u + 4]));
        float f0 = __low2float(xx(2 * u % T).ds), f1 = __low2float(xx((2 * u + 1) % T).ds);
        s[0] = fmaf(float(a.d) * f0, float(d0), s[0]);
        s[1] = fmaf(float(a.d) * f1, float(d1), s[1]);
        s[2] = fmaf(float(b.d) * f0, float(d2), s[2]);
        s[3] = fmaf(float(b.d) * f1, float(d3), s[3]);
        if (!Lead && j + P < K) {
            __syncthreads();
            stage(j + P);
        }
    }
    __syncthreads();
    float* r = (float*)sm;
#pragma unroll
    for (int j = 0; j < 4; j++)
        r[h * 128 + (2 * u + j % 2) * 16 + g + j / 2 * 8] = s[j];
    __syncthreads();
    if (i < T * 16) {
        float v = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            v += r[i + 128 * j];
        y[i / 16 * n + row + i % 16] = v;
    }
#endif
}

} // namespace gdn_pair_sm86

bool gdn_pair_supported() {
    int dev, major, minor;
    cudaFuncAttributes attr{};
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || major != 8 ||
        minor != 6)
        return false;
    if (cudaFuncGetAttributes(&attr, gdn_pair_sm86::pair_tc<4, 4, true, 8, true>) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attr.binaryVersion >= 80 && attr.ptxVersion >= 80;
}
void gdn_pair_proj(const void* wqkv, const void* wg, const void* xq, float* qkv, float* z, int n, GdnPairGates ab,
                   void* stream) {
    using namespace gdn_pair_sm86;
    auto st = static_cast<cudaStream_t>(stream);
    auto w = static_cast<const W34*>(wqkv), w2 = static_cast<const W34*>(wg);
    auto x = static_cast<const X36*>(xq);
    switch (n) {
    case 1:
        pair_dp<1, 2><<<6160, 128, 0, st>>>(w, w2, x, qkv, z, ab);
        break;
    case 2:
        pair_dp<2, 2><<<6160, 128, 0, st>>>(w, w2, x, qkv, z, ab);
        break;
    case 3:
        pair_dp<3, 2><<<6160, 128, 0, st>>>(w, w2, x, qkv, z, ab);
        break;
    case 4:
        pair_tc<4, 4, true, 8, true><<<520, 256, 0, st>>>(w, w2, x, qkv, z, ab);
        break;
    case 8:
        pair_tc<8, 2, true, 8, false><<<776, 256, 0, st>>>(w, w2, x, qkv, z, ab);
        break;
    }
    check("gdn_pair_proj");
}
void gdn_pair_z4(const void* w, const void* xq, float* z, void* stream) {
    using namespace gdn_pair_sm86;
    pair_tc<4, 4, false, 8, true><<<256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const W34*>(w), nullptr, static_cast<const X36*>(xq), z, nullptr, {});
    check("gdn_pair_z4");
}

void gdn_pair_out(const void* weight, const void* xq, float* y, int n, void* stream) {
    using namespace gdn_pair_sm86;
    auto st = static_cast<cudaStream_t>(stream);
    auto w = static_cast<const W34*>(weight);
    auto x = static_cast<const X36*>(xq);
    switch (n) {
    case 1:
        pair_dp<1, 1, true><<<2048, 128, 0, st>>>(w, nullptr, x, y, nullptr, {});
        break;
    case 2:
        pair_dp<2, 1, true><<<2048, 128, 0, st>>>(w, nullptr, x, y, nullptr, {});
        break;
    case 3:
        pair_tc<3, 3, false, 16, true><<<128, 256, 0, st>>>(w, nullptr, x, y, nullptr, {});
        break;
    case 4:
        pair_tc<4, 3, false, 16, true><<<128, 256, 0, st>>>(w, nullptr, x, y, nullptr, {});
        break;
    case 8:
        pair_tc<8, 4, false, 16, true><<<128, 256, 0, st>>>(w, nullptr, x, y, nullptr, {});
        break;
    }
    check("gdn_pair_out");
}
