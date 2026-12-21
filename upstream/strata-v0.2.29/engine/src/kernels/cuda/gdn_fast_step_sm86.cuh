// Eight columns per warp, four lanes per column. Preserve the four partial sums' order.
// A four-float pad separates the four 32-row groups in shared memory.
namespace faststep {
template <int T, int W, bool Fused>
__global__ void advance(float* state, float* hb, const float* gate, const float* beta, float* y, const float* z,
                        const float* gam, GdnQ81* dst, const float* hist, const float* qkv, const float* wt) {
    constexpr bool NOR = W == 16;
    constexpr int R = 36;
    __shared__ float kk[T][4 * R], qq[T][4 * R], oc[T][W * 8];
    int i = threadIdx.x, l = i % 32, w = i / 32, r = l / 8, h = blockIdx.x / (16 / W),
        c = blockIdx.x % (16 / W) * W * 8 + w * 8 + l % 8;
    float* p = state + r * 32 * 4096 + h * 128 + c;
    float s[32], g[T], v[T], b[T];
#pragma unroll
    for (int j = 0; j < 32; j++)
        s[j] = p[j * 4096];
    if constexpr (Fused) {
        // Q and K are shared across two value heads. Only the first head writes hb for commit.
        __shared__ float part[2][T][4], vv[T][128];
        int group = i / 128, local = i % 128;
        if (group < 3) {
            int chan = group == 2 ? 4096 + h * 128 + local : group * 2048 + (h % 16) * 128 + local;
            float p0 = hist[3 * chan], p1 = hist[3 * chan + 1], p2 = hist[3 * chan + 2];
            float4 f = ((const float4*)wt)[chan];
#pragma unroll
            for (int t = 0; t < T; t++) {
                float x = qkv[t * 8192 + chan], a = p0 * f.x + p1 * f.y + p2 * f.z + x * f.w;
                p0 = p1;
                p1 = p2;
                p2 = x;
                float u = a / (1.f + __expf(-a));
                if (group == 2) {
                    vv[t][local] = u;
                    hb[t * 8192 + chan] = u;
                } else {
                    (group ? kk : qq)[t][local / 32 * R + local % 32] = u;
                    float d = u * u;
#pragma unroll
                    for (int j = 16; j; j /= 2)
                        d += __shfl_xor_sync(~0u, d, j);
                    if (!l)
                        part[group][t][local / 32] = d;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; t++) {
            if (group < 2) {
                float* pp = part[group][t];
                int k = local / 32 * R + local % 32;
                float u = (group ? kk : qq)[t][k] * rsqrtf(pp[0] + pp[1] + pp[2] + pp[3] + 1e-6f);
                (group ? kk : qq)[t][k] = u;
                if (h < 16)
                    hb[t * 8192 + group * 2048 + h * 128 + local] = u;
            }
            g[t] = __expf(gate[t * 32 + h]);
            b[t] = beta[t * 32 + h];
            v[t] = vv[t][c];
        }
        __syncthreads();
    } else {
#pragma unroll
        for (int t = 0; t < T; t++) {
            if (w == t % W) {
                auto a = hb + t * 8192 + h % 16 * 128 + 4 * l;
                ((float4*)kk[t])[l + r] = *(const float4*)(a + 2048);
                ((float4*)qq[t])[l + r] = *(const float4*)a;
            }
            g[t] = __expf(gate[t * 32 + h]);
            b[t] = beta[t * 32 + h];
            v[t] = hb[t * 8192 + 4096 + h * 128 + c];
        }
        if constexpr (W == 1)
            __syncwarp();
        else
            __syncthreads();
    }
    auto sum = [&](float x) {
        return __shfl_sync(~0u, x, l % 8) + __shfl_sync(~0u, x, l % 8 + 8) + __shfl_sync(~0u, x, l % 8 + 16) +
               __shfl_sync(~0u, x, l % 8 + 24);
    };
#pragma unroll
    for (int t = 0; t < T; t++) {
        float k = 0, o = 0;
#pragma unroll
        for (int j = 0; j < 32; j++)
            k = fmaf(s[j], kk[t][R * r + j], k);
        float d = (v[t] - g[t] * sum(k)) * b[t];
#pragma unroll
        for (int j = 0; j < 32; j++) {
            s[j] = fmaf(s[j], g[t], kk[t][R * r + j] * d);
            o = fmaf(s[j], qq[t][R * r + j], o);
        }
        float a = sum(o) * rsqrtf(128.f);
        if (!r) {
            if constexpr (NOR)
                oc[t][c] = a;
            else
                y[t * 4096 + h * 128 + c] = a;
        }
    }
    if constexpr (T == 1) {
#pragma unroll
        for (int j = 0; j < 32; j++)
            p[j * 4096] = s[j];
    }
    if constexpr (NOR) {
        __shared__ float sums[T][4];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < T; j += 4) {
            int t = j + i / 128, col = i % 128, idx = t * 4096 + h * 128 + col;
            float u = t < T ? oc[t][col] : 0, a = u * u;
#pragma unroll
            for (int d = 16; d; d >>= 1)
                a += __shfl_xor_sync(~0u, a, d);
            if (!l && t < T)
                sums[t][col / 32] = a;
            __syncthreads();
            if (t < T) {
                auto m = sums[t];
                float f = rsqrtf((m[0] + m[1] + m[2] + m[3]) / 128.f + 1e-6f);
                float q = u * f * gam[col] * (1.f / (1.f + __expf(-z[idx])));
                y[idx] = q;
                if (dst)
                    gdn_q8_1_store(dst, idx, q);
            }
        }
    }
}
__global__ void output_norm(float* y, const float* z, const float* gamma, GdnQ81* dst) {
    const int i = threadIdx.x, ix = blockIdx.x * 128 + i;
    float u = y[ix], r = u * u;
#pragma unroll
    for (int j = 16; j; j >>= 1)
        r += __shfl_xor_sync(~0u, r, j);
    __shared__ float w[4];
    if (!(i % 32))
        w[i / 32] = r;
    __syncthreads();
    float f = rsqrtf((w[0] + w[1] + w[2] + w[3]) / 128.f + 1e-6f);
    float a = u * f * gamma[i] * (1.f / (1.f + __expf(-z[ix])));
    y[ix] = a;
    if (dst)
        gdn_q8_1_store(dst, ix, a);
}

} // namespace faststep
void gdn_fast_step(float* state, float* hb, const float* gate, const float* beta, float* y, const float* z,
                   const float* gamma, void* out, int n, void* stream, const float* hist, const float* qkv,
                   const float* wt) {
    auto dst = static_cast<GdnQ81*>(out);
    auto st = static_cast<cudaStream_t>(stream);
    switch (n) {
    case 1:
        faststep::advance<1, 16, false><<<32, 512, 0, st>>>(state, hb, gate, beta, y, z, gamma, dst, hist, qkv, wt);
        break;
    case 2:
        faststep::advance<2, 16, true><<<32, 512, 0, st>>>(state, hb, gate, beta, y, z, gamma, dst, hist, qkv, wt);
        break;
    case 3:
        faststep::advance<3, 16, true><<<32, 512, 0, st>>>(state, hb, gate, beta, y, z, gamma, dst, hist, qkv, wt);
        break;
    case 4:
        faststep::advance<4, 16, false><<<32, 512, 0, st>>>(state, hb, gate, beta, y, z, gamma, dst, hist, qkv, wt);
        break;
    case 8:
        faststep::advance<8, 4, false><<<128, 128, 0, st>>>(state, hb, gate, beta, y, z, gamma, dst, hist, qkv, wt);
        break;
    }
    if (n == 8)
        faststep::output_norm<<<256, 128, 0, st>>>(y, z, gamma, dst);
    check("gdn_fast_step");
}
