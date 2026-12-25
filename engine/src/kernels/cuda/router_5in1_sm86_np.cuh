// =============================================================================
// router_5in1_sm86.cuh — Issue#14 任务2: 独立 5 合 1 融合核 (sm_86, 单启动)
//
//   融合内容 (替代生产 2-launch 链: up4 router_gemv_and_plan + doorbell_publish_res):
//     Phase 1  router CTA (0..256/R_TILE-1): v2.1 Split-T BF16 GEMV (K=2048 单 tile,
//              SMEM-first 二叉树 FADD + 5-SHFL 规约) 写 logits_[t*256+row];
//              gate CTA (blockIdx==kRouterCtas, 当 HAS_GATE||DO_DOORBELL 时存在):
//                - HAS_GATE:    v2.1 TwoSum 精确门 (sh_g_) — 逐比特同封箱 v2.1;
//                - DO_DOORBELL: 搭载式 X->m_x_ float4 拷贝 (gate 的 X 载入已覆盖全部
//                  T*2048 floats,  store 与 TwoSum FMA 流水重叠, 零额外载入);
//                  HAS_GATE=false 时退化为全线程 float4 独立拷贝循环。
//     到达屏障 router CTA: logits 写 + __syncthreads() 后
//              atom.acq_rel.gpu.global.add.u32(ctr_,1);
//              gate CTA:    Y_gate/m_x_ 写 + __syncthreads() 后先 __threadfence_system()
//              再同一 atomic (系统作用域推送 PCIe 写)。
//     Phase 2  仅 last CTA (atomic 返回 grid-1): atomicExch(ctr_,0) 自复位 +
//              __threadfence() -> warp<T 跑 up4 topk_256x8_warp_cg (__ldcg 读 256
//              logits, 写 ids_/w_, 搭载写 host-mapped m_ids_) -> up4 resident plan
//              (union 复用 Phase 1 SMEM, 0 新增 SMEM; NT==1 warp 路径 / NT>=2
//              SMEM 桶路径, pl_ 布局与 up4 逐字节一致) ->
//              DO_DOORBELL: __syncthreads() + __threadfence_system() + tid==0 递增
//              *(volatile uint32_t*)m_seq_ (+ 可选 fence_after)。
//
//   Phase 1 逐比特锚定封箱 v2_1_fused_router_sm86.cuh (只读参照, 未修改):
//     - 每 (row,token) 的 GEMV 规约树 (8 warp k-切片 -> SMEM 二叉树 -> 5-SHFL)
//       与 gate 的每 token TwoSum 树 (32-lane shfl -> 8 partial -> 顺序 merge)
//       均与 (T_GRP,NUM_GROUPS) 分组无关 => 本核可选任意分组而 logits/sh_g_
//       逐比特不变; 默认沿用 v2.1 dispatch 配置 (见 r5_dispatch)。
//     - 缓存提示同 v2.1: T=1 => W no_allocate / X evict_last; T>=2 => W
//       evict_last / X no_allocate。
//
//   Phase 2 逐字节锚定 upstream_extract_body.cuh (up4 机械切片, 源 sha256
//     57f1f926...): topk_256x8_warp_cg 原样; resident plan 原样 (NT==1 / NT>=2),
//     仅做 5-in-1 必需的重排: (a) 全部线程命中 plan 内 __syncthreads (块可达
//     1024 线程); (b) plan-miss 不再 return 而是落入门铃段 (与 2-launch 参考链
//     的 doorbell 恒执行语义一致)。
//
//   内存序论证 (门铃): gate CTA 的 m_x_ PCIe 写 -> __syncthreads (CTA 内 hb) ->
//     全线程 __threadfence_system (系统作用域) -> thread0 release atomic;
//     last CTA acquire 同一 atomic (hb 链传递) -> 自身 __threadfence_system ->
//     m_seq_ 递增。CPU 观察者在看到新 seq 时, m_x_/m_ids_ 已被系统作用域定序。
//     与生产 doorbell_publish_res 的单 CTA fence 模式同级 (多 CTA 链依赖
//     atomic 传递, 为设备侧门铃的标准模式)。
//
//   语义差异 (相对 doorbell_publish_res, 已记录): 参考链的 X->m_x_ 拷贝是
//     条件性的 (全命中时跳过); 本核 Phase 1 无条件拷贝 (ids 在 Phase 2 才可得,
//     无法提前判定全命中)。全命中时本核 m_x_==X (额外写), 参考链 m_x_ 不变。
//
//   硬约束: N_router=256, K=2048 (hidden), top-8, NT=T∈1..8;
//     R_TILE∈{1,4} 且 R_TILE=1 仅 NT=1 (T=1 几何 A/B: grid 65 vs 257)。
//     ctr_ 必须零初始化常驻 (核内自复位); res_/cache_base/slot_off/blob 同 up4。
// =============================================================================
#ifndef ROUTER_5IN1_SM86_NP_CUH
#define ROUTER_5IN1_SM86_NP_CUH

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>
#include <atomic>

namespace router_5in1_sm86_np {

// -----------------------------------------------------------------------------
// 缓存提示载入 (语义同封箱 v2.1 ldg_w_u2 / ldg_x_f4, 改名防 ODR)
// -----------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define R5_HAS_PTX_L1_HINTS 1
#else
#define R5_HAS_PTX_L1_HINTS 0
#endif

template <bool L1_EVICT_LAST>
__device__ __forceinline__ uint2 r5_ldg_w_u2(const __nv_bfloat16* ptr) {
    uint2 v;
#if R5_HAS_PTX_L1_HINTS
    if constexpr (L1_EVICT_LAST) {
        asm("ld.global.nc.L1::evict_last.v2.u32 {%0, %1}, [%2];"
            : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    } else {
        asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
            : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    }
#else
    if constexpr (L1_EVICT_LAST) {
        asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    } else {
        asm("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    }
#endif
    return v;
}

template <bool L1_EVICT_LAST>
__device__ __forceinline__ float4 r5_ldg_x_f4(const float* ptr) {
    float4 v;
#if R5_HAS_PTX_L1_HINTS
    if constexpr (L1_EVICT_LAST) {
        asm("ld.global.nc.L1::evict_last.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    } else {
        asm("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    }
#else
    if constexpr (L1_EVICT_LAST) {
        asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    } else {
        asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    }
#endif
    return v;
}

// -----------------------------------------------------------------------------
// v2.1 零 XU BF16x4->FP32 展开 + T_GRP 路权重复用乘加 (语义逐比特同封箱)
// -----------------------------------------------------------------------------
template <int T_GRP, bool INIT_ZERO>
__device__ __forceinline__ void r5_fma_bf16x4(
    uint2 w, const float4 (&x)[T_GRP], float (&acc)[T_GRP]) {
    {
        const float w0 = __uint_as_float(w.x << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        #pragma unroll
        for (int tt = 0; tt < T_GRP; ++tt) {
            if constexpr (INIT_ZERO) {
                acc[tt] = __fmaf_rn(w1, x[tt].y, __fmul_rn(w0, x[tt].x));
            } else {
                acc[tt] = __fmaf_rn(w1, x[tt].y, __fmaf_rn(w0, x[tt].x, acc[tt]));
            }
        }
    }
    {
        const float w2 = __uint_as_float(w.y << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        #pragma unroll
        for (int tt = 0; tt < T_GRP; ++tt) {
            acc[tt] = __fmaf_rn(w3, x[tt].w, __fmaf_rn(w2, x[tt].z, acc[tt]));
        }
    }
}

// -----------------------------------------------------------------------------
// v2.1 TwoSum 补偿累加原语 (gate 专用; 全 IEEE-754 RN 内建, 逐比特同封箱)
// -----------------------------------------------------------------------------
struct Pair { float hi, lo; };

__device__ __forceinline__ void r5_merge_pair(Pair& a, float hi, float lo) {
    const float s = __fadd_rn(a.hi, hi);
    const float z = __fadd_rn(s, -a.hi);
    const float e = __fadd_rn(__fadd_rn(a.hi, -__fadd_rn(s, -z)), __fadd_rn(hi, -z));
    a.hi = s;
    a.lo = __fadd_rn(a.lo, __fadd_rn(e, lo));
}

__device__ __forceinline__ void r5_add_product(Pair& a, float w, float x) {
    const float p = __fmul_rn(w, x);
    r5_merge_pair(a, p, __fmaf_rn(w, x, -p));
}

template <int T_GRP>
__device__ __forceinline__ void r5_gate_fma(
    uint2 w, const float4 (&x)[T_GRP], Pair (&acc)[T_GRP]) {
    const float w0 = __uint_as_float(w.x << 16);
    const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
    const float w2 = __uint_as_float(w.y << 16);
    const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
    #pragma unroll
    for (int tt = 0; tt < T_GRP; ++tt) {
        r5_add_product(acc[tt], w0, x[tt].x);
        r5_add_product(acc[tt], w1, x[tt].y);
        r5_add_product(acc[tt], w2, x[tt].z);
        r5_add_product(acc[tt], w3, x[tt].w);
    }
}

// -----------------------------------------------------------------------------
// 组内命名屏障 + 固定序 warp 规约 (语义同封箱)
// -----------------------------------------------------------------------------
template <int NUM_GROUPS>
__device__ __forceinline__ void r5_bar_sync_group(int g) {
    if constexpr (NUM_GROUPS == 1) {
        __syncthreads();
    } else {
        // 命名屏障用 ID g+1 (1..NUM_GROUPS), 把 barrier 0 留给 __syncthreads:
        // 5in1 在 Phase 1 之后引入整块 __syncthreads (到达屏障/Phase 2/门铃),
        // 若 group 0 仍用 barrier 0, 其落队线程会使 barrier 0 计数与 __syncthreads
        // 实例交叠 (同一硬件 barrier, 期望计数 256 vs BLOCK)。ID 平移不参与任何
        // 计算 => 规约树/门树逐比特不变 (封箱 v2.1 从不调 __syncthreads, 无此问题)。
        asm volatile("bar.sync %0, 256;" :: "r"(g + 1) : "memory");
    }
}

__device__ __forceinline__ float r5_warp_reduce_sum_det(float val) {
    val = __fadd_rn(val, __shfl_down_sync(0xFFFFFFFFu, val, 16));
    val = __fadd_rn(val, __shfl_down_sync(0xFFFFFFFFu, val, 8));
    val = __fadd_rn(val, __shfl_down_sync(0xFFFFFFFFu, val, 4));
    val = __fadd_rn(val, __shfl_down_sync(0xFFFFFFFFu, val, 2));
    val = __fadd_rn(val, __shfl_down_sync(0xFFFFFFFFu, val, 1));
    return val;
}

// -----------------------------------------------------------------------------
// up4 Phase-2 helpers (语义逐字节同 upstream_extract_body.cuh, 改名防 ODR)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float r5_f32_from_bf16(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ float r5_warp_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask, 32);
    return v;
}

__device__ __forceinline__ float r5_fast_ftz(float v) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(v), "f"(0.0f));
    return r;
#else
    return (fabsf(v) < 1.175494351e-38f) ? 0.0f : v;
#endif
}

__device__ __forceinline__ float r5_fast_sub_ftz(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return r5_fast_ftz(a - b);
#endif
}

__device__ __forceinline__ float r5_fast_div_ftz(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

// up4 topk_256x8_warp_cg 原样 (FAST_MATH=false 实例化 = 生产 IEEE expf/div 路径)
template <bool FAST_MATH>
__device__ __forceinline__ int32_t r5_topk_256x8_warp_cg(const float* __restrict__ logits,
                                                         int32_t* __restrict__ ids,
                                                         float* __restrict__ weights,
                                                         int lane) {
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = __ldcg(logits + lane + i * 32);
        values[i] = __isnanf(v) ? -3.402823466e+38f : (FAST_MATH ? r5_fast_ftz(v) : v);
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8)
        ? (FAST_MATH ? __expf(r5_fast_sub_ftz(sel_logit, top0_logit)) : expf(sel_logit - top0_logit))
        : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = FAST_MATH ? r5_fast_div_ftz(w_raw, selected_sum) : (w_raw / selected_sum);
    }
    return sel_eid;
}

// -----------------------------------------------------------------------------
// 到达屏障原子 (任务规格: atom.acq_rel.gpu.global.add.u32)
// -----------------------------------------------------------------------------
__device__ __forceinline__ unsigned r5_atom_acq_rel_add_u32(uint32_t* p, unsigned v) {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

// host-mapped float4 存储 (m_x_; 编译为 st.global.v4.f32, PCIe 写)
__device__ __forceinline__ void r5_st_x_f4(float* ptr, float4 v) {
    *reinterpret_cast<float4*>(ptr) = v;
}

// -----------------------------------------------------------------------------
// plan SMEM (同 up4 PlanSmem; s_err 在 plan 初始化前复用为 is_last 广播槽)
// -----------------------------------------------------------------------------
struct PlanSmem {
    int32_t  s_ids[64];
    int32_t  s_first[256];
    uint32_t s_mask[64][2];
    int32_t  s_grp_start[64];
    int32_t  s_w0_tot;
    int32_t  s_err;
};

// -----------------------------------------------------------------------------
// 派生配置
// -----------------------------------------------------------------------------
template <int NT> struct R5Cfg {
    // v2.1 dispatch 分组 (T=1:(1,1) T=2:(1,2) T=3:(1,3) T=4:(1,4)
    //              T=5,6:(2,3) T=7,8:(2,4)); 规约树与分组无关 => 逐比特不变
    static constexpr int T_GRP      = (NT <= 4) ? 1 : 2;
    static constexpr int NUM_GROUPS = (NT <= 4) ? NT : ((NT <= 6) ? 3 : 4);
    static constexpr bool T_FULL    = (NUM_GROUPS * T_GRP == NT);
    static constexpr int BLOCK      = NUM_GROUPS * 256;
    static constexpr bool W_L1      = (NT > 1);   // v2.1: T=1 no_allocate, T>=2 evict_last
    static constexpr bool X_L1      = (NT == 1);  // v2.1: T=1 evict_last,  T>=2 no_allocate
};

// -----------------------------------------------------------------------------
// 核心: router_5in1_sm86_kernel
//   grid = 256/R_TILE + (HAS_GATE||DO_DOORBELL ? 1 : 0)
//   block = R5Cfg<NT>::BLOCK
// -----------------------------------------------------------------------------
template <int NT, int R_TILE, bool DO_DOORBELL, bool HAS_GATE, bool DO_PLAN = true>
__global__ void __launch_bounds__(R5Cfg<NT>::BLOCK, 1)
router_5in1_sm86_kernel(
    const __nv_bfloat16* __restrict__ W_router,   // 256 x 2048 BF16
    const __nv_bfloat16* __restrict__ W_gate,     // 2048 BF16 (HAS_GATE=false 时 nullptr)
    const float*         __restrict__ X,          // NT x 2048 FP32
    float*               __restrict__ logits,     // NT x 256 FP32 (out)
    float*               __restrict__ sh_g,       // NT FP32 (out; !HAS_GATE 时 nullptr)
    int32_t*             __restrict__ ids,        // NT x 8 (out)
    float*               __restrict__ weights,    // NT x 8 (out)
    const int32_t*       __restrict__ res,        // 256 常驻表
    const uint8_t*       __restrict__ cache_base,
    const unsigned long long* slot_off,
    long long blob,
    int32_t*             __restrict__ pl,         // plan (out; 布局同 up4)
    long long capx,
    volatile uint32_t*   plan_err,
    uint32_t*            __restrict__ ctr,        // 常驻零初始, 核内自复位
    float*               __restrict__ m_x,        // host-mapped NT x 2048 (DO_DOORBELL)
    int32_t*             __restrict__ m_ids,      // host-mapped NT x 8  (DO_DOORBELL)
    uint32_t*            __restrict__ m_seq,      // host-mapped 1        (DO_DOORBELL)
    int fence_after)
{
    static_assert(NT >= 1 && NT <= 8, "router_5in1: NT in 1..8");
    static_assert(R_TILE == 1 || R_TILE == 4, "router_5in1: R_TILE in {1,4}");
    static_assert(R_TILE == 4 || NT == 1, "router_5in1: R_TILE=1 仅 NT=1 (几何 A/B)");

    constexpr int T_GRP      = R5Cfg<NT>::T_GRP;
    constexpr int NUM_GROUPS = R5Cfg<NT>::NUM_GROUPS;
    constexpr bool T_FULL    = R5Cfg<NT>::T_FULL;
    constexpr int BLOCK      = R5Cfg<NT>::BLOCK;
    constexpr bool W_L1      = R5Cfg<NT>::W_L1;
    constexpr bool X_L1      = R5Cfg<NT>::X_L1;
    constexpr int kRouterCtas = 256 / R_TILE;
    constexpr int kTopK      = 8;

    union PhaseSmem {
        float v21[NUM_GROUPS][R_TILE][T_GRP][8][32];
        PlanSmem plan;
    };
    __shared__ PhaseSmem smem;

    const int tid     = threadIdx.x;
    const int g       = (NUM_GROUPS == 1) ? 0 : (tid >> 8);
    const int grp_tid = tid & 255;
    const int lw      = grp_tid >> 5;      // 0..7 (组内 warp)
    const int warp    = tid >> 5;          // 0..BLOCK/32-1
    const int lane    = tid & 31;
    const bool is_gate = (blockIdx.x == kRouterCtas);

    // =====================================================================
    // Phase 1 — v2.1 Split-T router GEMV / TwoSum gate / 搭载式 X->m_x_
    // =====================================================================
    {
        if (is_gate) {
            // ---------------- gate CTA ----------------
            if constexpr (HAS_GATE) {
                const int t_base = g * T_GRP;
                Pair acc[T_GRP];
                #pragma unroll
                for (int tt = 0; tt < T_GRP; ++tt) { acc[tt].hi = 0.0f; acc[tt].lo = 0.0f; }

                const int k_a = lw * 256 + lane * 4;   // 2 个 128-elem 切片覆盖 2048
                #pragma unroll
                for (int sl = 0; sl < 2; ++sl) {
                    const int kk = k_a + sl * 128;
                    const uint2 w = r5_ldg_w_u2<W_L1>(W_gate + kk);
                    float4 xa[T_GRP];
                    #pragma unroll
                    for (int tt = 0; tt < T_GRP; ++tt) {
                        const int t = t_base + tt;
                        if (T_FULL || t < NT) {
                            xa[tt] = r5_ldg_x_f4<X_L1>(X + static_cast<size_t>(t) * 2048 + kk);
                            if constexpr (DO_DOORBELL) {
                                // 搭载拷贝: gate 已载入的 X float4 直接写 m_x_ (PCIe),
                                // store 为 posted write, 与 TwoSum FMA 流水重叠
                                r5_st_x_f4(m_x + static_cast<size_t>(t) * 2048 + kk, xa[tt]);
                            }
                        } else {
                            xa[tt] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                    r5_gate_fma<T_GRP>(w, xa, acc);
                }

                // warp 内 TwoSum 树 (全 lane 双 shuffle, 仅 lane<d merge)
                float* const smem_flat = &smem.v21[0][0][0][0][0];
                #pragma unroll
                for (int tt = 0; tt < T_GRP; ++tt) {
                    Pair a = acc[tt];
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) {
                        const float hi = __shfl_down_sync(0xFFFFFFFFu, a.hi, d);
                        const float lo = __shfl_down_sync(0xFFFFFFFFu, a.lo, d);
                        if (lane < d) r5_merge_pair(a, hi, lo);
                    }
                    if (lane == 0) {
                        float* const slot = smem_flat + ((g * T_GRP + tt) * 8 + lw) * 2;
                        slot[0] = a.hi;
                        slot[1] = a.lo;
                    }
                }

                r5_bar_sync_group<NUM_GROUPS>(g);

                // 每 token: warp lw==tt 按 warp 序 merge 8 partial, lane0 写最终值
                if (lw < T_GRP) {
                    const int tt = lw;
                    const int t = t_base + tt;
                    if (T_FULL || t < NT) {
                        Pair a;
                        const float* const slot0 = smem_flat + ((g * T_GRP + tt) * 8) * 2;
                        a.hi = slot0[0];
                        a.lo = slot0[1];
                        #pragma unroll
                        for (int j = 1; j < 8; ++j) {
                            const float* const sj = smem_flat + ((g * T_GRP + tt) * 8 + j) * 2;
                            r5_merge_pair(a, sj[0], sj[1]);
                        }
                        if (lane == 0) sh_g[t] = __fadd_rn(a.hi, a.lo);
                    }
                }
            } else if constexpr (DO_DOORBELL) {
                // 无 gate 权重: 全线程 float4 独立拷贝 X -> m_x_ (T*2048 floats)
                const int n4 = NT * (2048 / 4);
                const float4* x4  = reinterpret_cast<const float4*>(X);
                float4*       mx4 = reinterpret_cast<float4*>(m_x);
                for (int i = tid; i < n4; i += BLOCK) mx4[i] = x4[i];
            }
        } else {
            // ---------------- router CTA: v2.1 Split-T GEMV (K=2048 单 tile 满 tile) --
            // N_router=256 被 R_TILE∈{1,4} 整除 => rows_left 恒 >= R_TILE (无尾 tile)
            const int row_base = static_cast<int>(blockIdx.x) * R_TILE;
            const int k_a = lw * 256 + lane * 4;

            uint2  wa[R_TILE], wb[R_TILE];
            float4 xa[T_GRP],  xb[T_GRP];

            // 先发 W (DRAM 关键路径), 再发 X (并行飞回) — 同 v2.1
            #pragma unroll
            for (int r = 0; r < R_TILE; ++r) {
                const __nv_bfloat16* wp =
                    W_router + static_cast<size_t>(row_base + r) * 2048 + k_a;
                wa[r] = r5_ldg_w_u2<W_L1>(wp);
                wb[r] = r5_ldg_w_u2<W_L1>(wp + 128);
            }
            #pragma unroll
            for (int tt = 0; tt < T_GRP; ++tt) {
                const int t = g * T_GRP + tt;
                if (T_FULL || t < NT) {
                    const float* xp = X + static_cast<size_t>(t) * 2048 + k_a;
                    xa[tt] = r5_ldg_x_f4<X_L1>(xp);
                    xb[tt] = r5_ldg_x_f4<X_L1>(xp + 128);
                } else {
                    xa[tt] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    xb[tt] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }

            float acc[R_TILE][T_GRP];
            #pragma unroll
            for (int r = 0; r < R_TILE; ++r) {
                r5_fma_bf16x4<T_GRP, true>(wa[r], xa, acc[r]);
            }
            #pragma unroll
            for (int r = 0; r < R_TILE; ++r) {
                r5_fma_bf16x4<T_GRP, false>(wb[r], xb, acc[r]);
            }
            #pragma unroll
            for (int r = 0; r < R_TILE; ++r) {
                #pragma unroll
                for (int tt = 0; tt < T_GRP; ++tt) {
                    smem.v21[g][r][tt][lw][lane] = acc[r][tt];
                }
            }

            r5_bar_sync_group<NUM_GROUPS>(g);

            // SMEM-first 二叉树 FADD + 单次 5-SHFL 规约 (同 v2.1)
            if (lw < R_TILE * T_GRP) {
                const int r_out  = lw / T_GRP;
                const int tt_out = lw % T_GRP;
                const int t_out  = g * T_GRP + tt_out;
                if (T_FULL || t_out < NT) {
                    const float s0 = __fadd_rn(smem.v21[g][r_out][tt_out][0][lane],
                                               smem.v21[g][r_out][tt_out][1][lane]);
                    const float s1 = __fadd_rn(smem.v21[g][r_out][tt_out][2][lane],
                                               smem.v21[g][r_out][tt_out][3][lane]);
                    const float s2 = __fadd_rn(smem.v21[g][r_out][tt_out][4][lane],
                                               smem.v21[g][r_out][tt_out][5][lane]);
                    const float s3 = __fadd_rn(smem.v21[g][r_out][tt_out][6][lane],
                                               smem.v21[g][r_out][tt_out][7][lane]);
                    float s = r5_warp_reduce_sum_det(__fadd_rn(__fadd_rn(s0, s1),
                                                               __fadd_rn(s2, s3)));
                    if (lane == 0) {
                        logits[static_cast<size_t>(t_out) * 256 + row_base + r_out] = s;
                    }
                }
            }
        }
    }

    // =====================================================================
    // 到达屏障: Phase 1 全部写 -> (gate: 系统作用域 fence) -> acq_rel atomic
    // =====================================================================
    __syncthreads();
    if (is_gate) __threadfence_system();
    if (tid == 0) {
        const unsigned old = r5_atom_acq_rel_add_u32(ctr, 1u);
        smem.plan.s_err = (old == static_cast<unsigned>(gridDim.x - 1u)) ? 1 : 0;
    }
    __syncthreads();
    const bool is_last = (smem.plan.s_err != 0);
    // 再一屏障: 保证所有线程已读完 is_last 槽 (s_err), Phase 2 才可复用该 SMEM
    __syncthreads();
    if (!is_last) return;

    // =====================================================================
    // Phase 2 (仅 last CTA): ctr 自复位 -> topk(+m_ids) -> plan -> 门铃
    // =====================================================================
    if (tid == 0) { atomicExch(ctr, 0u); }
    __threadfence();

    // ---- topk: warp < NT (__ldcg 读 256 logits; 写 ids/w; 搭载 m_ids/s_ids) ----
    int32_t my_sel = -1;
    if (warp < NT) {
        my_sel = r5_topk_256x8_warp_cg<false>(
            logits + static_cast<size_t>(warp) * 256,
            ids   + static_cast<size_t>(warp) * kTopK,
            weights + static_cast<size_t>(warp) * kTopK, lane);
        if constexpr (DO_DOORBELL) {
            if (lane < kTopK) m_ids[static_cast<size_t>(warp) * kTopK + lane] = my_sel;
        }
        if constexpr (DO_PLAN && NT >= 2) {
            if (lane < kTopK) smem.plan.s_ids[warp * kTopK + lane] = my_sel;
        }
    }

    if constexpr (DO_PLAN) {
        // ---- plan 指针布局 (同 up4) ----
        int32_t* counts = pl;
        int32_t* start  = pl + 4;
        int32_t* dst    = start + capx + 1;
        int32_t* tok    = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
        int32_t* start2  = pl + ptr_off + 4 * capx;

        if constexpr (NT == 1) {
            // ---- up4 NT==1 plan (warp 0; 无 SMEM 屏障) ----
            if (warp == 0) {
                const int32_t slot = (lane < kTopK && my_sel >= 0 && my_sel < 256)
                                       ? res[my_sel] : -1;
                if (__any_sync(0xffffffffu, lane < kTopK && slot < 0)) {
                    if (lane == 0) {
                        pl[0] = 0; pl[1] = 0; pl[2] = 0;
                        if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
                    }
                } else {
                    if (lane < kTopK) {
                        ptr[lane] = (unsigned long long)(cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                        start[lane] = lane;
                        dst[lane]   = lane;
                        tok[lane]   = 0;
                    }
                    if (lane == 0) {
                        start[8]  = 8;
                        start2[0] = 8;
                        counts[0] = 8;
                        counts[1] = 8;
                        counts[2] = 0;
                    }
                }
            }
            // warp 1..7 直接落入下方门铃段 (NT==1 plan 无屏障, 无发散风险)
        } else {
            // ---- up4 NT>=2 resident plan (SMEM 桶; 全线程命中屏障, 工作限 tid<256/tid<n) ----
            int32_t eid = -1;
            int32_t slot = -1;
            int32_t f = -1;

            if (tid == 0) smem.plan.s_err = 0;   // 同 up4; 位于 is_last 读屏障之后, 无竞争
            if (tid < 256) {
                smem.plan.s_first[tid] = 64;
                if (tid < 64) {
                    smem.plan.s_mask[tid][0] = 0u;
                    smem.plan.s_mask[tid][1] = 0u;
                }
            }
            // s_ids 已由上方 topk 段写入
            __syncthreads();    // 屏障 A: s_ids + 初始化可见 (先于 atomicExch(&s_err,1))

            if (tid < NT * kTopK) {
                eid  = smem.plan.s_ids[tid];
                slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
                if (slot < 0) atomicExch(&smem.plan.s_err, 1);
                else          atomicMin(&smem.plan.s_first[eid], tid);
            }
            __syncthreads();    // 屏障 B
            const bool plan_miss = (smem.plan.s_err != 0);

            if (!plan_miss) {
                if (tid < NT * kTopK) {
                    f = smem.plan.s_first[eid];
                    atomicOr(&smem.plan.s_mask[f][tid >> 5], 1u << (tid & 31));
                }
                __syncthreads();    // 屏障 C

                int my_pack = 0;
                int pref = 0;
                if (tid < 64) {
                    const bool is_first = (tid < NT * kTopK) && (f == tid);
                    const int cnt = is_first
                        ? (__popc(smem.plan.s_mask[tid][0]) + __popc(smem.plan.s_mask[tid][1])) : 0;
                    my_pack = is_first ? ((cnt << 16) | 1) : 0;
                    pref = my_pack;
    #pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        const int up = __shfl_up_sync(0xffffffffu, pref, d);
                        if (lane >= d) pref += up;
                    }
                    if (tid == 31) smem.plan.s_w0_tot = pref;
                }
                __syncthreads();    // 屏障 D

                if (tid < 64) {
                    if (warp == 1) pref += smem.plan.s_w0_tot;
                    const int excl = pref - my_pack;
                    if (tid < NT * kTopK && f == tid) {
                        const int grp_idx   = excl & 0xffff;
                        const int ent_start = excl >> 16;
                        smem.plan.s_grp_start[tid] = ent_start;
                        ptr[grp_idx] = (unsigned long long)(cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                        start[grp_idx] = ent_start;
                    }
                    if (tid == 63) {
                        const int n_grp = pref & 0xffff;
                        start[n_grp]  = NT * kTopK;
                        start2[0]     = NT * kTopK;
                        counts[0]     = n_grp;
                        counts[1]     = NT * kTopK;
                        counts[2]     = 0;
                    }
                }
                __syncthreads();    // 屏障 E

                if (tid < NT * kTopK) {
                    const uint32_t m0 = smem.plan.s_mask[f][0];
                    const uint32_t m1 = smem.plan.s_mask[f][1];
                    const int rank_in_grp = (tid < 32)
                        ? __popc(m0 & ((1u << lane) - 1u))
                        : (__popc(m0) + __popc(m1 & ((1u << lane) - 1u)));
                    const int out_idx = smem.plan.s_grp_start[f] + rank_in_grp;
                    dst[out_idx] = tid;
                    tok[out_idx] = tid >> 3;
                }
            } else {
                // plan-miss: 同 up4 写零 counts + plan_err, 但不 return — 落入门铃段
                // (2-launch 参考链中 doorbell 为独立核恒执行; 本核必须保持 seq 递增语义)
                if (tid == 0) {
                    pl[0] = 0; pl[1] = 0; pl[2] = 0;
                    if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
                }
            }
        }
    }

    // ---- 门铃: m_x_(gate CTA 已写) + m_ids_(topk 已写) 系统定序 -> seq 递增 ----
    if constexpr (DO_DOORBELL) {
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            *(volatile uint32_t*)m_seq = *(volatile uint32_t*)m_seq + 1u;
            if (fence_after) __threadfence_system();
        }
    }
}

// -----------------------------------------------------------------------------
// Carveout 预置 (同 v2.1: MaxL1, 为 W/X 的 L1 流留 96 KiB)
// -----------------------------------------------------------------------------
template <int NT, int R_TILE, bool DO_DOORBELL, bool HAS_GATE, bool DO_PLAN = true>
inline cudaError_t r5_ensure_carveout() {
    static std::atomic<uint64_t> inited_mask{0};
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = uint64_t(1) << dev;
        if (__builtin_expect((inited_mask.load(std::memory_order_relaxed) & bit) != 0, 1)) {
            return cudaSuccess;
        }
        err = cudaFuncSetAttribute(
            router_5in1_sm86_kernel<NT, R_TILE, DO_DOORBELL, HAS_GATE, DO_PLAN>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxL1);
        if (err == cudaSuccess) inited_mask.fetch_or(bit, std::memory_order_relaxed);
        return err;
    }
    return cudaFuncSetAttribute(
        router_5in1_sm86_kernel<NT, R_TILE, DO_DOORBELL, HAS_GATE, DO_PLAN>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxL1);
}

// -----------------------------------------------------------------------------
// 启动器
// -----------------------------------------------------------------------------
struct R5Args {
    const __nv_bfloat16* W_router;
    const __nv_bfloat16* W_gate;
    const float*         X;
    float*               logits;
    float*               sh_g;
    int32_t*             ids;
    float*               weights;
    const int32_t*       res;
    const uint8_t*       cache_base;
    const unsigned long long* slot_off;
    long long blob;
    int32_t*             pl;
    long long capx;
    volatile uint32_t*   plan_err;
    uint32_t*            ctr;
    float*               m_x;
    int32_t*             m_ids;
    uint32_t*            m_seq;
    int fence_after;
};

template <int NT, int R_TILE, bool DO_DOORBELL, bool HAS_GATE, bool DO_PLAN = true>
inline cudaError_t r5_launch(const R5Args& a, cudaStream_t stream) {
    constexpr int kRouterCtas = 256 / R_TILE;
    constexpr bool has_gate_c = (HAS_GATE || DO_DOORBELL);
    const int grid = kRouterCtas + (has_gate_c ? 1 : 0);
    router_5in1_sm86_kernel<NT, R_TILE, DO_DOORBELL, HAS_GATE, DO_PLAN>
        <<<grid, R5Cfg<NT>::BLOCK, 0, stream>>>(
            a.W_router, a.W_gate, a.X, a.logits, a.sh_g, a.ids, a.weights,
            a.res, a.cache_base, a.slot_off, a.blob, a.pl, a.capx, a.plan_err,
            a.ctr, a.m_x, a.m_ids, a.m_seq, a.fence_after);
    return cudaGetLastError();
}

// 运行时按 (NT, 几何A/B, 门铃, gate) 分发; 返回 cudaErrorInvalidValue 于非法组合
template <bool DO_DOORBELL, bool HAS_GATE, bool DO_PLAN = true>
inline cudaError_t r5_dispatch(int nt, bool geom_b /*R_TILE=1*/, const R5Args& a,
                               cudaStream_t stream) {
    switch (nt) {
        case 1: return geom_b ? r5_launch<1, 1, DO_DOORBELL, HAS_GATE, DO_PLAN>(a, stream)
                              : r5_launch<1, 4, DO_DOORBELL, HAS_GATE, DO_PLAN>(a, stream);
        case 2: return r5_launch<2, 4, DO_DOORBELL, HAS_GATE, DO_PLAN>(a, stream);
        case 3: return r5_launch<3, 4, DO_DOORBELL, HAS_GATE, DO_PLAN>(a, stream);
        case 4: return r5_launch<4, 4, DO_DOORBELL, HAS_GATE, DO_PLAN>(a, stream);
        case 5: return r5_launch<5, 4, DO_DOORBELL, HAS_GATE, DO_PLAN>(a, stream);
        case 6: return r5_launch<6, 4, DO_DOORBELL, HAS_GATE, DO_PLAN>(a, stream);
        case 7: return r5_launch<7, 4, DO_DOORBELL, HAS_GATE, DO_PLAN>(a, stream);
        case 8: return r5_launch<8, 4, DO_DOORBELL, HAS_GATE, DO_PLAN>(a, stream);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace router_5in1_sm86_np

#endif  // ROUTER_5IN1_SM86_NP_CUH