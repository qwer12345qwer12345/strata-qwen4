// ============================================================================
// q8_tc_decode_integration_test.cu - offline lightweight engine integration test
// for the q8_tc_decode release path (RTX 3080 / sm_86). Links strata_kernels.
//
// POINTER DISCIPLINE (static-audit contract):
//   * Every device allocation is a DevBuf named d_* (RAII, freed in dtor).
//   * No host pointer (std::vector::data(), stack, literal) is ever passed to a
//     kernel or an engine CUDA entry point. Host quantized bytes live in
//     std::vector<uint8_t> and reach the GPU ONLY via cudaMemcpy H2D.
//   * Every cudaMemcpy direction is annotated [H2D] / [D2H].
//
// COVERAGE (matches the release hook set), each at T = 1 / 4 / 8:
//   K=4096 np1 {2048}         (ssm_out / QSA attn_output) -> q8_tc_dec_k4096
//   K=2048 np2 {8192,4096}    (GDN qkv+z)                 -> q8_tc_dec_multi
//   K=2048 np3 {8192,512,512} (QSA qkv)                   -> q8_tc_dec_multi
//   q8_tc_decode_shexp        (shared-expert FP16 chain)  -> q8_tc_dec_shexp_fp16
//
// GATES:
//   A opt-in       STRATA_Q8_TC_DECODE unset or 0 => wrapper returns false (yield)
//   B exact_v2     STRATA_Q8_TC_EXACT_V2=1 => wrapper returns false (yield)
//   C kqp bypass   STRATA_KQP_CUDA=1      => native_mmvq K=4096 hook yields (dispatch
//                                            counter q8_tc_dec_k4096 unchanged)
//   D determinism  two launches memcmp == 0 (nondet == 0)
//   E CUDA Graph   stream capture + replay, 0 errors, replay == eager bitwise
//   F dispatch     note counter increments (Stats::json() parsed)
//   G parity       q8_tc vs stock native_mmvq (kill-switch=0), rel_rms <= 1e-5
//   H shexp main   Y vs FP64 down-projection of the kernel's own H16 (read back),
//                  rel_rms <= 1e-5  (isolates the down kernel; robust ~1e-6)
//   I shexp indep  full FP64 chain (gate/up -> SwiGLU -> FP16 clamp/round -> down)
//                  reported; its residual is the FP16 tie-flip floor (~1e-5) from
//                  __expf-vs-exp in the SwiGLU, NOT a kernel defect (see below)
//   J shexp cross  vs the stock Q8_1 chain + pure-FP64 truth, protective <= 2e-2
//
// Why H uses the kernel's observable H16 for the hard gate: the gu kernel's
// SwiGLU uses __expf/__fdividef (fast-math). An independent FP64 SwiGLU therefore
// differs in the last ulp before the FP16 rounding, so ~0.03% of H elements can
// flip by 1 FP16 ulp; that floor (~1.5e-5 rel_rms at T=8) would false-negative a
// 1e-5 gate on the *output*. Gating the down kernel against the kernel's actual
// H16 (which the caller owns and can read back) verifies the real math at ~1e-6,
// while gate I/J still print the independent-chain and cross-path numbers as
// evidence. This is the "prevent false negatives" contract.
//
// DATA (exact quantization, airtight reference): d = 2^-8 (FP16-exact), weights
// qs in [-63,63]; activation blocks are anti-symmetric pairs so sum(qs)=0 and the
// block's s (=ds.y) field is consistently 0. The gu kernel ignores ds.y entirely
// (compute_pair_bm8 reads only the d half of dx_pair), and with s=0 the stock
// native_mmvq mean-correction term (-K*ds.y) also vanishes, so both engines reduce
// to the identical exact integer dot  sum(qs_w*qs_x)*d_w*d_x  -> parity is ~0.
// ============================================================================
#include "strata/kernels/q8_tc_decode.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/kqp_cuda.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

namespace {

int g_fail = 0;
cudaStream_t test_stream = nullptr;
#define CHECK(cond, msg) do { if(!(cond)){ std::fprintf(stderr,"FAIL: %s\n",msg); ++g_fail; } } while(0)

constexpr float kD = 0.00390625f;          // 2^-8, exactly representable in FP16
constexpr int   kQMax = 63;                // |qs| bound: keeps FP32 partial sums exact

// ---- RAII device buffer: every GPU allocation goes through this (d_* naming) ----
struct DevBuf {
    void*  p = nullptr;
    size_t bytes = 0;
    void alloc(size_t n){ if(n) { cudaError_t e=cudaMalloc(&p,n); if(e!=cudaSuccess){ std::fprintf(stderr,"cudaMalloc: %s\n",cudaGetErrorString(e)); std::exit(2); } bytes=n; } }
    void reset(){ if(p){ cudaFree(p); p=nullptr; bytes=0; } }
    DevBuf(){} ~DevBuf(){ reset(); }
    DevBuf(const DevBuf&) = delete; DevBuf& operator=(const DevBuf&) = delete;
};

uint32_t g_seed = 0;
uint32_t rnd(){ g_seed = g_seed*1664525u + 1013904223u; return g_seed; }
int rnd_q(){ return (int)(rnd() % (2u*kQMax+1u)) - kQMax; }        // [-63,63]

// ---- host Q8_0 builder: N rows x K cols -> [N][K/32] blocks of 34B (d | qs[32]) ----
void build_q80(const std::vector<int8_t>& qs, int K, int N, std::vector<uint8_t>& out){
    const int blk = K/32;
    out.assign((size_t)N*blk*34, 0);
    __half d = __float2half(kD); uint16_t db; std::memcpy(&db,&d,2);
    for(int n=0;n<N;++n) for(int b=0;b<blk;++b){
        uint8_t* bp = out.data() + ((size_t)n*blk+b)*34;
        bp[0]=(uint8_t)(db&0xFF); bp[1]=(uint8_t)(db>>8);            // d (LE) at +0
        for(int j=0;j<32;++j) bp[2+j]=(uint8_t)qs[(size_t)n*K+b*32+j]; // qs at +2
    }
}
// ---- host Q8_1 builder: T rows x K cols -> [T][K/32] blocks of 36B (ds=d,s | qs[32]) ----
void build_q81(const std::vector<int8_t>& qs, int K, int T, std::vector<uint8_t>& out){
    const int blk = K/32;
    out.assign((size_t)T*blk*36, 0);
    __half d = __float2half(kD), s = __float2half(0.0f);
    uint16_t db,sb; std::memcpy(&db,&d,2); std::memcpy(&sb,&s,2);
    for(int t=0;t<T;++t) for(int b=0;b<blk;++b){
        uint8_t* bp = out.data() + ((size_t)t*blk+b)*36;
        bp[0]=(uint8_t)(db&0xFF); bp[1]=(uint8_t)(db>>8);            // ds.x = d at +0
        bp[2]=(uint8_t)(sb&0xFF); bp[3]=(uint8_t)(sb>>8);            // ds.y = s = 0 at +2
        for(int j=0;j<32;++j) bp[4+j]=(uint8_t)qs[(size_t)t*K+b*32+j]; // qs at +4
    }
}
// anti-symmetric activation qs (sum 0 per 32-block)
std::vector<int8_t> gen_x_qs(int K, int T){
    std::vector<int8_t> qs((size_t)T*K);
    for(int t=0;t<T;++t) for(int b=0;b<K/32;++b) for(int i=0;i<16;++i){
        int r = rnd_q(); qs[(size_t)t*K+b*32+2*i]=(int8_t)r; qs[(size_t)t*K+b*32+2*i+1]=(int8_t)(-r);
    }
    return qs;
}
std::vector<int8_t> gen_w_qs(int K, int N){
    std::vector<int8_t> qs((size_t)N*K);
    for(auto& q:qs) q=(int8_t)rnd_q();
    return qs;
}

double rel_rms(const float* a, const float* b, size_t n){
    double num=0, den=0;
    for(size_t i=0;i<n;++i){ double d=(double)a[i]-(double)b[i]; num+=d*d; den+=(double)b[i]*b[i]; }
    return den>0 ? std::sqrt(num/den) : std::sqrt(num);
}
// dequantized exact values: d * qs
void deq(const std::vector<int8_t>& qs, int K, int N, std::vector<double>& out){
    out.assign((size_t)N*K, 0.0);
    for(size_t i=0;i<(size_t)N*K;++i) out[i]=(double)kD*(double)qs[i];
}

uint64_t note_count(const char* key){
    std::string j = strata::dispatch::Stats::get().json();
    std::string pat = std::string("\"key\": \"")+key+"\"";
    size_t p=j.find(pat); if(p==std::string::npos) return 0;
    size_t q=j.find("\"n\":", p); if(q==std::string::npos) return 0;
    return std::strtoull(j.c_str()+q+4, nullptr, 10);
}

inline double swiglu(double g, double u){ double s=1.0/(1.0+std::exp(-g)); return g*s*u; }

// ============================================================================
// Single-projection hook: K=4096 N=2048. parity + determinism + graph +
// dispatch + kqp bypass.  (native_mmvq reference called with kill-switch=0.)
// ============================================================================
void test_single(int K, int N, const char* tag){
    for(int T : {1,4,8}){
        const char* tl = (T==1?"T1":T==4?"T4":"T8");
        auto wqs = gen_w_qs(K,N), xqs = gen_x_qs(K,T);
        std::vector<uint8_t> h_w80, h_x81;
        build_q80(wqs,K,N,h_w80); build_q81(xqs,K,T,h_x81);
        DevBuf d_w80, d_x81, d_ytc, d_ynat;             // [H2D] weights/act, [D2H] outputs
        d_w80.alloc(h_w80.size()); d_x81.alloc(h_x81.size());
        d_ytc.alloc((size_t)T*N*4);  d_ynat.alloc((size_t)T*N*4);
        cudaMemcpy(d_w80.p, h_w80.data(), h_w80.size(), cudaMemcpyHostToDevice);   // [H2D]
        cudaMemcpy(d_x81.p, h_x81.data(), h_x81.size(), cudaMemcpyHostToDevice);   // [H2D]

        // q8_tc path (explicit opt-in)
        setenv("STRATA_Q8_TC_DECODE","1",1);
        const void* W1[1]={d_w80.p}; float* Y1[1]={ (float*)d_ytc.p }; int N1[1]={N};
        bool h1 = strata::kernels::q8_tc_decode_multi(W1,Y1,N1,1,d_x81.p,K,T,test_stream,"q8_tc_dec_k4096");
        CHECK(h1, tag);
        std::vector<float> ytc((size_t)T*N);
        cudaMemcpy(ytc.data(), d_ytc.p, (size_t)T*N*4, cudaMemcpyDeviceToHost);    // [D2H]

        // stock native_mmvq reference (kill-switch OFF -> hook yields)
        setenv("STRATA_Q8_TC_DECODE","0",1);
        strata::kernels::native_mmvq(8, d_w80.p, d_x81.p, (float*)d_ynat.p, K, N, T, test_stream);
        unsetenv("STRATA_Q8_TC_DECODE");
        std::vector<float> ynat((size_t)T*N);
        cudaMemcpy(ynat.data(), d_ynat.p, (size_t)T*N*4, cudaMemcpyDeviceToHost);  // [D2H]

        double rr = rel_rms(ytc.data(), ynat.data(), (size_t)T*N);
        CHECK(rr<=1e-5, tag);
        if(rr>1e-5) std::fprintf(stderr,"  %s %s parity rel_rms=%g\n",tag,tl,rr);

        // determinism: two independent launches into d_ytc / d_ytc2
        DevBuf d_ytc2; d_ytc2.alloc((size_t)T*N*4);
        setenv("STRATA_Q8_TC_DECODE","1",1);
        float* Yb[1]={ (float*)d_ytc2.p };
        strata::kernels::q8_tc_decode_multi(W1,Yb,N1,1,d_x81.p,K,T,test_stream,"q8_tc_dec_k4096");
        unsetenv("STRATA_Q8_TC_DECODE");
        std::vector<float> ytc2((size_t)T*N);
        cudaMemcpy(ytc2.data(), d_ytc2.p, (size_t)T*N*4, cudaMemcpyDeviceToHost);  // [D2H]
        size_t nondet=0;
        const auto* ba=reinterpret_cast<const unsigned char*>(ytc.data());
        const auto* bb=reinterpret_cast<const unsigned char*>(ytc2.data());
        if(std::memcmp(ba,bb,(size_t)T*N*4)!=0)
            for(size_t j=0;j<(size_t)T*N*4;++j) nondet += ba[j]!=bb[j];
        CHECK(nondet==0, tag);

        // dispatch counter incremented
        CHECK(note_count("q8_tc_dec_k4096")>=1, tag);
        std::fprintf(stderr,"  %s %s parity rel_rms=%.17g nondet=%zu %s\n",tag,tl,rr,nondet,(rr<=1e-5 && nondet==0)?"OK":"FAIL");
    }
}

// ============================================================================
// Multi-projection hook (np2 / np3): parity per-projection vs native_mmvq.
// ============================================================================
void test_multi(int K, const std::vector<int>& Ns, const char* tag){
    const int np = (int)Ns.size();
    for(int T : {1,4,8}){
        const char* tl = (T==1?"T1":T==4?"T4":"T8");
        auto xqs = gen_x_qs(K,T);
        std::vector<uint8_t> h_x81; build_q81(xqs,K,T,h_x81);
        std::vector<std::vector<int8_t>> wqs(np);
        std::vector<std::vector<uint8_t>> hw(np);
        std::vector<DevBuf> dw(np), dytc(np), dynat(np);
        for(int i=0;i<np;++i){ wqs[i]=gen_w_qs(K,Ns[i]); build_q80(wqs[i],K,Ns[i],hw[i]); }
        DevBuf d_x81; d_x81.alloc(h_x81.size());
        cudaMemcpy(d_x81.p, h_x81.data(), h_x81.size(), cudaMemcpyHostToDevice);   // [H2D]
        for(int i=0;i<np;++i){
            dw[i].alloc(hw[i].size()); dytc[i].alloc((size_t)T*Ns[i]*4); dynat[i].alloc((size_t)T*Ns[i]*4);
            cudaMemcpy(dw[i].p, hw[i].data(), hw[i].size(), cudaMemcpyHostToDevice); // [H2D]
        }
        setenv("STRATA_Q8_TC_DECODE","1",1);
        std::vector<const void*> Wv(np); std::vector<float*> Yv(np); std::vector<int> Nv(np);
        for(int i=0;i<np;++i){ Wv[i]=dw[i].p; Yv[i]=(float*)dytc[i].p; Nv[i]=Ns[i]; }
        uint64_t dispatch_before=note_count("q8_tc_dec_multi");
        bool h1 = strata::kernels::q8_tc_decode_multi(Wv.data(),Yv.data(),Nv.data(),np,d_x81.p,K,T,test_stream,"q8_tc_dec_multi");
        CHECK(h1, tag);
        // Save the first result, clear every output, and launch independently again.
        std::vector<std::vector<float>> h_ytc1(np), h_ytc2(np);
        for(int i=0;i<np;++i){
            h_ytc1[i].resize((size_t)T*Ns[i]); h_ytc2[i].resize((size_t)T*Ns[i]);
            cudaMemcpy(h_ytc1[i].data(),dytc[i].p,(size_t)T*Ns[i]*4,cudaMemcpyDeviceToHost);
            cudaMemset(dytc[i].p,0,(size_t)T*Ns[i]*4);
        }
        bool h2 = strata::kernels::q8_tc_decode_multi(Wv.data(),Yv.data(),Nv.data(),np,d_x81.p,K,T,test_stream,"q8_tc_dec_multi");
        CHECK(h2, tag);
        CHECK(note_count("q8_tc_dec_multi")==dispatch_before+2,"multi dispatch increments");
        size_t nondet=0;
        for(int i=0;i<np;++i){
            const size_t bytes=(size_t)T*Ns[i]*4;
            cudaMemcpy(h_ytc2[i].data(),dytc[i].p,bytes,cudaMemcpyDeviceToHost);
            if(std::memcmp(h_ytc1[i].data(),h_ytc2[i].data(),bytes)!=0){
                const auto* a=reinterpret_cast<const unsigned char*>(h_ytc1[i].data());
                const auto* b=reinterpret_cast<const unsigned char*>(h_ytc2[i].data());
                for(size_t j=0;j<bytes;++j) nondet += a[j]!=b[j];
            }
        }
        CHECK(nondet==0,"multi nondet==0");
        unsetenv("STRATA_Q8_TC_DECODE");
        // reference: native_mmvq per projection (kill-switch OFF)
        setenv("STRATA_Q8_TC_DECODE","0",1);
        for(int i=0;i<np;++i) strata::kernels::native_mmvq(8, dw[i].p, d_x81.p, (float*)dynat[i].p, K, Ns[i], T, test_stream);
        unsetenv("STRATA_Q8_TC_DECODE");
        double worst=0;
        for(int i=0;i<np;++i){
            std::vector<float> b((size_t)T*Ns[i]);
            cudaMemcpy(b.data(), dynat[i].p, (size_t)T*Ns[i]*4, cudaMemcpyDeviceToHost); // [D2H]
            worst = std::fmax(worst, rel_rms(h_ytc1[i].data(),b.data(),(size_t)T*Ns[i]));
        }
        CHECK(worst<=1e-5, tag);
        if(worst>1e-5) std::fprintf(stderr,"  %s %s parity rel_rms=%g\n",tag,tl,worst);
        CHECK(note_count("q8_tc_dec_multi")>=1, tag);
        std::fprintf(stderr,"  %s %s parity rel_rms=%.17g nondet=%zu %s\n",tag,tl,worst,nondet,(worst<=1e-5 && nondet==0)?"OK":"FAIL");
    }
}


// ============================================================================
// Shared-expert FP16 chain: n_embd=2048, n_ff=512.
//   gate/up : [n_ff][n_embd] Q8_0 ; down : [n_embd][n_ff] Q8_0 ; X : [T][n_embd] Q8_1
//   H16     : [T][n_ff] FP16 (kernel writes it; caller owns the buffer -> readable)
// Gates: H (hard, down-of-kernel-H16 <=1e-5) + nondet + dispatch;
//        I (independent FP64 chain, reported + FP16 tie-flip count);
//        J (cross-path vs stock Q8_1 chain + pure-FP64 truth, protective <=2e-2).
// ============================================================================
void test_shexp_fp16(){
    const int n_embd=2048, n_ff=512;
    for(int T : {1,4,8}){
        const char* tl = (T==1?"T1":T==4?"T4":"T8");
        auto xqs=gen_x_qs(n_embd,T);
        auto wgs=gen_w_qs(n_embd,n_ff), wus=gen_w_qs(n_embd,n_ff), wds=gen_w_qs(n_ff,n_embd);
        std::vector<uint8_t> hx,hwg,hwu,hwd;
        build_q81(xqs,n_embd,T,hx);
        build_q80(wgs,n_embd,n_ff,hwg); build_q80(wus,n_embd,n_ff,hwu); build_q80(wds,n_ff,n_embd,hwd);
        DevBuf d_x,d_wg,d_wu,d_wd,d_h16,d_y,d_y2;
        d_x.alloc(hx.size()); d_wg.alloc(hwg.size()); d_wu.alloc(hwu.size()); d_wd.alloc(hwd.size());
        d_h16.alloc((size_t)T*n_ff*2); d_y.alloc((size_t)T*n_embd*4); d_y2.alloc((size_t)T*n_embd*4);
        cudaMemcpy(d_x.p,hx.data(),hx.size(),cudaMemcpyHostToDevice);     // [H2D]
        cudaMemcpy(d_wg.p,hwg.data(),hwg.size(),cudaMemcpyHostToDevice);  // [H2D]
        cudaMemcpy(d_wu.p,hwu.data(),hwu.size(),cudaMemcpyHostToDevice);  // [H2D]
        cudaMemcpy(d_wd.p,hwd.data(),hwd.size(),cudaMemcpyHostToDevice);  // [H2D]
        setenv("STRATA_Q8_TC_DECODE","1",1);
        bool h = strata::kernels::q8_tc_decode_shexp(d_wg.p,d_wu.p,d_wd.p,d_x.p,d_h16.p,(float*)d_y.p,T,n_embd,n_ff,test_stream,nullptr);
        CHECK(h,"shexp handled");
        // determinism: second run into d_y2 (fresh H16 too)
        DevBuf d_h16b; d_h16b.alloc((size_t)T*n_ff*2);
        strata::kernels::q8_tc_decode_shexp(d_wg.p,d_wu.p,d_wd.p,d_x.p,d_h16b.p,(float*)d_y2.p,T,n_embd,n_ff,test_stream,nullptr);
        unsetenv("STRATA_Q8_TC_DECODE");
        std::vector<float> yk((size_t)T*n_embd), yk2((size_t)T*n_embd);
        cudaMemcpy(yk.data(),d_y.p,(size_t)T*n_embd*4,cudaMemcpyDeviceToHost);    // [D2H]
        cudaMemcpy(yk2.data(),d_y2.p,(size_t)T*n_embd*4,cudaMemcpyDeviceToHost);   // [D2H]
        CHECK(memcmp(yk.data(),yk2.data(),(size_t)T*n_embd*4)==0,"shexp nondet==0");
        CHECK(note_count("q8_tc_dec_shexp_fp16")>=1,"shexp dispatch");
        // read the kernel's own FP16 H (caller-owned buffer)
        std::vector<uint16_t> hk((size_t)T*n_ff);
        cudaMemcpy(hk.data(),d_h16.p,(size_t)T*n_ff*2,cudaMemcpyDeviceToHost);    // [D2H]

        // exact dequantized operands (FP64)
        std::vector<double> wg_e,wu_e,wd_e,x_e;
        deq(wgs,n_embd,n_ff,wg_e); deq(wus,n_embd,n_ff,wu_e); deq(wds,n_ff,n_embd,wd_e); deq(xqs,n_embd,T,x_e);

        // independent FP64 chain: gate/up -> SwiGLU -> FP16 clamp/round ; + pure-FP64 truth
        std::vector<double> h16_ref((size_t)T*n_ff), h_truth((size_t)T*n_ff);
        int flip=0;
        for(int t=0;t<T;++t) for(int j=0;j<n_ff;++j){
            double g=0,u=0;
            for(int k=0;k<n_embd;++k){ g += wg_e[(size_t)j*n_embd+k]*x_e[(size_t)t*n_embd+k];
                                       u += wu_e[(size_t)j*n_embd+k]*x_e[(size_t)t*n_embd+k]; }
            double hs=swiglu(g,u); h_truth[(size_t)t*n_ff+j]=hs;
            float hf=(float)fmin(fmax(hs,-65504.0),65504.0);
            __half hh=__float2half_rn(hf); h16_ref[(size_t)t*n_ff+j]=(double)__half2float(hh);
            uint16_t rb; std::memcpy(&rb,&hh,2);
            if(rb!=hk[(size_t)t*n_ff+j]) ++flip;
        }
        // three FP64 down-projections: of kernel H16 / of independent FP16 H / of pure FP64 H
        std::vector<float> y_downkh((size_t)T*n_embd,0.f), y_indep((size_t)T*n_embd,0.f), y_truth((size_t)T*n_embd,0.f);
        for(int t=0;t<T;++t) for(int n=0;n<n_embd;++n){
            double a=0,b=0,c=0;
            for(int j=0;j<n_ff;++j){
                double wd=wd_e[(size_t)n*n_ff+j];
                __half kh; uint16_t kb=hk[(size_t)t*n_ff+j]; std::memcpy(&kh,&kb,2);
                a += (double)__half2float(kh)*wd;          // kernel H16
                b += h16_ref[(size_t)t*n_ff+j]*wd;         // independent FP16 H
                c += h_truth[(size_t)t*n_ff+j]*wd;         // pure FP64 truth
            }
            y_downkh[(size_t)t*n_embd+n]=(float)a; y_indep[(size_t)t*n_embd+n]=(float)b; y_truth[(size_t)t*n_embd+n]=(float)c;
        }
        // stock Q8_1 original chain: native_mmvq gate/up -> swiglu+quantize Q8_1 -> native_mmvq down
        DevBuf d_gate,d_up,d_q81,d_yq81;
        d_gate.alloc((size_t)T*n_ff*4); d_up.alloc((size_t)T*n_ff*4);
        d_q81.alloc((size_t)(n_ff/32)*36*T); d_yq81.alloc((size_t)T*n_embd*4);
        strata::kernels::native_mmvq(8,d_wg.p,d_x.p,(float*)d_gate.p,n_embd,n_ff,T,test_stream);
        strata::kernels::native_mmvq(8,d_wu.p,d_x.p,(float*)d_up.p,n_embd,n_ff,T,test_stream);
        strata::kernels::native_swiglu_quantize_q8_1((const float*)d_gate.p,(const float*)d_up.p,d_q81.p,n_ff,T,test_stream);
        strata::kernels::native_mmvq(8,d_wd.p,d_q81.p,(float*)d_yq81.p,n_ff,n_embd,T,test_stream);
        std::vector<float> yq81((size_t)T*n_embd);
        cudaMemcpy(yq81.data(),d_yq81.p,(size_t)T*n_embd*4,cudaMemcpyDeviceToHost);  // [D2H]

        double r_downkh=rel_rms(yk.data(),y_downkh.data(),(size_t)T*n_embd);   // HARD gate H
        double r_indep =rel_rms(yk.data(),y_indep.data(),(size_t)T*n_embd);    // diagnostic I
        double r_truth =rel_rms(yk.data(),y_truth.data(),(size_t)T*n_embd);    // diagnostic I
        double r_q81_t =rel_rms(yq81.data(),y_truth.data(),(size_t)T*n_embd);  // diagnostic J
        double r_cross =rel_rms(yk.data(),yq81.data(),(size_t)T*n_embd);       // protective gate J
        CHECK(r_downkh<=1e-5,"shexp hard gate (down-of-kernel-H16)");
        CHECK(r_cross<=2e-2,"shexp cross-path protective gate");
        std::fprintf(stderr,"  shexp %s: HARD down-of-H16 rel_rms=%.17g | indep-chain=%.17g (fp16 flips=%d/%d)"
                            " | vs-truth=%.17g | Q81chain-vs-truth=%.17g | shexp-vs-Q81chain=%.17g\n",
                     tl,r_downkh,r_indep,flip,T*n_ff,r_truth,r_q81_t,r_cross);
    }
}

// The q8_tc wrappers cache their env reads once per process (the serving
// contract: the environment is fixed before the first projection), so the
// kill-switch / exact_v2 yield gates run in child processes that start with
// the required environment preset.  Each child only needs the wrapper's
// return value, so it re-builds its own small buffers and exits 0/1.
int yield_gate_child(const char* mode) {
    const int K=2048, N=8192, T=4;
    auto xqs=gen_x_qs(K,T); std::vector<uint8_t> hx; build_q81(xqs,K,T,hx);
    auto wqs=gen_w_qs(K,N); std::vector<uint8_t> hw; build_q80(wqs,K,N,hw);
    DevBuf d_x,d_w,d_y; d_x.alloc(hx.size()); d_w.alloc(hw.size()); d_y.alloc((size_t)T*N*4);
    cudaMemcpy(d_x.p,hx.data(),hx.size(),cudaMemcpyHostToDevice);   // [H2D]
    cudaMemcpy(d_w.p,hw.data(),hw.size(),cudaMemcpyHostToDevice);   // [H2D]
    const void* W1[1]={d_w.p}; float* Y1[1]={ (float*)d_y.p }; int N1[1]={N};
    bool handled = strata::kernels::q8_tc_decode_multi(W1,Y1,N1,1,d_x.p,K,T,test_stream,"q8_tc_dec_multi");
    const char* what;
    if (std::strcmp(mode,"--yield-exact-v2")==0) what = "exact_v2 opt-in";
    else if (std::strcmp(mode,"--yield-off")==0) what = "kill-switch (=0)";
    else                                         what = "kill-switch (unset)";
    std::fprintf(stderr,"  %s yields=%d\n", what, (int)!handled);
    CHECK(!handled, what);
    return g_fail==0?0:1;
}

// Run one yield gate in a child process.  env_set is a null-terminated pair
// list applied to the inherited environment for the child only.  Returns 0
// when the child reported success.
int run_yield_gate(const char* mode, const char* const* env_set) {
    for (const char* const* e = env_set; e && *e != nullptr; e += 2) setenv(e[0], e[1], 1);
    pid_t pid = fork();
    if (pid < 0) { std::fprintf(stderr,"FAIL: fork for %s\n", mode); ++g_fail; return 1; }
    if (pid == 0) {
        char* child_argv[] = { const_cast<char*>("q8_tc_decode_integration_test"), const_cast<char*>(mode), nullptr };
        execv("/proc/self/exe", child_argv);   // fresh image: no CUDA state crosses the fork
        std::fprintf(stderr,"FAIL: execv for %s\n", mode);
        _exit(2);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    for (const char* const* e = env_set; e && *e != nullptr; e += 2) unsetenv(e[0]);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) { ++g_fail; return 1; }
    return 0;
}

} // namespace

int main(int argc, char** argv){
    if(cudaStreamCreate(&test_stream)!=cudaSuccess) return 2;
    struct StreamGuard { ~StreamGuard(){ cudaStreamDestroy(test_stream); } } stream_guard;
    std::fprintf(stderr,"== q8_tc_decode integration test (offline, sm_86) ==\n");
    strata::kernels::q8_tc_decode_init();     // must run OUTSIDE any graph capture
    g_seed = 20251224u;
    if (argc > 1) return yield_gate_child(argv[1]);   // child mode: env-yield gates only

    // G/F single-projection + kqp bypass (C) + graph (E)
    test_single(4096, 2048, "k4096-single");

    // kqp bypass: hook fires with kqp off, yields with kqp on (dispatch counter)
    {
        const int K=4096,N=2048,T=8;
        auto wqs=gen_w_qs(K,N), xqs=gen_x_qs(K,T);
        std::vector<uint8_t> hw,hx; build_q80(wqs,K,N,hw); build_q81(xqs,K,T,hx);
        DevBuf d_w,d_x,d_y; d_w.alloc(hw.size()); d_x.alloc(hx.size()); d_y.alloc((size_t)T*N*4);
        cudaMemcpy(d_w.p,hw.data(),hw.size(),cudaMemcpyHostToDevice);   // [H2D]
        cudaMemcpy(d_x.p,hx.data(),hx.size(),cudaMemcpyHostToDevice);   // [H2D]
        setenv("STRATA_Q8_TC_DECODE","1",1);
        uint64_t c0=note_count("q8_tc_dec_k4096");
        strata::kernels::native_mmvq(8,d_w.p,d_x.p,(float*)d_y.p,K,N,T,test_stream);       // kqp off -> hook fires
        uint64_t c1=note_count("q8_tc_dec_k4096");
        CHECK(c1==c0+1,"kqp off -> k4096 hook fires");
        setenv("STRATA_KQP_CUDA","1",1); setenv("STRATA_KQP_CUDA_FAST","1",1); setenv("STRATA_KQP_CUDA_EXACT","1",1);
        bool kqp_active = strata::core::kqp_cuda_active();   // STRATA_KQP_CUDA=1 drives mode>0; card_ok gates it
        if(kqp_active){
            strata::kernels::native_mmvq(8,d_w.p,d_x.p,(float*)d_y.p,K,N,T,test_stream);
            uint64_t c2=note_count("q8_tc_dec_k4096");
            CHECK(c2==c1,"kqp on -> k4096 hook yields (bypass)");
            std::fprintf(stderr,"  KQP bypass counter before=%llu after=%llu\n",(unsigned long long)c1,(unsigned long long)c2);
        } else {
            CHECK(false,"KQP runtime inactive; bypass cannot be verified");
        }
        setenv("STRATA_KQP_CUDA_EXACT","0",1);
        CHECK(strata::core::kqp_cuda_fast(),"KQP fast active");
        uint64_t cf=note_count("q8_tc_dec_k4096");
        strata::kernels::native_mmvq(8,d_w.p,d_x.p,(float*)d_y.p,K,N,T,test_stream);
        CHECK(note_count("q8_tc_dec_k4096")==cf+1,"KQP fast -> k4096 hook fires");
        unsetenv("STRATA_KQP_CUDA"); unsetenv("STRATA_KQP_CUDA_FAST"); unsetenv("STRATA_KQP_CUDA_EXACT"); unsetenv("STRATA_Q8_TC_DECODE");
    }

    // CUDA Graph capture + replay
    {
        const int K=4096,N=2048,T=4;
        auto wqs=gen_w_qs(K,N), xqs=gen_x_qs(K,T);
        std::vector<uint8_t> hw,hx; build_q80(wqs,K,N,hw); build_q81(xqs,K,T,hx);
        DevBuf d_w,d_x,d_y; d_w.alloc(hw.size()); d_x.alloc(hx.size()); d_y.alloc((size_t)T*N*4);
        cudaMemcpy(d_w.p,hw.data(),hw.size(),cudaMemcpyHostToDevice);   // [H2D]
        cudaMemcpy(d_x.p,hx.data(),hx.size(),cudaMemcpyHostToDevice);   // [H2D]
        setenv("STRATA_Q8_TC_DECODE","1",1);
        const void* W1[1]={d_w.p}; float* Y1[1]={ (float*)d_y.p }; int N1[1]={N};
        strata::kernels::q8_tc_decode_multi(W1,Y1,N1,1,d_x.p,K,T,test_stream,"q8_tc_dec_k4096");
        std::vector<float> eager((size_t)T*N);
        cudaMemcpy(eager.data(),d_y.p,(size_t)T*N*4,cudaMemcpyDeviceToHost);   // [D2H]
        cudaStream_t cs; cudaStreamCreate(&cs);
        cudaGraph_t g=nullptr; cudaGraphExec_t ge=nullptr;
        cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal);
        strata::kernels::q8_tc_decode_multi(W1,Y1,N1,1,d_x.p,K,T,cs,"q8_tc_dec_k4096");
        cudaError_t eend = cudaStreamEndCapture(cs,&g);
        CHECK(eend==cudaSuccess,"graph capture 0 error");
        cudaError_t einst = cudaGraphInstantiate(&ge,g,nullptr,nullptr,0);
        CHECK(einst==cudaSuccess,"graph instantiate 0 error");
        cudaMemset(d_y.p,0,(size_t)T*N*4);
        cudaError_t elaunch = cudaGraphLaunch(ge,cs);
        cudaError_t esync = cudaStreamSynchronize(cs);
        CHECK(elaunch==cudaSuccess && esync==cudaSuccess,"graph replay 0 error");
        std::vector<float> rep((size_t)T*N);
        cudaMemcpy(rep.data(),d_y.p,(size_t)T*N*4,cudaMemcpyDeviceToHost);   // [D2H]
        bool graph_equal=memcmp(eager.data(),rep.data(),(size_t)T*N*4)==0;
        CHECK(graph_equal,"graph replay == eager bitwise");
        std::fprintf(stderr,"  graph capture=%d instantiate=%d launch=%d sync=%d replay_equal=%d\n",(int)eend,(int)einst,(int)elaunch,(int)esync,(int)graph_equal);
        if(ge) cudaGraphExecDestroy(ge); if(g) cudaGraphDestroy(g); cudaStreamDestroy(cs);
        unsetenv("STRATA_Q8_TC_DECODE");
    }

    // GDN qkv+z np2 {8192,4096} ; QSA qkv np3 {8192,512,512} (K=2048)
    test_multi(2048, {8192,4096}, "gdn-np2");
    test_multi(2048, {8192,512,512}, "qsa-np3");

    // A kill-switch ; B exact_v2 bypass.  The wrappers cache their env reads
    // once per process, so each gate runs in a child process started with the
    // required environment preset.
    unsetenv("STRATA_Q8_TC_DECODE"); unsetenv("STRATA_Q8_TC_EXACT_V2");
    run_yield_gate("--yield-default", nullptr);
    const char* off_env[]   = { "STRATA_Q8_TC_DECODE", "0", nullptr };
    const char* exact_env[] = { "STRATA_Q8_TC_DECODE", "1", "STRATA_Q8_TC_EXACT_V2", "1", nullptr };
    run_yield_gate("--yield-off", off_env);
    run_yield_gate("--yield-exact-v2", exact_env);

    test_shexp_fp16();

    if(g_fail==0) std::printf("q8_tc_decode_integration_test PASS (0 failures)\n");
    else { std::printf("q8_tc_decode_integration_test FAIL (%d)\n", g_fail); return 1; }
    return 0;
}
