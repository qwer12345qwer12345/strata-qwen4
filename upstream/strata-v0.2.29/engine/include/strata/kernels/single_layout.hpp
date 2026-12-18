#pragma once
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cstdint>
namespace singleq {
// Set once by the dedicated serving executable before any layout is queried.
// Other executables, including reference benchmarks, keep the generic default.
inline bool serving_default = false;
inline bool enabled(){
    static const bool on=[](){
        const char *s=std::getenv("STRATA_SINGLE_MMA");
        if (s ? std::strcmp(s, "1") != 0 : !serving_default) return false;
        const char *mode=std::getenv("STRATA_QSA_KEYI8");
        const char* f16 = std::getenv("STRATA_QSA_KEYF16");
        if(!mode || std::strcmp(mode,"2") || (f16 && !std::strcmp(f16, "1")) || std::getenv("STRATA_QSA_CAPTURE") ||
           std::getenv("STRATA_QSA_2S") || std::getenv("STRATA_QSA_DXMMA")){
            std::fprintf(stderr,"SINGLE_MMA requires KEYI8=2, no KEYF16/capture/2S/DXMMA\n"); std::abort();
        }
        return true;
    }();
    return on;
}
inline uint64_t rows(uint64_t n){return enabled()?((n+15)&~uint64_t(15)):n;}
inline uint64_t prefix(uint64_t n){return enabled()?(n&~uint64_t(15)):n;}
inline uint64_t bytes(uint64_t n){return rows(n)*(enabled()?132:160);}
}
