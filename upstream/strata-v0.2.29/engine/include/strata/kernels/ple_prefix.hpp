#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::kernels {
// Both lengths count row indices (all heads), not tokens.
inline bool ple_covers(const uint32_t* prediction, size_t available, const uint32_t* window, size_t required) {
    return required != 0 && required <= available &&
           std::memcmp(prediction, window, required * sizeof(uint32_t)) == 0;
}
}  // namespace strata::kernels
