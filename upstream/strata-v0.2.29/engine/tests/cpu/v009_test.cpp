#include "strata/kernels/expert_down.hpp"
#include "strata/kernels/ple_prefix.hpp"
#include "strata/kernels/single_layout.hpp"
#include <cstdlib>

using namespace strata::kernels;

static_assert(!compact_expert_grid(0, 8) && !compact_expert_grid(8, 8));
static_assert(compact_expert_grid(1, 8) && compact_expert_grid(7, 8));
static_assert(use_lds_down(8, true) && use_lds_down(7, true));
static_assert(!use_lds_down(0, true) && !use_lds_down(8, false));

int main(int argc, char**) {
    const uint32_t rows[] = {2, 3, 5, 7};
    const uint32_t miss[] = {2, 3, 5, 9};
    if (ple_covers(rows, 3, rows, 4) || ple_covers(rows, 4, miss, 4) ||
        ple_covers(rows, 4, rows, 0) || !ple_covers(rows, 4, rows, 3) ||
        !ple_covers(rows, 4, rows, 4)) return 1;

    // Each CTest invocation has its own cached environment.
    singleq::serving_default = argc >= 3;
    const bool single = argc == 2 || argc == 3;
    if (singleq::enabled() != single) return 2;
    for (uint64_t n = 0; n <= 4097; ++n) {
        const auto rounded = single ? ((n + 15) / 16) * 16 : n;
        if (singleq::rows(n) != rounded || singleq::prefix(n) != (single ? n / 16 * 16 : n) ||
            singleq::bytes(n) != rounded * (single ? 132 : 160)) return 3;
    }
}
