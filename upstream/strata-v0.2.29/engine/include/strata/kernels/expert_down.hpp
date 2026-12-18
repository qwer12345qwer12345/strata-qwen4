#pragma once

namespace strata::kernels {
// A compact PCIe grid must stride across groups. Dense grids assign one CTA row per group.
constexpr bool compact_expert_grid(long long grid, long long capacity) {
    return grid > 0 && grid < capacity;
}

constexpr bool use_lds_down(int effective_mode, bool supported) {
    return supported && (effective_mode == 7 || effective_mode == 8);
}
}  // namespace strata::kernels
