#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

// Aggregate diagnostics only. Bound storage and sort after generation, outside the measured windows.
struct DecodeAudit {
    static constexpr std::size_t limit = 8192;
    static constexpr std::size_t span = 16;
    std::vector<int32_t> ids;
    struct Width { int64_t windows = 0, suffix = 0; double run_ms = 0; };
    Width widths[8]{};
    int64_t bypass = 0;

    void append(int32_t token) {
        if (ids.size() < limit) ids.push_back(token);
    }

    // Count each occurrence after the first. No hash collisions or prompt matches.
    std::size_t duplicates() const {
        if (ids.size() < span) return 0;
        std::vector<std::array<int32_t, span>> grams(ids.size() - span + 1);
        for (std::size_t i = 0; i < grams.size(); ++i)
            std::copy_n(ids.begin() + i, span, grams[i].begin());
        std::sort(grams.begin(), grams.end());
        return static_cast<std::size_t>(grams.end() - std::unique(grams.begin(), grams.end()));
    }
};
}  // namespace strata::spec
