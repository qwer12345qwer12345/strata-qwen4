// Request-local prediction of useful tokens per millisecond, for linear DFlash2 verification.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::spec {
class Df2Yield {
    struct Cell { std::uint32_t tested = 0, matched = 0; };
    Cell prefix_[7][8]{};
    double total_[8]{};
    std::uint32_t count_[8]{};

    // Approximate SM86 14/14 warm costs. Shrink sparse observations to this prior.
    static double prior(int t) { return 9.1 + 1.59 * t; }
    static int bin(float p) { return std::min(7, int(p * 8)); }
    static bool valid(float p) { return p >= 0 && p <= 1; }
public:
    double cost(int t) const {
        return (total_[t - 1] + 12 * prior(t)) / (12.0 + count_[t - 1]);
    }

    // p[j] is the drafter confidence at depth j+1. Only prefixes count:
    // E[outputs] = 1 + sum_j Pr(all guesses through j match).
    int choose(const float* p, int cap, int original, bool calibrate) const {
        if (!p || cap < 1 || cap > 8) return original;
        double reach = 1, reward = 1, best = 1 / cost(1);
        int width = 1;
        for (int j = 0; j < cap - 1; ++j) {
            if (!valid(p[j])) return original;
            const Cell& c = prefix_[j][bin(p[j])];
            reach *= calibrate ? (8.0 * p[j] + c.matched) / (8.0 + c.tested) : p[j];
            reward += reach;
            const double rate = reward / cost(j + 2);
            if (rate > best) { best = rate; width = j + 2; }
        }
        return width;
    }

    void observe(const float* p, int t, int accepted, double ms) {
        if (!p || t < 1 || t > 8 || accepted < 0 || accepted >= t || !std::isfinite(ms) || ms <= 0) return;
        for (int j = 0; j < t - 1 && j <= accepted; ++j)
            if (!valid(p[j])) return;
        // The first rejected guess was tested. Later guesses are censored.
        for (int j = 0; j < t - 1 && j <= accepted; ++j) {
            Cell& c = prefix_[j][bin(p[j])];
            ++c.tested;
            c.matched += j < accepted;
        }
        // Bound the learning update only. Benchmarks keep all slow samples.
        total_[t - 1] += std::clamp(ms, prior(t) * 0.5, prior(t) * 1.5);
        ++count_[t - 1];
    }
};
}  // namespace strata::spec
