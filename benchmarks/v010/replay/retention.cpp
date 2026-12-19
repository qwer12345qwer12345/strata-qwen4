// Run with the engine include directory on the compiler's search path.
#include "strata/program/conv_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <vector>

using namespace strata::program::conv_cache;

int main() {
    std::puts("cap,spread,end_Ki,midpoint_reuse_Ki,mean_extra_Ki");
    for (int cap : {6, 8, 12, 16, 24, 32}) {
        for (bool spread : {false, true}) {
            for (int turns : {96, 192, 384}) {
                std::vector<int64_t> lens{8192};
                std::vector<uint64_t> stamps{1};
                for (int i = 1; i <= turns; ++i) {
                    lens.push_back(8192 + i * 1024);
                    stamps.push_back(i + 1);
                    if (lens.size() <= size_t(cap)) continue;
                    const size_t v = spread
                        ? spread_victim(lens.data(), stamps.data(), lens.size(), cap, nullptr, nullptr)
                        : eviction_victim(stamps.data(), stamps.size(), cap);
                    lens.erase(lens.begin() + v);
                    stamps.erase(stamps.begin() + v);
                }
                auto resume = [&](int turn) {
                    const auto end = std::upper_bound(lens.begin(), lens.end(), 8192 + turn * 1024);
                    return int(*std::prev(end) / 1024);
                };
                int extra = 0;
                for (int t = 1; t < turns; ++t) extra += 8 + t - resume(t);
                std::printf("%d,%d,%d,%d,%.2f\n", cap, int(spread), 8 + turns,
                            resume(turns / 2), double(extra) / (turns - 1));
            }
        }
    }
}
