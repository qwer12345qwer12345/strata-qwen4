// test_pin_buf.cpp - the pinned buffer's growth invariant, checked without a GPU.
//
// vit_gpu.cu's encode_run asks for the same patch count on every frame group of a video, so the second group takes the
// "already big enough" path.  That path has to hand back a usable pointer, and a failed allocation has to leave nothing behind
// to free twice.  Both are checked here against the growth helper the GPU source uses.
#include "pin_buf.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>

using namespace strata_vit;

namespace {

// A host allocator that counts: every buffer it has handed out and not taken back, and how many of each call happened.
struct Pool {
    std::set<void*> live;
    size_t alloc_calls = 0, release_calls = 0;
    size_t fail_from = SIZE_MAX;                       // every allocation from this call number on fails

    bool alloc(void*& q, size_t bytes, std::string& err) {
        ++alloc_calls;
        if (alloc_calls >= fail_from) { err = "pinned memory: allocation failed"; return false; }
        q = std::malloc(bytes);
        if (q == nullptr) { err = "pinned memory: the host is out of memory"; return false; }
        live.insert(q);
        return true;
    }
    void release(void* p) { ++release_calls; live.erase(p); std::free(p); }
};

// pin_grow with this pool behind it and float-sized elements, the way VitGpu calls it.
template <class P>
auto grower(P& pool) {
    return [&pool](void*& p, size_t& cap, size_t n, std::string& err) {
        return pin_grow(p, cap, n, sizeof(float),
                        [&](void*& q, size_t bytes, std::string& e) { return pool.alloc(q, bytes, e); },
                        [&](void* q) { pool.release(q); }, err);
    };
}

}  // namespace

int main() {
    int fails = 0, checked = 0;
    auto check = [&](const char* what, bool ok) {
        ++checked;
        if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
    };

    {   // the fast path must hand back a usable pointer, not merely a satisfied counter
        Pool pool;
        auto grow = grower(pool);
        void* p = nullptr; size_t cap = 0; std::string err;
        check("the first grow allocates", grow(p, cap, 10, err) && p != nullptr && cap == 10 && err.empty());
        void* first = p;
        check("the second grow at the same size keeps the pointer usable", grow(p, cap, 10, err) && p == first);
        check("the second grow at the same size allocates nothing", pool.alloc_calls == 1);
        check("a smaller ask keeps the buffer", grow(p, cap, 4, err) && p == first && cap == 10);
        // asserted on the accounting, not on the address: freeing the old buffer and asking for a new one can hand back
        // the same address, so "the pointer changed" proves nothing here
        check("a larger ask replaces the buffer once",
              grow(p, cap, 20, err) && p != nullptr && cap == 20 && pool.alloc_calls == 2 && pool.release_calls == 1);
        check("only the new buffer is live", pool.live.size() == 1 && pool.live.count(p) == 1);
        pool.release(p);
        check("teardown frees the held buffer once", pool.live.empty() && pool.release_calls == 2);
    }

    {   // a failed grow must leave no dangling pointer: neither a retry nor the destructor frees the same buffer twice
        Pool pool;
        auto grow = grower(pool);
        void* p = nullptr; size_t cap = 0; std::string err;
        check("the first grow allocates", grow(p, cap, 8, err) && p != nullptr);
        pool.fail_from = 2;                            // the grow to 32 fails
        check("a failed grow reports failure", !grow(p, cap, 32, err));
        check("a failed grow leaves the pointer null and the counter unchanged", p == nullptr && cap == 8);
        check("a failed grow names the cause", !err.empty());
        check("a failed grow frees the old buffer exactly once", pool.release_calls == 1 && pool.live.empty());
        pool.fail_from = SIZE_MAX;
        check("a retry after a failure does not free twice", grow(p, cap, 32, err) && p != nullptr && pool.release_calls == 1);
        pool.release(p);
        check("teardown frees exactly once", pool.live.empty() && pool.release_calls == 2);
    }

    {   // a first grow that fails leaves nothing at all behind
        Pool pool;
        pool.fail_from = 1;
        auto grow = grower(pool);
        void* p = nullptr; size_t cap = 7; std::string err;
        check("a failing first grow returns false", !grow(p, cap, 16, err));
        check("a failing first grow leaves the pointer null and the counter alone", p == nullptr && cap == 7);
        check("a failing first grow releases nothing", pool.release_calls == 0 && pool.live.empty());
    }

    std::printf("%d checks, %d failures\n", checked, fails);
    return fails ? 1 : 0;
}