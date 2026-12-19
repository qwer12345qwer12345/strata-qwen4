// tools/vision/own/pin_buf.h - the host-pinned buffer's growth invariant, kept out of the GPU source so a CPU build can test it.
//
// VitGpu keeps two pinned host buffers across frame groups: the group's patch matrix and the projector's output rows.  Pinned memory
// lets cudaMemcpyAsync use the DMA engine, and keeping the buffers means a video's groups reuse them instead of allocating per group.
// Two rules make that safe, and vit_gpu.cu broke both before this header existed:
//
//   - The capacity counter and the pointer must never disagree.  pin_alloc() was handed the member's counter but a fresh local pointer,
//     so on the second frame group - same patch count, so cap >= n - it returned true without writing the pointer, and the caller wrote
//     the patch matrix through a null pointer.  A video's groups all have the same patch count, so this hit every GPU video after its
//     first group.  The pointer is now the member the counter belongs to, and the fast path also checks the pointer.
//   - A failed allocation must leave no dangling pointer.  The old buffer was freed and the caller's pointer still referred to it, so a
//     retry and the destructor each freed it a second time.
//
// Alloc and Release are injected so the invariant is checkable without a GPU: test_pin_buf.cpp drives it with a counting allocator.
#pragma once

#include <cstddef>
#include <string>

namespace strata_vit {

// Grows *p so it holds at least n elements of elem bytes.  -> true when it does.  On failure *p is null and cap is unchanged, so neither
// a retry nor the destructor can free the same buffer twice; alloc sets err when it returns false.
template <class Alloc, class Release>
bool pin_grow(void*& p, size_t& cap, size_t n, size_t elem, Alloc&& alloc, Release&& release, std::string& err) {
    if (cap >= n && p != nullptr) return true;
    if (p != nullptr) { release(p); p = nullptr; }
    void* q = nullptr;
    if (!alloc(q, n * elem, err)) return false;
    p = q;
    cap = n;
    return true;
}

}  // namespace strata_vit