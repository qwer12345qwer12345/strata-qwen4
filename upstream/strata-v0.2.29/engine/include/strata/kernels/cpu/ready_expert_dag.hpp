#pragma once
#include "strata/platform/cpu_relax.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace strata::kernels::cpu {
// Epoch-local intrusive stacks: every tile has a unique, preallocated slot.
// A slot is published once and never recycled within an epoch (no ABA on a
// removed node). A producer publishes an entire Down chain in one CAS.
class ReadyExpertDag {
public:
    enum class Kind { Gu, Quant, Down };
    struct Task { Kind kind; int expert; int part; };
    static constexpr int max_experts = 96, max_groups = 4;
    // Two phases of <=4096 requested tiles, rounded up per expert, plus Quant.
    static constexpr int capacity = 2 * 4096 + 3 * max_experts;
    ReadyExpertDag() : nodes_(new Node[capacity]) {}
    // Called only by the host between epochs, after all participants returned.
    void reset(int experts, int gu, int down, int groups,
               std::chrono::microseconds spin = std::chrono::milliseconds(20)) {
        if (experts < 0 || experts > max_experts || gu <= 0 || down <= 0 ||
            groups < 1 || groups > max_groups || int64_t(experts) * (int64_t(gu) + 1 + down) > capacity)
            throw std::length_error("ready DAG capacity exceeded");
        groups_ = groups; gu_ = gu; down_ = down; stride_ = gu + 1 + down;
        spin_ = spin;
        for (auto& q : queues_) q.head.store(-1, std::memory_order_relaxed);
        for (int e = experts - 1; e >= 0; --e) {
            left_[e].count.store(gu, std::memory_order_relaxed);
            const int base = e * stride_;
            for (int p = 0; p < gu; ++p) nodes_[base+p].task = {Kind::Gu,e,p};
            nodes_[base+gu].task = {Kind::Quant,e,0};
            for (int p = 0; p < down; ++p) nodes_[base+gu+1+p].task = {Kind::Down,e,p};
            auto& head = queues_[e % groups_].head;
            for (int p = 0; p+1 < gu; ++p) nodes_[base+p].next = base+p+1;
            nodes_[base+gu-1].next = head.load(std::memory_order_relaxed);
            head.store(base, std::memory_order_relaxed);
        }
        remaining_.store(experts * stride_, std::memory_order_relaxed);
    }
    bool take(int home, Task& task) {
        using Clock = std::chrono::steady_clock;
        if (try_take(home, task)) return true;
        if (!remaining_.load(std::memory_order_acquire)) return false;
        const auto until = Clock::now() + spin_;
        unsigned spins = 0;
        for (;;) {
            if (spin_.count() > 0 && (++spins & 31u) != 0) {
                strata_cpu_pause();
                if (try_take(home, task)) return true;
                if (!remaining_.load(std::memory_order_acquire)) return false;
                continue;
            }
            if (spin_.count() > 0 && Clock::now() < until) continue;
            // Snapshot BEFORE rechecking work/completion. A release publication
            // racing this scan either becomes visible or changes the sequence;
            // atomic::wait cannot sleep through that change.
            const auto seq = event_.load(std::memory_order_acquire);
            if (try_take(home, task)) return true;
            if (!remaining_.load(std::memory_order_acquire)) return false;
            event_.wait(seq, std::memory_order_acquire);
        }
    }
    void finish(Task task) {
        const int base = task.expert * stride_;
        bool published = false;
        // acq_rel RMW chain joins ALL GU producers, not just the last writer.
        if (task.kind == Kind::Gu && left_[task.expert].count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            push(task.expert % groups_, base+gu_, base+gu_);
            published = true;
        } else if (task.kind == Kind::Quant) {
            const int first = base+gu_+1, last = first+down_-1;
            for (int i = first; i < last; ++i) nodes_[i].next = i+1;
            push(task.expert % groups_, first, last);
            published = true;
        }
        const bool done = remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1;
        if (published || done) {
            event_.fetch_add(1, std::memory_order_release);
            event_.notify_all(); // libstdc++ avoids futex wake when no waiter exists
        }
    }
private:
    struct Node { Task task; int next; };
    struct alignas(64) Queue { std::atomic<int> head{-1}; };
    struct alignas(64) Counter { std::atomic<int> count{0}; };
    static_assert(std::atomic<int>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free);
    void push(int group, int first, int last) {
        auto& head = queues_[group].head;
        int old = head.load(std::memory_order_acquire);
        do { nodes_[last].next = old; }
        while (!head.compare_exchange_weak(old, first, std::memory_order_acq_rel, std::memory_order_acquire));
    }
    bool try_take(int home, Task& task) {
        const int left = remaining_.load(std::memory_order_acquire);
        if (!left || (home > 0 && left <= 8)) return false; // P-group tail preference
        for (int offset = 0; offset < groups_; ++offset) {
            auto& head = queues_[(home + offset) % groups_].head;
            int old = head.load(std::memory_order_acquire);
            while (old >= 0) {
                const int next = nodes_[old].next; // immutable after publication
                if (head.compare_exchange_weak(old, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    task = nodes_[old].task;
                    return true;
                }
            }
        }
        return false;
    }
    std::unique_ptr<Node[]> nodes_;
    std::array<Queue,max_groups> queues_;
    std::array<Counter,max_experts> left_;
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<uint32_t> event_{0};
    int groups_ = 1, gu_ = 0, down_ = 0, stride_ = 0;
    std::chrono::microseconds spin_{20000};
};
} // namespace strata::kernels::cpu
