#include "strata/kernels/cpu/ready_expert_dag.hpp"
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>
using strata::kernels::cpu::ReadyExpertDag;
static void check(bool ok) { if (!ok) std::abort(); }
// Force the ready set empty while a producer owns the only GU tile.
// Both the spin-first and expired-spin atomic-wait paths must make progress.
static void publication_race(std::chrono::microseconds spin) {
    using namespace std::chrono_literals;
    ReadyExpertDag dag;
    for (int i = 0; i < 20; ++i) {
        dag.reset(1,1,16,1,spin);
        ReadyExpertDag::Task held;
        check(dag.take(0,held) && held.kind == ReadyExpertDag::Kind::Gu);
        float gu = 0, quant = 0;
        std::vector<float> out(16);
        std::atomic<int> entered{0};
        std::vector<std::thread> workers;
        for (int w = 0; w < 24; ++w) workers.emplace_back([&] {
            entered.fetch_add(1,std::memory_order_relaxed);
            ReadyExpertDag::Task t;
            while (dag.take(0,t)) {
                if (t.kind == ReadyExpertDag::Kind::Quant) quant = gu * 2.f;
                else { check(t.kind == ReadyExpertDag::Kind::Down); out[t.part] = quant + t.part; }
                dag.finish(t);
            }
        });
        while (entered.load(std::memory_order_relaxed) != 24) std::this_thread::yield();
        if (i % 2) std::this_thread::sleep_for(1ms);
        gu = 3.25f;
        dag.finish(held);
        for (auto& w : workers) w.join();
        for (int p = 0; p < 16; ++p) check(out[p] == 6.5f + p);
    }
}
// Reuse the same nodes at quiescent epoch boundaries with a persistent team.
static void persistent_epochs() {
    ReadyExpertDag dag;
    constexpr int workers = 24, rounds = 100, ne = 96, ng = 43, nd = 43;
    std::barrier start(workers+1), end(workers+1);
    std::vector<int> gu(ne*ng), quant(ne), out(ne*nd);
    std::vector<std::thread> team;
    for (int w = 0; w < workers; ++w) team.emplace_back([&,w] {
        for (int r = 0; r < rounds; ++r) {
            start.arrive_and_wait();
            ReadyExpertDag::Task t;
            while (dag.take(w%4,t)) {
                if (t.kind == ReadyExpertDag::Kind::Gu) gu[t.expert*ng+t.part] = r+t.expert+t.part;
                else if (t.kind == ReadyExpertDag::Kind::Quant) {
                    int sum = 0;
                    for (int p = 0; p < ng; ++p) sum += gu[t.expert*ng+p];
                    quant[t.expert] = sum;
                } else out[t.expert*nd+t.part] = quant[t.expert]+t.part;
                dag.finish(t);
            }
            end.arrive_and_wait();
        }
    });
    for (int r = 0; r < rounds; ++r) {
        dag.reset(ne,ng,nd,4,std::chrono::microseconds(r%2 ? 0 : 50));
        start.arrive_and_wait(); end.arrive_and_wait();
        for (int e = 0; e < ne; ++e) for (int p = 0; p < nd; ++p)
            check(out[e*nd+p] == ng*(r+e)+ng*(ng-1)/2+p);
    }
    for (auto& w : team) w.join();
}
int main() {
    ReadyExpertDag dag;
    unsigned long long tasks = 0;
    for (int round = 0; round < 200; ++round) {
        const int ne = 1 + round % 31, ng = 1 + round % 17, nd = 1 + round % 23;
        const int groups = 1 + round % 4, threads = 1 + round % 24;
        std::vector<float> gu(ne * ng), quant(ne), out(ne * nd), ref(ne * nd);
        std::vector<std::atomic<int>> seen(ne * (ng + 1 + nd));
        for (auto& v : seen) v.store(0);
        for (int e = 0; e < ne; ++e) {
            float sum = 0;
            for (int p = 0; p < ng; ++p) sum += (e + 1) * 0.125f + p * 0.03125f;
            for (int p = 0; p < nd; ++p) ref[e * nd + p] = sum * (p + 1);
        }
        dag.reset(ne, ng, nd, groups, std::chrono::microseconds(round % 2 ? 0 : 50));
        std::vector<std::thread> workers;
        for (int w = 0; w < threads; ++w) workers.emplace_back([&, w] {
            ReadyExpertDag::Task t;
            while (dag.take(w % groups, t)) {
                const int e = t.expert, p = t.part, base = e * (ng + 1 + nd);
                if ((e + p + w + round) % 7 == 0) std::this_thread::yield();
                if (t.kind == ReadyExpertDag::Kind::Gu) {
                    check(seen[base + p].fetch_add(1, std::memory_order_relaxed) == 0);
                    gu[e * ng + p] = (e + 1) * 0.125f + p * 0.03125f;
                } else if (t.kind == ReadyExpertDag::Kind::Quant) {
                    check(seen[base + ng].fetch_add(1, std::memory_order_relaxed) == 0);
                    float sum = 0;
                    for (int j = 0; j < ng; ++j) { check(seen[base + j].load(std::memory_order_relaxed) == 1); sum += gu[e * ng + j]; }
                    quant[e] = sum;
                } else {
                    check(seen[base + ng + 1 + p].fetch_add(1, std::memory_order_relaxed) == 0);
                    check(seen[base + ng].load(std::memory_order_relaxed) == 1);
                    out[e * nd + p] = quant[e] * (p + 1);
                }
                dag.finish(t);
            }
        });
        for (auto& w : workers) w.join();
        for (auto& v : seen) check(v.load(std::memory_order_relaxed) == 1);
        check(std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) == 0);
        tasks += seen.size();
    }
    publication_race(std::chrono::microseconds(0));
    publication_race(std::chrono::microseconds(50));
    persistent_epochs();
    std::cout << "publication races: 40 epochs, 24 threads; persistent team: 100 epochs, 835200 tasks, 24 threads\n";
    std::cout << "ready DAG: 200 epochs, " << tasks << " tasks, 1-24 threads, exact synthetic output\n";
}
