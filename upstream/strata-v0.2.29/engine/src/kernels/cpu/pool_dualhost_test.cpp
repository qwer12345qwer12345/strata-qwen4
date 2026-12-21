// src/kernels/cpu/pool_dualhost_test.cpp - issue #29: TWO host threads in the pool at once, fused phases on.
//
// The production profile (run-production.json env): STRATA_POOL_FUSE_PHASES=1, STRATA_POOL_PE_WEIGHT=1.33 (the
// orchestrator on), STRATA_POOL_HOST_JOIN=0, static slices (generate.cpp's set_static_slices(true)), 19 workers.
// Two host threads then enter the pool concurrently all the time: a decode drain and a batched-prefill layer -
// both renamed `strata-doorbell` by pool.cpp's thread_local naming - plus fire-and-forget prefetch_next batches.
//
// PRE-FIX this livelocks: `wait_parked` is a point-in-time check, not a mutex.  Two hosts can BOTH pass
// "parked == n" in the same instant (the workers are still in their 20 ms spin-park or asleep) and then
// interleave prepare()/begin_batch()/publish(): `epoch_` skips two values, `done_`/`head_` are overwritten, the
// fused barrier's arrival counters are reused across the two batches without a reset, and one worker ends up in
// `PhaseArrival::wait` with `arrived != total` - an unbounded R-state spin (pool.cpp:91).  The other workers
// finish (their `done` overshoots, and `wait_done`'s `>=` lets both hosts through), `parked` sticks at n-1, and
// the other host spins in `wait_parked` until `kStall` (60 s) aborts the process.  That is the 2026-12-21
// production coredump: 18 workers parked, 1 in `drain`, the `strata-doorbell` host in `wait_parked` for 60 s.
//
// POST-FIX (ExpertPool::host_mu_, recursive: run_split_multi() chunks through the public run_split()) the host
// entries serialize; this test then runs forever-clean: every round's outputs are bitwise the single-host
// reference (the pool's determinism contract, OWN-2A), so a lost, duplicated, torn or stale job fails it.
//
//   pool_dualhost_test [rounds] [--workers=N] [--experts=N] [--spin-us=US] [--bench]
//     rounds    concurrent rounds per host (default 2000; the acceptance run is >= 5000)
//     --bench   single-host sequential timing mode (no concurrency, no checks): the pre/post-fix latency compare
//
//   exit 0 ok / skipped; 3 HANG (watchdog: no beat for 15 s - pre-fix this is the reproduction);
//   4 wrong bits (pre-fix this is also a reproduction: a torn or stale write); other: error.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

static void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main(int argc, char** argv) {
    int rounds = 2000;
    int workers = 2;
    int experts = 8;             // total across both hosts (each host gets its own disjoint slice)
    int spin_us = -1;            // <0: the production default (20 ms spin-park, like a decode loop)
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") bench = true;
        else if (a.rfind("--workers=", 0) == 0) workers = std::max(1, std::atoi(a.c_str() + 10));
        else if (a.rfind("--experts=", 0) == 0) experts = std::max(2, std::atoi(a.c_str() + 10) & ~1);
        else if (a.rfind("--spin-us=", 0) == 0) spin_us = std::atoi(a.c_str() + 11);
        else if (!a.empty() && a[0] >= '0' && a[0] <= '9') rounds = std::max(1, std::atoi(a.c_str()));
        else { std::fprintf(stderr, "usage: pool_dualhost_test [rounds] [--workers=N] [--experts=N] [--spin-us=US] [--bench]\n"); return 2; }
    }
    if (experts > cpu::ExpertPool::kMaxSplitMulti) experts = cpu::ExpertPool::kMaxSplitMulti;
    // its activation quantiser is the AVX one at least (act_quant_any); the prefetch router needs AVX2
    if (!cpu::cpu_avx1_ok()) { std::printf("pool_dualhost_test: no AVX on this CPU, skipped\n"); return 0; }
    const bool pf_ok = cpu::cpu_avx2_ok();

    // The production profile, read once by the pool's function-local statics: set BEFORE any pool call.
    put_env("STRATA_POOL_FUSE_PHASES", "1");
    put_env("STRATA_POOL_PE_WEIGHT", "1.33");
    put_env("STRATA_POOL_HOST_JOIN", "0");
    if (spin_us >= 0) put_env("STRATA_POOL_SPIN_US", std::to_string(spin_us).c_str());

    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cpu::H, cpu::FF, f, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> blob(f.bytes);
    {   // one synthetic Q4_0 expert, shared by every job (the race is about pool state, not the weights)
        std::vector<float> weights((size_t) cpu::H * cpu::FF);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = 0.02f * std::sin((float) i * 0.17f);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data(), 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.up_off, 0, cpu::FF, cpu::H, nullptr);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), blob.data() + f.down_off, 0, cpu::H, cpu::FF, nullptr);
    }
    std::vector<std::vector<uint8_t>> act(cpu::MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<cpu::ActQ> qact(cpu::MAXT);
    std::vector<float> x(cpu::H);
    for (int t = 0; t < cpu::MAXT; ++t) {
        for (int i = 0; i < cpu::H; ++i) x[i] = std::sin((float) (i + 13 * t) * 0.031f);
        cpu::native_quant_act(f, x.data(), act[t].data());
        cpu::act_quant_any(x.data(), cpu::H, qact[t]);
    }

    // The single-host reference: the default (claim/dep) partition is the arithmetic reference, and the fused
    // static-slice path is bitwise it (pool_tasks_test's static-slice check, OWN-2A).  Same jobs, same inputs.
    std::vector<cpu::ExpertJobMulti> ref_jobs((size_t) experts);
    std::vector<float> ref((size_t) experts * cpu::MAXT * cpu::H, 0.0f);
    for (int e = 0; e < experts; ++e) {
        ref_jobs[e].blob = blob.data();
        ref_jobs[e].nt = 2;
        for (int t = 0; t < ref_jobs[e].nt; ++t) {
            ref_jobs[e].nact[t] = act[t].data();
            ref_jobs[e].act[t] = &qact[t];
            ref_jobs[e].out[t] = ref.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
        }
    }
    {
        cpu::ExpertPool baseline(2, false);
        baseline.run_split_multi_native(f, ref_jobs.data(), experts);
    }
    for (float v : ref) if (!std::isfinite(v)) { std::fprintf(stderr, "reference is not finite\n"); return 1; }

    // The prefetch description for host B's interleaved fire-and-forget batches (the production mix).
    const int ne = experts;
    std::vector<uint16_t> router((size_t) ne * cpu::H);
    for (size_t i = 0; i < router.size(); ++i) router[i] = (uint16_t) (0x3c00u + (uint16_t) ((i * 2654435761u) >> 24));
    std::vector<int32_t> res((size_t) ne, -1);
    for (int e = 0; e < ne; e += 3) res[(size_t) e] = 0;
    std::vector<float> px(2 * (size_t) cpu::H);
    for (size_t i = 0; i < px.size(); ++i) px[i] = std::cos((float) i * 0.017f);
    cpu::ExpertPool::L3Prefetch q;
    q.router = router.data();
    q.n_embd = cpu::H;
    q.n_expert = ne;
    q.nt = 2;
    q.k = 10;
    q.top = 2;
    q.fmt = f;
    q.blob = [&](int) { return (const uint8_t*) blob.data(); };

    constexpr float SENTINEL = -1.2345e33f;
    const int half = experts / 2;

    if (bench) {   // single-host sequential timing: the host_mu_ overhead against the unfixed binary
        cpu::ExpertPool pool(workers, false, true, cpu::PoolAffinity::All, 0);
        pool.set_static_slices(true);
        std::vector<cpu::ExpertJobMulti> jobs((size_t) experts);
        std::vector<float> out((size_t) experts * cpu::MAXT * cpu::H, SENTINEL);
        for (int e = 0; e < experts; ++e) {
            jobs[e].blob = blob.data();
            jobs[e].nt = 2;
            for (int t = 0; t < jobs[e].nt; ++t) {
                jobs[e].nact[t] = act[t].data();
                jobs[e].act[t] = &qact[t];
                jobs[e].out[t] = out.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
            }
        }
        std::vector<double> ms((size_t) rounds);
        for (int r = 0; r < rounds; ++r) {
            for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                std::fill(job.out[t], job.out[t] + cpu::H, SENTINEL);
            const auto t0 = std::chrono::steady_clock::now();
            pool.run_split_multi_native(f, jobs.data(), experts);
            ms[(size_t) r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::sort(ms.begin(), ms.end());
        double mean = 0; for (double v : ms) mean += v;
        mean /= (double) rounds;
        std::printf("pool_dualhost_test bench: %d rounds, %d workers, %d experts: mean %.3f ms, p50 %.3f, p95 %.3f\n",
                    rounds, workers, experts, mean, ms[(size_t) (rounds / 2)], ms[(size_t) (rounds * 95 / 100)]);
        return 0;
    }

    cpu::ExpertPool pool(workers, false, true, cpu::PoolAffinity::All, 0);
    pool.set_static_slices(true);
    if (!pool.static_slices()) { std::fprintf(stderr, "set_static_slices did not take\n"); return 1; }
    std::printf("pool_dualhost_test: %d rounds x 2 hosts, %d workers, %d experts (%d+%d), fused+static slices\n",
                rounds, workers, experts, half, experts - half);
    std::fflush(stdout);

    // The watchdog: a round that does not complete within 15 s is the pre-fix livelock (the pool's own kStall
    // abort would take 60 s; this fires first and prints the pool's state).
    std::atomic<long long> beat{0};
    std::atomic<bool> finished{false};
    std::thread dog([&] {
        long long last = -1;
        auto since = std::chrono::steady_clock::now();
        while (!finished.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const long long b = beat.load();
            const auto now = std::chrono::steady_clock::now();
            if (b != last) { last = b; since = now; continue; }
            if (now - since > std::chrono::seconds(15)) {
                std::printf("\npool_dualhost_test: HANG - beat %lld has not moved for 15 s (issue #29 livelock)\n", b);
                std::fflush(stdout);
                pool.diag(stderr);
                std::_Exit(3);
            }
        }
    });

    std::atomic<int> bad{0};
    const auto host_loop = [&](int id) {
        const int lo = id == 0 ? 0 : half;
        const int n = id == 0 ? half : experts - half;
        std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
        std::vector<float> out((size_t) n * cpu::MAXT * cpu::H, SENTINEL);
        for (int e = 0; e < n; ++e) {
            jobs[e].blob = blob.data();
            jobs[e].nt = 2;
            for (int t = 0; t < jobs[e].nt; ++t) {
                jobs[e].nact[t] = act[t].data();
                jobs[e].act[t] = &qact[t];
                jobs[e].out[t] = out.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
            }
        }
        for (int r = 0; r < rounds && bad.load() == 0; ++r) {
            for (const auto& job : jobs) for (int t = 0; t < job.nt; ++t)
                std::fill(job.out[t], job.out[t] + cpu::H, SENTINEL);
            if (id == 1 && pf_ok && (r % 7) == 3) pool.prefetch_next(q, px.data(), res.data());
            pool.run_split_multi_native(f, jobs.data(), n);
            for (int e = 0; e < n && bad.load() == 0; ++e) {
                const float* reff = ref.data() + ((size_t) (lo + e) * cpu::MAXT) * cpu::H;
                for (int t = 0; t < jobs[e].nt; ++t) {
                    const float* got = jobs[e].out[t];
                    for (int i = 0; i < cpu::H; ++i) {
                        if (got[i] == SENTINEL || !std::isfinite(got[i]) || got[i] != reff[(size_t) t * cpu::H + i]) {
                            std::fprintf(stderr, "pool_dualhost_test: MISMATCH host %d round %d expert %d token %d "
                                                 "idx %d: got %.9g want %.9g (pre-fix race: lost/torn/stale write)\n",
                                         id, r, lo + e, t, i, (double) got[i], (double) reff[(size_t) t * cpu::H + i]);
                            bad.fetch_add(1);
                            break;
                        }
                    }
                }
            }
            beat.fetch_add(1);
            if ((r % 500) == 499) { std::fprintf(stderr, "dualhost: host %d round %d\n", id, r + 1); std::fflush(stderr); }
        }
    };
    std::thread ha(host_loop, 0), hb(host_loop, 1);
    ha.join();
    hb.join();
    finished.store(true);
    dog.join();
    if (bad.load() != 0) { std::printf("pool_dualhost_test: FAIL (%d mismatches)\n", bad.load()); return 4; }
    std::printf("pool_dualhost_test: OK - %d rounds x 2 hosts, 0 hangs, 0 mismatches\n", rounds);
    return 0;
}