#pragma once

// A minimal fork-join loop over indexes for independent work items, used to
// spread per-function work (lifting, analysis) over the available cores.
// Header-only: workers are std::jthreads that pull indexes from a shared
// atomic counter, so uneven items balance themselves.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace taroo {

// Worker threads to use when the caller asks for `requested` (0: one per
// hardware thread).
inline unsigned thread_count(unsigned requested = 0) noexcept {
    if (requested != 0) return requested;
    return std::max(1u, std::thread::hardware_concurrency());
}

// Calls `body(i)` for every i in [0, count), spread over up to `threads`
// threads (0: one per hardware thread); the calling thread takes part.
// `body` must not throw.
template <class Body>
void parallel_for(std::size_t count, Body &&body, unsigned threads = 0) {
    std::size_t workers = std::min<std::size_t>(thread_count(threads), count);
    if (workers <= 1) {
        for (std::size_t i = 0; i < count; ++i) body(i);
        return;
    }
    std::atomic<std::size_t> next{0};
    auto work = [&] {
        for (std::size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) body(i);
    };
    std::vector<std::jthread> pool;
    pool.reserve(workers - 1);
    for (std::size_t t = 1; t < workers; ++t) pool.emplace_back(work);
    work();
}

} // namespace taroo
