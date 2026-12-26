#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace loyal {
// Single session. Queue memory is pinned and already excluded from budget.
// Keep idle descriptors mapped until current demand actually requires space.
template <class Buffer, class Set, class Needed, class Drain>
void resident(const Set &buffers, size_t budget, uint64_t seq, Needed needed, Drain drain) {
    size_t demand = 0, idle = 0;
    std::vector<Buffer *> victims, missing;
    for (auto *b : buffers) {
        if (b->pinned)
            continue;
        if (needed(b)) {
            if (b->size() > budget - demand)
                throw std::runtime_error("batch exceeds FastRPC mapping budget");
            demand += b->size();
            b->last_used = seq;
            if (!b->mapped)
                missing.push_back(b);
        } else if (b->mapped) {
            idle += b->size();
        }
    }
    if (idle > budget - demand) {
        // The steady-state path needs no victim list or allocation.
        for (auto *b : buffers)
            if (!b->pinned && b->mapped && !needed(b))
                victims.push_back(b);
        std::sort(victims.begin(), victims.end(), [](auto *a, auto *b) {
            return a->last_used != b->last_used ? a->last_used < b->last_used : a->size() > b->size();
        });
        drain();
        for (auto *b : victims) {
            if (idle <= budget - demand)
                break;
            b->unmap();
            idle -= b->size();
        }
    }
    std::sort(missing.begin(), missing.end(), [](auto *a, auto *b) { return a->size() > b->size(); });
    for (auto *b : missing)
        b->mmap();
}
} // namespace loyal
