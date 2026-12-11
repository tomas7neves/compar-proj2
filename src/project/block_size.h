// Thread block size of a launch, tunable without rebuilding.
//
// tuned_block(def) returns `def`, the size chosen for the kernel, unless the
// environment variable COMPAR_BLOCK holds a multiple of 32 between 32 and
// 1024; then it returns that value. scripts/block_sweep.py uses it to time
// every kernel with several block sizes. Without the variable nothing changes.

#ifndef COMPAR2627_BLOCK_SIZE_H
#define COMPAR2627_BLOCK_SIZE_H

#include <cstdlib>

static inline int tuned_block(const int def) {
    static const int env = [] {
        const char* s = std::getenv("COMPAR_BLOCK");
        return s ? std::atoi(s) : 0;
    }();
    return (env >= 32 && env <= 1024 && env % 32 == 0) ? env : def;
}

#endif //COMPAR2627_BLOCK_SIZE_H
