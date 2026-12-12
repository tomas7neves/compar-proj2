// Times the CPU reference of a kernel test, for the three-way comparison
// (CPU reference, version 1, version 2) of the report.
#ifndef COMPAR2627_CPU_TIME_H
#define COMPAR2627_CPU_TIME_H

#include <chrono>
#include <cstdio>

// Runs `f` (which the caller has already run once, so the output pages are
// touched) `reps` more times and prints the average time per call.
template <typename F>
static void print_cpu_time(F f, const int reps = 5) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) f();
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    printf("cpu: %.4f ms/call (avg over %d)\n", ms, reps);
}

#endif //COMPAR2627_CPU_TIME_H
