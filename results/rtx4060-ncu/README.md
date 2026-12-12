Nsight Compute 2024.3.2 profiles of the five kernel tests, versions 1 and 2, on the RTX 4060 PC, 8 Dec 2026
(commit `0e99dd1`, Release build without `-DCHECK`; machine in `results/rtx4060-20261206-160700/hardware.txt`).
One launch of each kernel is profiled. The exact command is the first line of each `.txt`, for example:

    ncu --set full -k regex:^attention_forward_kernel$ --launch-count 1 bin\Release\attention_forward_test.exe --gtest_filter=*V1

`.ncu-rep` is the full report (open it in Nsight Compute); `.txt` has the printed sections and, at the end, the
Speed Of Light and Launch Statistics metrics as CSV. Reading the counters needs administrator access to the GPU
performance counters. Times under the profiler differ from the timings in the report (fixed clocks, cold caches).
