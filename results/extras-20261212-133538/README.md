# Extra measurements, RTX 4060, 12 Dec 2026

- Commit measured: `cb7ed9c` (`commit.txt`). The results were committed on top of it in `4bf5852`.
- Machine: `hardware.txt`. It is the same PC as `results/rtx4060-20261206-160700/`.
- Command: `powershell -ExecutionPolicy Bypass -File scripts\extras.ps1` (5 rounds).
- Correctness: the `-DCHECK` build passes everything: 73 PASS, 0 FAIL (`correctness.txt`). This
  covers the 5 tests (Softmax V1 to V3 included) and the 12 `block_forward` streams runs, each with
  one PASS per stream.
- `summary.md` and `results.csv`: medians of 5 interleaved rounds, built without `-DCHECK`.
  - `cpu`: the CPU reference of each test, averaged over 5 calls after one untimed call. Each test
    case prints one, so the count is 10 or 15.
  - `block_forward <v> gpu <pipeline> <S>`: S host threads, each with its own stream, run 50
    independent forward passes each. The number is the wall time per forward pass. S = 1 is the
    baseline with the same method, which differs from `bench.ps1` (CUDA events, 10 passes).
- `ncu-ldst-*.csv` and `.ncu-rep`: global load/store counters of the GELU and Residual kernels, V1
  and V2, from `ncu --metrics ... -k regex:^<kernel>$ --launch-count 1`. Two metrics are missing
  from the CSV: `l1tex__t_requests_pipe_lsu_mem_global_op_{ld,st}.sum`. ncu 2024.3.2 cannot print
  them in the pt-PT locale ("bad conversion"). They are in the `.ncu-rep` files.
  `smsp__sass_inst_executed_op_global_{ld,st}` gives the same count: one request per warp-level
  instruction.
- The kernel times in this run differ from `rtx4060-20261206-160700` by up to about 0.005 ms for
  the fastest kernels (GELU, Residual). The tables of the report keep the earlier run.
