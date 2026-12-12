# Project 2 — CUDA transformer inference kernels

Starter kit for the second project of the Computação Paralela course.mofi

The project has two parts:

1. **Kernels (`src/project/`)**: implement the CUDA kernels for the five
   operations of a GPT-2-style transformer block (GELU, residual add,
   LayerNorm, softmax and causal multi-head attention), starting with a
   correct version and then optimizing it step by step.
2. **Pipeline (`src/assemble/`)**: optimize the end-to-end forward pass of
   one transformer block (`block_forward.cu`), which chains your kernels
   with cuBLAS matrix multiplications.

## Requirements

* NVIDIA GPU: you may use the cluster or your own hardware (if you have an NIVIDIA card).
* CUDA Toolkit
* C++ compiler
* CMake 3.18 or higher

## Installation

Clone the Google Test repository

```
git submodule update --init
```

and launch the compilation via Cmake.

## Layout

```
include/
  project.h            launcher declarations for the kernels you implement + CUDA_CHECK + check_tensor
  reference.h          CPU reference implementations (the correctness oracle)
  linear_forward.h     cuBLAS and CPU linear layer (y = x @ W^T), provided
  rng.h                seeded random-tensor filler
src/
  project/             <-- YOUR KERNELS
    gelu_forward.cu        warm-up
    residual_forward.cu    warm-up
    layernorm_forward.cu   required
    softmax_forward.cu     required
    attention_forward.cu   required, the project's centerpiece
  assemble/            <-- YOUR PIPELINE OPTIMIZATION
    block_forward.cu       one pre-LN transformer block, GPU vs. CPU reference
    linear_forward.cu      cuBLAS linear layer (provided, do not modify)
  reference/
    reference.cpp          CPU implementations of every op (do not modify)
    dump_test_case.cpp     dumps fixed-seed test cases for reference validation
  common/
    check_tensor.cpp       tensor comparison helper used by tests and pipeline
    rng.cpp                random filler
test/                  Google Test harnesses, one per kernel (correctness + timing)
third_party/           Google Test (see Building)
CMakeLists.txt
```

Files you are expected to modify: everything in `src/project/`,
`src/assemble/block_forward.cu`, and the test files in `test/` (to add test
cases for your new kernel versions). Do **not** change the CPU reference
(`src/reference/`), `include/reference.h`, or the launcher signatures in
`include/project.h`: the tests and the pipeline depend on them.

## Part 1 — Kernels (`src/project/`)

Each `.cu` file in `src/project/` contains:

- one or more `__global__` kernels, and
- a host **launcher** function (declared in `include/project.h`) that takes
  a `version` number and dispatches to the corresponding kernel with its
  launch configuration.

The kernels are provided as **empty stubs** wired to `version 1`. Your work:

1. **Version 1: a correct, simple implementation.** Fill in the stub so
   that it matches the CPU reference in `src/reference/reference.cpp`.
   Keep it simple (e.g. one thread per element or per row); this is your
   baseline.
2. **Versions 2, 3, …: optimized implementations.** Add each new kernel as
   a new `case` in the launcher's `switch`, keeping the earlier versions so
   they can be compared. Each version should be motivated by what you
   measured on the previous one (memory coalescing, shared memory, warp
   shuffles, occupancy and block size, kernel fusion, tiling, …).

All pointers given to the launchers are **device pointers**. Data layouts:

| Op | Shapes | Notes |
|----|--------|-------|
| `gelu_forward` | `N` floats | GPT-2 tanh approximation |
| `residual_forward` | `N` floats | `out = a + b` |
| `layernorm_forward` | `[rows, C]`, weight/bias `[C]` | per-row normalization, `eps = 1e-5` |
| `softmax_forward` | `[rows, C]` | numerically stable (subtract row max) |
| `attention_forward` | q, k, v, out: `[B, T, NH, HS]` (= `[B, T, C]`, `C = NH*HS`) | causal: position `t` only attends to positions `<= t`; scale `1/sqrt(HS)`. `T` must not exceed `MAX_T` in `attention_forward.cu` |

The reference model sizes used by the tests and the pipeline are
`B = 8, T = 128, C = 256, NH = 4, HS = 64`.

### Testing a kernel

Every kernel has a Google Test harness in `test/<op>_test.cu`. It fills
random inputs with a fixed seed, runs the CPU reference and your kernel,
compares the results (`check_tensor`, tolerance 1e-3, or 1e-4 for the
residual add) and then times 100 launches with `cudaEvent`s:

```
version 1: 0.1234 ms/launch (avg over 100)
```

Only `version 1` has a test case out of the box. When you add a version,
add the corresponding test case at the bottom of the test file, e.g.:

```cpp
TEST(LayernormForward, V2) {
    constexpr auto version = 2;
    layernorm_forward_test(version);
}
```

## Part 2 — Pipeline (`src/assemble/block_forward.cu`)

`block_forward.cu` runs one pre-LN, GPT-2-style transformer block:

```
x -> LN1 -> QKV projection (cuBLAS) -> split Q/K/V -> attention
  -> output projection (cuBLAS) -> residual add (+x)
  -> LN2 -> FFN1 (cuBLAS) -> GELU -> FFN2 (cuBLAS) -> residual add
```

The same computation is run on the CPU with the reference functions and the
two outputs are compared (tolerance 2e-2, looser than the per-kernel tests
because floating-point error accumulates across the chain).

```
./bin/block_forward [version] [gpu|cpu]
```

- `version` (default 1): the kernel version passed to every launcher.
- `gpu` (default): runs one untimed warm-up pass, then times 10 GPU forward
  passes with `cudaEvent`s and prints the average. Only the forward pass is
  timed (input already on the device to output on the device), without
  allocation, host-device transfers or the CPU check. The output is then
  compared with the CPU reference (not timed).
- `cpu`: times one pass of the CPU reference chain, the baseline for your
  speedups (`version` is ignored).

```sh
./bin/block_forward 1 gpu   # every op uses its version 1 kernel
./bin/block_forward 2 gpu   # every op uses its version 2 kernel
./bin/block_forward 1 cpu   # CPU baseline
```

The given pipeline is deliberately straightforward: one kernel launch per
op, an intermediate buffer for every step, and three `cudaMemcpy2D` calls
to split the QKV projection into separate Q, K and V buffers. Your task is
to **optimize the forward pass as a whole**, beyond plugging in your best
kernels, and report the speedup of each change with the timing that
`block_forward` prints. Things worth investigating:

- choosing the best version of each kernel (they need not share a number);
- avoiding the Q/K/V split copies (e.g. let attention read the interleaved
  `[rows, 3*C]` QKV buffer directly);
- fusing consecutive operations (e.g. residual add + LayerNorm, or GELU
  into the FFN path) to save kernel launches and global-memory round trips;
- reusing intermediate buffers;
- overlapping independent work with CUDA streams, or reducing launch
  overhead with CUDA Graphs;

`linear_forward_cublas` (in `src/assemble/linear_forward.cu`) is provided
and is not part of the optimization work; use it for every matrix
multiplication. The end-to-end result must still pass the comparison with
the CPU reference.

## Building

Requirements: CMake ≥ 3.18, a CUDA 11.x toolkit (with cuBLAS) and a C++
compiler. Google Test is not included in the repository; clone it into
`third_party/` once:

```sh
git clone --depth 1 https://github.com/google/googletest.git third_party/googletest
```

Then configure and build (the GPU architecture is detected automatically):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build                         # the five kernel tests
cmake --build build --target block_forward  # the assembled pipeline
```

Executables are written to `bin/`:

```sh
./bin/gelu_forward_test
./bin/residual_forward_test
./bin/layernorm_forward_test
./bin/softmax_forward_test
./bin/attention_forward_test
./bin/attention_forward_test --gtest_filter='*V2'   # run a single version
./bin/block_forward 2 gpu
```

`CUDA_CHECK` only checks errors when compiled with `-DCHECK`. While
developing, build with error checking on, then turn it off for the timing
runs:

```sh
cmake -S . -B build -DCMAKE_CUDA_FLAGS="-DCHECK" -DCMAKE_CXX_FLAGS="-DCHECK"
```

## Profiling

Nsight Compute and Nsight Systems do **not** support this GPU (Nsight
Compute requires Volta or newer; Nsight Systems GPU tracing starts at
Pascal). Use `nvprof` or the NVIDIA Visual Profiler (`nvvp`):

```sh
nvprof --print-gpu-trace ./bin/attention_forward_test
nvprof --metrics achieved_occupancy,gld_efficiency,gst_efficiency,dram_utilization \
       ./bin/attention_forward_test --gtest_filter='*V2'
nvprof ./bin/block_forward 2 gpu  # per-kernel time breakdown of the whole block
```

Combine these with the `cudaEvent` timings printed by the tests. The
deliverable is not just code that compiles: for each kernel version and
each pipeline change, report the measured effect (time and relevant
metrics) and explain why it improved, or why it did not.

## Our changes (group: Tomás Neves, Hugo Feteira)

- **Kernels:** every op has a `version 1` (simple) and a `version 2` (optimized) in its launcher;
  the V2 test cases are at the bottom of each `test/<op>_test.cu`. `src/project/block_reduce.cuh`
  holds the warp/block reductions shared by the version 2 kernels.
- **Pipeline:** `block_forward [version] [gpu|cpu] [pipeline]`. The third argument picks the
  pipeline optimization level, each adding to the previous one (default 4, all of them):
  `0` the given pipeline, `1` attention reads Q/K/V straight from the QKV buffer
  (`attention_forward_qkv`, `include/pipeline.h`), `2` fused residual add + LayerNorm2,
  `3` reused intermediate buffers, `4` the forward pass replayed as a CUDA Graph.
  The `block_forward` target is built with `--default-stream per-thread` so that level 4 can
  capture the kernel launches. Built without that flag, level 4 is not available and the default
  level becomes 3.
- **Measurements:** `scripts/bench.ps1` (Windows, Developer PowerShell for VS 2022) checks every
  test and pipeline level with `-DCHECK`, then times them without it and writes the medians to
  `results/<date-time>/summary.md`.
- **Streams:** `block_forward [version] gpu [pipeline] [S]`. With the fourth argument, `S` host threads
  each run 50 independent forward passes on their own stream, and the program prints the wall time per
  pass. Without it nothing changes.
- **Softmax version 3:** the online, single-pass form (`softmax_forward_kernel3`, test `V3`). It is slower
  than version 2 for rows of 128, so the pipeline keeps version 2.
- **CPU reference times:** every test prints `cpu: X ms/call` for the reference of its kernel (`test/cpu_time.h`).
- **Thread block sizes:** every launcher takes its block size from `tuned_block()`
  (`src/project/block_size.h`): the size chosen for the kernel, or the `COMPAR_BLOCK` environment
  variable when it is set (a multiple of 32 up to 1024). Attention version 2 has a fixed block of 8 warps.

### Reproducing the measurements of the report

Every number in the report was measured on one machine (GeForce RTX 4060, Ryzen 5 3600X, Windows 11,
CUDA 12.6, MSVC 19.30; see `results/rtx4060-20261206-160700/hardware.txt`). Each results folder has a
`README.md` with the date, the commit and the command.

| report | results folder | how to repeat |
|---|---|---|
| Tables 1 and 5 (kernel and forward-pass times), correctness | `results/rtx4060-20261206-160700/` | Windows: `powershell -ExecutionPolicy Bypass -File scripts\bench.ps1`. Linux: `python3 scripts/bench.py` |
| Table 1 (CPU column), Table 4 (streams), softmax version 3, load/store counters | `results/extras-20261212-133538/` | Windows: `powershell -ExecutionPolicy Bypass -File scripts\extras.ps1` |
| Table 2 (Nsight Compute) | `results/rtx4060-ncu/` | `ncu --set full -k regex:^<kernel>$ --launch-count 1 <test> --gtest_filter=*V1` (and `*V2`); the command is the first line of each `.txt` |
| Table 3 (thread block sizes) | `results/block-sweep/` | Windows: `scripts\block_sweep.ps1`. Linux: `python3 scripts/block_sweep.py` |

The scripts first build with `-DCHECK` and stop if any test or pipeline level fails, then time 5
interleaved rounds and write the medians to `summary.md`. Times change from run to run and from GPU to
GPU (kernels under 0.03 ms vary by tens of percent), so a new run reproduces the correctness results
and the ratios, and the absolute times only on the same hardware. `scripts/bench.py` was written
after the measurements and has not been run on a GPU by us; the Windows scripts produced the results
in this repository. The project was built and measured with CUDA 12.6 only.

The report is `report/report.pdf` (source `report/report.tex`). It was compiled with the `acmart`
class of TeX Live 2026 (v2.22): the `acmart.cls` in `report/` (v1.88) stops with a `hyperxmp` error
on current TeX Live.
