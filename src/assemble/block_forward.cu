// Pipeline for one pre-LN transformer block, GPT-2/llm.c style
// (causal self-attention, not a bidirectional/BERT-style encoder):
//
//   LN1 -> QKV projection (cuBLAS) -> attention -> output projection (cuBLAS)
//       -> residual add -> LN2 -> FFN (linear -> GELU -> linear, cuBLAS + gelu kernel)
//       -> residual add
//
// This links against the kernel launcher functions declared in
// project.h. Once you've implemented and validated your optimized kernels
// individually, swap them in here by changing the version argument.
//
// Usage: block_forward [version] [gpu|cpu] [pipeline] [streams]
//   version  kernel version passed to every launcher (default 1)
//   gpu      (default) time the GPU forward pass, then check its output
//            against the CPU reference chain (the check is not timed)
//   cpu      time the CPU reference chain only (the baseline for speedups)
//   pipeline pipeline optimization level, each one adding to the previous
//            (default PIPELINE_MAX, the fully optimized pipeline):
//              0  the given pipeline (three cudaMemcpy2D to split Q/K/V)
//              1  attention reads Q/K/V straight from the QKV buffer
//              2  residual add + LayerNorm2 fused into one kernel
//              3  intermediate buffers reused (smaller memory footprint)
//              4  the whole forward pass replayed as one CUDA Graph
//   streams  (gpu only, needs --default-stream per-thread) run that many
//            independent forward passes at once, one host thread and one
//            stream each, and report the throughput (see run_gpu_streams)

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "project.h"
#include "reference.h"
#include "rng.h"
#include "linear_forward.h"
#include "pipeline.h"
#include "../project/block_reduce.cuh"

// Model sizes (the assignment's reference model).
static constexpr int B = 8, T = 128, C = 256, NH = 4, HS = C / NH, FFN = 4 * C;
static constexpr int ROWS = B * T;
static constexpr float EPS = 1e-5f;

// Number of timed GPU forward passes (after one untimed warm-up pass,
// which absorbs one-off costs such as cuBLAS initialization).
static constexpr int GPU_REPS = 10;

// Level 4 captures the kernel launches into a CUDA Graph, which only works
// if they go to the per-thread default stream (CMakeLists.txt builds this
// target with --default-stream per-thread, which defines the macro below).
// Without it, the legacy default stream cannot be captured, so level 4 is
// left out and the default becomes level 3.
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
static constexpr int PIPELINE_MAX = 4;
#else
static constexpr int PIPELINE_MAX = 3;
#endif

// cuBLAS workspace set explicitly so the GEMMs can be captured into a CUDA Graph.
static constexpr std::size_t CUBLAS_WORKSPACE_BYTES = 32u << 20;

// Input and weights, shared by the GPU and CPU pipelines.
namespace {
struct Params {
    float *x;
    float *ln1_w, *ln1_b, *qkv_w, *attn_proj_w;
    float *ln2_w, *ln2_b, *ffn1_w, *ffn2_w;
};
}

static float *to_device(const float *h, std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static float *device_alloc(std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    return d;
}

static float *host_alloc(std::size_t n) {
    return static_cast<float*>(std::malloc(n * sizeof(float)));
}

// ----------------------------------------------------------------------
// Random, untrained input + weights. This checks the pipeline *computes
// the right thing*, not that it produces meaningful text; the same
// values are used on the GPU path and the CPU reference chain so the two
// are directly comparable.
// ----------------------------------------------------------------------
static Params make_host_params() {
    Params h{
        host_alloc(ROWS * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(3 * C * C),
        host_alloc(C * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(FFN * C),
        host_alloc(C * FFN)
    };

    fill_random(h.x, ROWS * C, -1.0f, 1.0f);
    fill_random(h.ln1_w, C, 0.8f, 1.2f);
    fill_random(h.ln1_b, C, -0.1f, 0.1f);
    fill_random(h.qkv_w, 3 * C * C, -0.1f, 0.1f);
    fill_random(h.attn_proj_w, C * C, -0.1f, 0.1f);
    fill_random(h.ln2_w, C, 0.8f, 1.2f);
    fill_random(h.ln2_b, C, -0.1f, 0.1f);
    fill_random(h.ffn1_w, FFN * C, -0.1f, 0.1f);
    fill_random(h.ffn2_w, C * FFN, -0.1f, 0.1f);
    return h;
}

static void free_host_params(const Params &h) {
    std::free(h.x);
    std::free(h.ln1_w);
    std::free(h.ln1_b);
    std::free(h.qkv_w);
    std::free(h.attn_proj_w);
    std::free(h.ln2_w);
    std::free(h.ln2_b);
    std::free(h.ffn1_w);
    std::free(h.ffn2_w);
}

// ----------------------------------------------------------------------
// GPU pipeline
// ----------------------------------------------------------------------

// Intermediate device buffers of the GPU forward pass. From pipeline
// level 3 on, buffers whose values are never alive at the same time share
// memory, so several fields point to the same allocation.
namespace {
struct GpuBuffers {
    float *ln1_out, *qkv, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
    float *owned[13];  // distinct allocations, freed once each
    std::size_t sizes[13];  // their sizes in floats
    int n_owned;
    std::size_t bytes;
};
}

static float *owned_alloc(GpuBuffers &b, std::size_t n) {
    float *p = device_alloc(n);
    b.sizes[b.n_owned] = n;
    b.owned[b.n_owned++] = p;
    b.bytes += n * sizeof(float);
    return p;
}

static GpuBuffers make_gpu_buffers(int level) {
    GpuBuffers b{};
    if (level < 3) {
        b.ln1_out = owned_alloc(b, ROWS * C);
        b.qkv = owned_alloc(b, ROWS * 3 * C);
        if (level == 0) {  // only the split copies need separate Q/K/V buffers
            b.q = owned_alloc(b, ROWS * C);
            b.k = owned_alloc(b, ROWS * C);
            b.v = owned_alloc(b, ROWS * C);
        }
        b.attn_out = owned_alloc(b, ROWS * C);
        b.attn_proj_out = owned_alloc(b, ROWS * C);
        b.resid1 = owned_alloc(b, ROWS * C);
        b.ln2_out = owned_alloc(b, ROWS * C);
        b.ffn1_out = owned_alloc(b, ROWS * FFN);
        b.gelu_out = owned_alloc(b, ROWS * FFN);
        b.ffn2_out = owned_alloc(b, ROWS * C);
        b.resid2 = owned_alloc(b, ROWS * C);
    } else {
        // ln1_out is dead after the QKV projection, attn_out after the
        // output projection, so LN1 -> attention -> LN2 share one buffer;
        // attn_proj_out is dead after the first residual, so FFN2 reuses
        // it; GELU runs in place on the FFN1 output.
        float *rows_c = owned_alloc(b, ROWS * C);
        b.ln1_out = b.attn_out = b.ln2_out = rows_c;
        b.qkv = owned_alloc(b, ROWS * 3 * C);
        b.attn_proj_out = b.ffn2_out = owned_alloc(b, ROWS * C);
        b.resid1 = owned_alloc(b, ROWS * C);
        b.ffn1_out = b.gelu_out = owned_alloc(b, ROWS * FFN);
        b.resid2 = owned_alloc(b, ROWS * C);
    }
    return b;
}

static void free_gpu_buffers(const GpuBuffers &b) {
    for (int i = 0; i < b.n_owned; i++) CUDA_CHECK(cudaFree(b.owned[i]));
}

// Pipeline level 2: out_resid = a + b and out_ln = LayerNorm(out_resid) in
// one pass, one block per row. Saves a launch and a global-memory round
// trip of the residual (written once, never read back from global by a
// second kernel). Same two-pass mean/variance as the reference.
__global__ static void residual_layernorm_kernel(float *out_resid, float *out_ln,
                                                 const float *a, const float *b,
                                                 const float *weight, const float *bias,
                                                 int rows, int C, float eps) {
    __shared__ float red[33];
    const int r = blockIdx.x;
    if (r >= rows) return;  // uniform for the whole block
    const float *ar = a + (std::size_t)r * C;
    const float *br = b + (std::size_t)r * C;
    float *res = out_resid + (std::size_t)r * C;
    float *y = out_ln + (std::size_t)r * C;

    // each thread only re-reads the residual values it wrote itself
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = ar[c] + br[c];
        res[c] = v;
        sum += v;
    }
    const float mean = block_sum(sum, red) / (float)C;

    float sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = res[c] - mean;
        sq += d * d;
    }
    const float var = block_sum(sq, red) / (float)C;

    const float rstd = 1.0f / sqrtf(var + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        y[c] = (res[c] - mean) * rstd * weight[c] + bias[c];
    }
}

static void residual_layernorm(float *out_resid, float *out_ln, const float *a, const float *b,
                               const float *weight, const float *bias, int rows, int C, float eps) {
    constexpr int block = 128;  // multiple of 32
    residual_layernorm_kernel<<<rows, block>>>(out_resid, out_ln, a, b, weight, bias, rows, C, eps);
    CUDA_CHECK(cudaGetLastError());
}

// One forward pass on the GPU. Input and weights in `d` (device
// pointers); result left in b.resid2. Does not end with a device
// synchronization: callers must synchronize before reading the result.
static void gpu_forward(int version, int level, cublasHandle_t cublas, const Params &d,
                        const GpuBuffers &b) {
    layernorm_forward(version, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.qkv, b.ln1_out, d.qkv_w, ROWS, C, 3 * C);

    if (level >= 1) {
        // Q, K and V are read in place from the interleaved [ROWS, 3*C] buffer.
        attention_forward_qkv(version, b.attn_out, b.qkv, B, T, NH, HS);
    } else {
        // b.qkv is [ROWS, 3*C] (Q, K, V concatenated per row); attention_forward
        // expects each of Q/K/V as its own contiguous [ROWS, C] buffer, so pull
        // the three C-wide column slices out with a strided 2D device-to-device
        // copy (src pitch 3*C floats/row, dst pitch C floats/row).
        CUDA_CHECK(cudaMemcpy2D(b.q, C * sizeof(float), b.qkv + 0 * C, 3 * C * sizeof(float),
                                C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy2D(b.k, C * sizeof(float), b.qkv + 1 * C, 3 * C * sizeof(float),
                                C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy2D(b.v, C * sizeof(float), b.qkv + 2 * C, 3 * C * sizeof(float),
                                C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));

        attention_forward(version, b.attn_out, b.q, b.k, b.v, B, T, NH, HS);
    }
    linear_forward_cublas(cublas, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);
    if (level >= 2) {
        residual_layernorm(b.resid1, b.ln2_out, d.x, b.attn_proj_out, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    } else {
        residual_forward(version, b.resid1, d.x, b.attn_proj_out, ROWS * C);
        layernorm_forward(version, b.ln2_out, b.resid1, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    }
    linear_forward_cublas(cublas, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(version, b.gelu_out, b.ffn1_out, ROWS * FFN);
    linear_forward_cublas(cublas, b.ffn2_out, b.gelu_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward(version, b.resid2, b.resid1, b.ffn2_out, ROWS * C);
}

// Copies the inputs to the device, times the GPU forward pass and copies
// the result back into `out` (ROWS*C floats). The timed region is the
// forward pass only (device input -> device output): allocation, the
// host<->device transfers and the warm-up pass are excluded.
static void run_gpu(int version, int level, const Params &h, float *out) {
    Params d{
        to_device(h.x, ROWS * C),
        to_device(h.ln1_w, C),
        to_device(h.ln1_b, C),
        to_device(h.qkv_w, 3 * C * C),
        to_device(h.attn_proj_w, C * C),
        to_device(h.ln2_w, C),
        to_device(h.ln2_b, C),
        to_device(h.ffn1_w, FFN * C),
        to_device(h.ffn2_w, C * FFN)
    };
    GpuBuffers b = make_gpu_buffers(level);
    printf("intermediate buffers: %d allocations, %.2f MB\n", b.n_owned, b.bytes / (1024.0 * 1024.0));

    // Everything runs on the per-thread default stream (the block_forward
    // target is built with --default-stream per-thread), the only stream
    // the fixed-signature kernel launchers can be captured from. cuBLAS
    // gets the same stream and its own workspace, so it can be captured
    // into a graph too (level 4).
    const cudaStream_t stream = cudaStreamPerThread;
    float *cublas_ws = device_alloc(CUBLAS_WORKSPACE_BYTES / sizeof(float));
    cublasHandle_t cublas;
    cublasCreate(&cublas);
    cublasSetStream(cublas, stream);
    cublasSetWorkspace(cublas, cublas_ws, CUBLAS_WORKSPACE_BYTES);

    // Warm-up (untimed). Also absorbs cuBLAS initialization before a capture.
    gpu_forward(version, level, cublas, d, b);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Level 4: record one forward pass (9 operations) as a CUDA Graph,
    // then replay it with a single launch per pass. Capture and
    // instantiation are setup, like the allocations, and are not timed.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (level >= 4) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        gpu_forward(version, level, cublas, d, b);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 11040
        CUDA_CHECK(cudaGraphInstantiateWithFlags(&graph_exec, graph, 0));
#else  // CUDA 11.0-11.3 (the 5-argument form was removed in CUDA 12)
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
#endif
        // Clear every intermediate buffer first: if the graph missed an
        // operation, the final comparison with the CPU reference fails
        // instead of reusing the warm-up's values.
        for (int i = 0; i < b.n_owned; i++) {
            CUDA_CHECK(cudaMemsetAsync(b.owned[i], 0, b.sizes[i] * sizeof(float), stream));
        }
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));  // warm-up of the graph itself
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < GPU_REPS; i++) {
        if (graph_exec) CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        else gpu_forward(version, level, cublas, d, b);
    }
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (version %d, pipeline %d): %.4f ms/forward pass (avg over %d)\n",
           version, level, ms / GPU_REPS, GPU_REPS);

    CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    if (graph_exec) {
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    cublasDestroy(cublas);
    CUDA_CHECK(cudaFree(cublas_ws));
    free_gpu_buffers(b);
    float *params[] = {
        d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
        d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
    };
    for (float *p: params) CUDA_CHECK(cudaFree(p));
}

// ----------------------------------------------------------------------
// Concurrent forward passes on several streams (throughput)
// ----------------------------------------------------------------------
// One forward pass is a single chain of dependent operations, so its
// operations cannot overlap with each other. Independent forward passes
// (for example, different batches) can: here S host threads each run
// STREAM_REPS forward passes with their own buffers, cuBLAS handle and
// (with --default-stream per-thread) their own default stream, so the GPU
// may overlap the kernels of different passes. The result is the wall
// time per forward pass over all S x STREAM_REPS passes. Setup (buffers,
// warm-up, graph capture) is done one thread at a time and is not timed.
// Every pass's output is copied back and checked against the CPU.
static constexpr int STREAM_REPS = 50;

static void run_gpu_streams(int version, int level, int n_streams, const Params &h,
                            std::vector<std::vector<float>> &outs) {
    Params d{
        to_device(h.x, ROWS * C),
        to_device(h.ln1_w, C),
        to_device(h.ln1_b, C),
        to_device(h.qkv_w, 3 * C * C),
        to_device(h.attn_proj_w, C * C),
        to_device(h.ln2_w, C),
        to_device(h.ln2_b, C),
        to_device(h.ffn1_w, FFN * C),
        to_device(h.ffn2_w, C * FFN)
    };
    outs.assign(n_streams, std::vector<float>(ROWS * C));
    std::mutex setup_mutex, m;
    std::condition_variable cv;
    int ready = 0, finished = 0;
    bool go = false, release = false;
    std::vector<std::chrono::steady_clock::time_point> t_end(n_streams);

    auto worker = [&](int s) {
        const cudaStream_t stream = cudaStreamPerThread;  // this thread's own stream
        GpuBuffers b;
        float *cublas_ws;
        cublasHandle_t cublas;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        {
            std::lock_guard<std::mutex> lk(setup_mutex);
            b = make_gpu_buffers(level);
            cublas_ws = device_alloc(CUBLAS_WORKSPACE_BYTES / sizeof(float));
            cublasCreate(&cublas);
            cublasSetStream(cublas, stream);
            cublasSetWorkspace(cublas, cublas_ws, CUBLAS_WORKSPACE_BYTES);
            gpu_forward(version, level, cublas, d, b);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (level >= 4) {
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                gpu_forward(version, level, cublas, d, b);
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 11040
                CUDA_CHECK(cudaGraphInstantiateWithFlags(&graph_exec, graph, 0));
#else
                CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
#endif
                CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            // clear every buffer, so a pass that is missing work fails the check
            for (int i = 0; i < b.n_owned; i++) {
                CUDA_CHECK(cudaMemsetAsync(b.owned[i], 0, b.sizes[i] * sizeof(float), stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        {
            std::unique_lock<std::mutex> lk(m);
            ready++;
            cv.notify_all();
            cv.wait(lk, [&] { return go; });
        }
        for (int i = 0; i < STREAM_REPS; i++) {
            if (graph_exec) CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
            else gpu_forward(version, level, cublas, d, b);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        t_end[s] = std::chrono::steady_clock::now();
        {
            // wait for every thread to finish before any untimed copy-back
            std::unique_lock<std::mutex> lk(m);
            finished++;
            cv.notify_all();
            cv.wait(lk, [&] { return release; });
        }
        CUDA_CHECK(cudaMemcpy(outs[s].data(), b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));
        if (graph_exec) {
            CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        cublasDestroy(cublas);
        CUDA_CHECK(cudaFree(cublas_ws));
        free_gpu_buffers(b);
    };

    std::vector<std::thread> threads;
    for (int s = 0; s < n_streams; s++) threads.emplace_back(worker, s);
    std::chrono::steady_clock::time_point t0;
    {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return ready == n_streams; });
        t0 = std::chrono::steady_clock::now();
        go = true;
        cv.notify_all();
        cv.wait(lk, [&] { return finished == n_streams; });
        release = true;
        cv.notify_all();
    }
    for (auto &t: threads) t.join();
    const auto t1 = *std::max_element(t_end.begin(), t_end.end());
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("GPU (version %d, pipeline %d, %d streams): %.4f ms/forward pass (wall time over %d x %d passes)\n",
           version, level, n_streams, ms / (n_streams * STREAM_REPS), n_streams, STREAM_REPS);

    float *params[] = {
        d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
        d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
    };
    for (float *p: params) CUDA_CHECK(cudaFree(p));
}

// ----------------------------------------------------------------------
// CPU reference chain: same ops, same order, same weights (reference.h),
// used both as the correctness oracle for the GPU pipeline and as the
// CPU baseline. Result written to `out` (ROWS*C floats).
// ----------------------------------------------------------------------
static void cpu_forward(const Params &h, float *out) {
    float *ln1_out = host_alloc(ROWS * C);
    float *qkv = host_alloc(ROWS * 3 * C);
    float *q = host_alloc(ROWS * C);
    float *k = host_alloc(ROWS * C);
    float *v = host_alloc(ROWS * C);
    float *attn_out = host_alloc(ROWS * C);
    float *attn_proj_out = host_alloc(ROWS * C);
    float *resid1 = host_alloc(ROWS * C);
    float *ln2_out = host_alloc(ROWS * C);
    float *ffn1_out = host_alloc(ROWS * FFN);
    float *gelu_out = host_alloc(ROWS * FFN);
    float *ffn2_out = host_alloc(ROWS * C);

    layernorm_forward_cpu(ln1_out, h.x, h.ln1_w, h.ln1_b, ROWS, C, EPS);
    linear_forward_cpu(qkv, ln1_out, h.qkv_w, ROWS, C, 3 * C);
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(qkv + r * 3 * C + 0 * C, C, q + r * C);
        std::copy_n(qkv + r * 3 * C + 1 * C, C, k + r * C);
        std::copy_n(qkv + r * 3 * C + 2 * C, C, v + r * C);
    }
    attention_forward_cpu(attn_out, q, k, v, B, T, NH, HS);
    linear_forward_cpu(attn_proj_out, attn_out, h.attn_proj_w, ROWS, C, C);
    residual_forward_cpu(resid1, h.x, attn_proj_out, ROWS * C);
    layernorm_forward_cpu(ln2_out, resid1, h.ln2_w, h.ln2_b, ROWS, C, EPS);
    linear_forward_cpu(ffn1_out, ln2_out, h.ffn1_w, ROWS, C, FFN);
    gelu_forward_cpu(gelu_out, ffn1_out, ROWS * FFN);
    linear_forward_cpu(ffn2_out, gelu_out, h.ffn2_w, ROWS, FFN, C);
    residual_forward_cpu(out, resid1, ffn2_out, ROWS * C);

    float *all[] = {
        ln1_out, qkv, q, k, v, attn_out, attn_proj_out,
        resid1, ln2_out, ffn1_out, gelu_out, ffn2_out
    };
    for (float *p: all) std::free(p);
}

static void usage(const char *prog) {
    std::cerr << "Usage: " << prog << " [version] [gpu|cpu] [pipeline 0-" << PIPELINE_MAX << "] [streams]" << std::endl;
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc > 5) usage(argv[0]);
    const int version = (argc > 1) ? std::stoi(argv[1]) : 1;
    std::string device = (argc > 2) ? argv[2] : "gpu";
    std::transform(device.begin(), device.end(), device.begin(), ::tolower);
    if (device != "gpu" && device != "cpu") usage(argv[0]);
    const int level = (argc > 3) ? std::stoi(argv[3]) : PIPELINE_MAX;
    if (level < 0 || level > PIPELINE_MAX) usage(argv[0]);
    const int n_streams = (argc > 4) ? std::stoi(argv[4]) : 0;  // 0: the single-pass timing
    if (n_streams < 0 || n_streams > 16 || (n_streams > 0 && device != "gpu")) usage(argv[0]);
#ifndef CUDA_API_PER_THREAD_DEFAULT_STREAM
    if (n_streams > 0) {
        std::cerr << "streams needs a build with --default-stream per-thread" << std::endl;
        std::exit(1);
    }
#endif

    // Keep the pipeline inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)
    Params h = make_host_params();
    float *ref_out = host_alloc(ROWS * C);
    int ok = 1;

    if (device == "cpu") {
        auto t0 = std::chrono::steady_clock::now();
        cpu_forward(h, ref_out);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("CPU: %.4f ms/forward pass\n", ms);
    }
    else if (n_streams > 0) {
        std::vector<std::vector<float>> outs;
        run_gpu_streams(version, level, n_streams, h, outs);
        cpu_forward(h, ref_out);
        for (int s = 0; s < n_streams; s++) {
            ok &= check_tensor(outs[s].data(), ref_out, ROWS * C, 2e-2f, "block_forward (streams)");
        }
    }
    else {
        float *gpu_out = host_alloc(ROWS * C);
        run_gpu(version, level, h, gpu_out);

        // Correctness check against the CPU reference (untimed).
        // Looser tolerance than the per-kernel tests (1e-3/1e-4): floating-point
        // error compounds across ~10 chained ops here, so some growth in max
        // abs diff is expected and NOT itself a bug. If this fails by orders
        // of magnitude more than that, suspect the QKV split first.
        cpu_forward(h, ref_out);
        ok = check_tensor(gpu_out, ref_out, ROWS * C, 2e-2f, "block_forward (end-to-end)");
        std::free(gpu_out);
    }

    std::free(ref_out);
    free_host_params(h);
    return ok ? 0 : 1;
}
