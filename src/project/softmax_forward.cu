// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "block_size.h"
#include "block_reduce.cuh"


__global__ static void softmax_forward_kernel(float* out, const float* inp, int rows, int C) {

    // Each thread handles one row
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = inp + r * C;
    float* y = out + r * C;

    // Compute max for numerical stability
    float maxv = x[0];
    for (int c = 1; c < C; ++c) {
        if (x[c] > maxv) maxv = x[c];
    }

    // Compute sum of exp(x - maxv)
    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        float e = expf(x[c] - maxv);
        y[c] = e;
        sum += e;
    }

    // Compute softmax output
    for (int c = 0; c < C; ++c) {
        y[c] /= sum;
    }
}

// Version 2: one block per row. Threads read consecutive columns
// (coalesced); the max and the sum are block reductions.
__global__ static void softmax_forward_kernel2(float* out, const float* inp, int rows, int C) {
    __shared__ float red[33];
    const int r = blockIdx.x;
    if (r >= rows) return;  // uniform for the whole block
    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;

    float maxv = -INFINITY;
    for (int c = threadIdx.x; c < C; c += blockDim.x) maxv = fmaxf(maxv, x[c]);
    maxv = block_max(maxv, red);

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float e = expf(x[c] - maxv);
        y[c] = e;
        sum += e;
    }
    sum = block_sum(sum, red);

    // each thread only rescales the elements it wrote itself
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        y[c] /= sum;
    }
}

// Version 3: online softmax in one pass over the input (Milakov and
// Gimelshein, 2018). Each thread keeps a running maximum m and a running
// sum s of exp(x - m); when a larger value arrives, s is rescaled. The
// (m, s) pairs of all threads are then merged in one block reduction, so
// the row is read twice (statistics, then output) instead of three times
// and the output is written once instead of twice.
struct MaxSum {
    float m, s;
};

__device__ __forceinline__ static MaxSum merge(MaxSum a, MaxSum b) {
    const float m = fmaxf(a.m, b.m);
    if (m == -INFINITY) return {m, 0.0f};  // both empty
    return {m, a.s * expf(a.m - m) + b.s * expf(b.m - m)};
}

__device__ __forceinline__ static MaxSum warp_merge(MaxSum v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        MaxSum o{__shfl_xor_sync(0xffffffff, v.m, offset), __shfl_xor_sync(0xffffffff, v.s, offset)};
        v = merge(v, o);
    }
    return v;
}

__global__ static void softmax_forward_kernel3(float* out, const float* inp, int rows, int C) {
    __shared__ float red_m[32], red_s[32];
    const int r = blockIdx.x;
    if (r >= rows) return;  // uniform for the whole block
    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

    MaxSum v{-INFINITY, 0.0f};
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xc = x[c];
        if (xc > v.m) {
            v.s = v.s * expf(v.m - xc) + 1.0f;
            v.m = xc;
        } else {
            v.s += expf(xc - v.m);
        }
    }

    v = warp_merge(v);
    if (lane == 0) { red_m[warp] = v.m; red_s[warp] = v.s; }
    __syncthreads();
    if (warp == 0) {
        MaxSum w = lane < blockDim.x / 32 ? MaxSum{red_m[lane], red_s[lane]} : MaxSum{-INFINITY, 0.0f};
        w = warp_merge(w);
        if (lane == 0) { red_m[0] = w.m; red_s[0] = w.s; }
    }
    __syncthreads();
    const float maxv = red_m[0], sum = red_s[0];

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        y[c] = expf(x[c] - maxv) / sum;
    }
}

void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    switch (version) {
        case 1: {
            const int block = tuned_block(128);
            int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block>>>(d_out, d_inp, rows, C);
            break;
        }
        case 2: {
            const int block = tuned_block(128);  // multiple of 32; COMPAR_BLOCK overrides it (scripts/block_sweep.py)
            softmax_forward_kernel2<<<rows, block>>>(d_out, d_inp, rows, C);
            break;
        }
        case 3: {
            const int block = tuned_block(128);  // multiple of 32; COMPAR_BLOCK overrides it (scripts/block_sweep.py)
            softmax_forward_kernel3<<<rows, block>>>(d_out, d_inp, rows, C);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
