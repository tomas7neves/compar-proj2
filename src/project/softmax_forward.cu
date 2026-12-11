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

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
