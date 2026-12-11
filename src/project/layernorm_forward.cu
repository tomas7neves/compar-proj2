// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "block_size.h"
#include "block_reduce.cuh"

__global__ static void layernorm_forward_kernel(float* out, const float* inp,
                                           const float* weight, const float* bias,
                                           int rows, int C, float eps) {

    // Each thread handles one row
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = inp + r * C;
    float* y = out + r * C;

    // Compute mean
    float mean = 0.0f;
    for (int c = 0; c < C; ++c) {
        mean += x[c];
    }
    mean /= (float)C;

    // Compute variance
    float var = 0.0f;
    for (int c = 0; c < C; ++c) {
        float d = x[c] - mean;
        var += d * d;
    }
    var /= (float)C;

    // Compute normalized output
    float rstd = 1.0f / sqrtf(var + eps);
    for (int c = 0; c < C; ++c) {
        y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
    }
}

// Version 2: one block per row. Threads read consecutive channels
// (coalesced) and the sums are block reductions. Two passes (mean, then
// variance), like the reference.
__global__ static void layernorm_forward_kernel2(float* out, const float* inp,
                                            const float* weight, const float* bias,
                                            int rows, int C, float eps) {
    __shared__ float red[33];
    const int r = blockIdx.x;
    if (r >= rows) return;  // uniform for the whole block
    const float* x = inp + (size_t)r * C;
    float* y = out + (size_t)r * C;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += x[c];
    const float mean = block_sum(sum, red) / (float)C;

    float sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = x[c] - mean;
        sq += d * d;
    }
    const float var = block_sum(sq, red) / (float)C;

    const float rstd = 1.0f / sqrtf(var + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
    }
}



void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    switch (version) {
        case 1: {
            const int block = tuned_block(128);
            int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }
        case 2: {
            const int block = tuned_block(128);  // multiple of 32; COMPAR_BLOCK overrides it (scripts/block_sweep.py)
            layernorm_forward_kernel2<<<rows, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

