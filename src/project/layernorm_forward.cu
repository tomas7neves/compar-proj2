// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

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



void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

