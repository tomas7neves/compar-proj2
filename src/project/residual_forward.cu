
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "block_size.h"

__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    out[i] = a[i] + b[i];
}

// Version 2: one float4 per thread from each input (see gelu_forward.cu).
// The last N % 4 elements go one per thread.
__global__ static void residual_forward_kernel2(float* out, const float* a, const float* b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = N / 4;
    if (i < n4) {
        float4 x = reinterpret_cast<const float4*>(a)[i];
        float4 y = reinterpret_cast<const float4*>(b)[i];
        reinterpret_cast<float4*>(out)[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    } else {
        int j = 4 * n4 + (i - n4);
        if (j < N) out[j] = a[j] + b[j];
    }
}

static bool aligned16(const void* p) {
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    const int block = tuned_block(256);  // COMPAR_BLOCK overrides it (scripts/block_sweep.py)
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            break;

        case 2:
            if (!aligned16(d_out) || !aligned16(d_a) || !aligned16(d_b)) {
                residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
                break;
            }
            {
                const int threads = N / 4 + N % 4;
                residual_forward_kernel2<<<(threads + block - 1) / block, block>>>(d_out, d_a, d_b, N);
            }
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());

}
