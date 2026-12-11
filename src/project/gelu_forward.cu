
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "block_size.h"

__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float sqrt_2_over_pi = 0.7978845608028654f;
    float x = inp[i];
    float cube = 0.044715f * x * x * x;
    out[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
}

__device__ __forceinline__ static float gelu(float x) {
    const float sqrt_2_over_pi = 0.7978845608028654f;
    float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
}

// Version 2: each thread loads and stores one float4 (16 B), so a warp
// moves 512 B per instruction. The last N % 4 elements go one per thread.
// Pointers must be 16-byte aligned (checked by the launcher).
__global__ static void gelu_forward_kernel2(float* out, const float* inp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = N / 4;
    if (i < n4) {
        float4 x = reinterpret_cast<const float4*>(inp)[i];
        x.x = gelu(x.x);
        x.y = gelu(x.y);
        x.z = gelu(x.z);
        x.w = gelu(x.w);
        reinterpret_cast<float4*>(out)[i] = x;
    } else {
        int j = 4 * n4 + (i - n4);
        if (j < N) out[j] = gelu(inp[j]);
    }
}

static bool aligned16(const void* p) {
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    const int block = tuned_block(256);  // COMPAR_BLOCK overrides it (scripts/block_sweep.py)
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            break;

        case 2:
            if (!aligned16(d_out) || !aligned16(d_inp)) {
                gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
                break;
            }
            {
                const int threads = N / 4 + N % 4;
                gelu_forward_kernel2<<<(threads + block - 1) / block, block>>>(d_out, d_inp, N);
            }
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
