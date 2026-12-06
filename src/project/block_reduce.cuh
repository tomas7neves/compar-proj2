// Warp- and block-level reductions shared by the version 2 kernels
// (one block per row in LayerNorm and softmax, one warp per query in
// attention).
// blockDim.x must be a multiple of 32 and at most 1024.

#ifndef COMPAR2627_BLOCK_REDUCE_CUH
#define COMPAR2627_BLOCK_REDUCE_CUH

#include <cuda_runtime.h>
#include <math.h>

struct SumOp {
    __device__ float operator()(float a, float b) const { return a + b; }
};

struct MaxOp {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

template <typename Op>
__device__ __forceinline__ float warp_reduce(float v, Op op) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = op(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) { return warp_reduce(v, SumOp()); }

__device__ __forceinline__ float warp_max(float v) { return warp_reduce(v, MaxOp()); }

// Reduces one value per thread over the whole block and returns the result
// to every thread. `red` is shared memory with at least 33 floats: one slot
// per warp plus one for the result. Ends with a barrier, so the same `red`
// can be reused by the next call.
template <typename Op>
__device__ __forceinline__ float block_reduce(float v, float* red, Op op, float identity) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    v = warp_reduce(v, op);
    if (lane == 0) red[warp] = v;
    __syncthreads();

    if (warp == 0) {
        float w = lane < blockDim.x / 32 ? red[lane] : identity;
        w = warp_reduce(w, op);
        if (lane == 0) red[32] = w;
    }
    __syncthreads();

    const float result = red[32];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    return block_reduce(v, red, SumOp(), 0.0f);
}

__device__ __forceinline__ float block_max(float v, float* red) {
    return block_reduce(v, red, MaxOp(), -INFINITY);
}

#endif //COMPAR2627_BLOCK_REDUCE_CUH
