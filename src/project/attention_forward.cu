// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] (== [B, T, C] with C = NH*HS). The kernels
// take the row stride `ld` of q/k/v separately: ld = C for separate
// buffers, ld = 3*C to read straight from the interleaved QKV projection
// (attention_forward_qkv). out always has row stride C.
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "block_size.h"
#include "pipeline.h"
#include "block_reduce.cuh"

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS, int ld) {
    
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * NH * T) return;
    
    // Compute the head 
    int h = i % NH;
    
    // Compute the row of the token
    int r = i / NH;

    // Compute the column of the token
    int t = r % T;

    // In which row my phrase starts
    int r0 = r - t;

    int C = NH * HS;

    // Where is my row
    const float* qt = q + r * ld + h * HS;
    float scale = 1.0f / sqrtf((float)HS);

    // Compute the scores for this row
    float scores [MAX_T]; 
    float maxv = -1e30f;
    for (int j = 0; j <= t; ++j) {
        const float* kt = k + (r0 + j) * ld + h * HS;
        float dot = 0.0f;
        for (int c = 0; c < HS; ++c) {
            dot += qt[c] * kt[c];
        }
        dot *= scale;
        scores[j] = dot;
        if (dot > maxv) maxv = dot;
    }

    // Softmax
    float sum = 0.0f;
    for (int j = 0; j <= t; ++j) {
        float e = expf(scores[j] - maxv);
        scores[j] = e;
        sum += e;
    }

    // Weigthed sum
    float* ot = out + r * C + h * HS;
    for (int s = 0; s < HS; s++) ot[s] = 0.0f;
    for (int j = 0; j <= t; j++) {
        const float* vt = v + (r0 + j) * ld + h * HS;
        float w = scores[j] / sum;
        for (int s = 0; s < HS; s++) {
            ot[s] += w * vt[s];
        }
    }
}


// Version 2: shared-memory tiling with an online softmax (flash-attention
// style).
//
// Grid (ceil(T / ATT_WARPS), NH, B): each block takes ATT_WARPS consecutive
// queries of one (batch, head), one warp per query. The block walks the
// keys in tiles of ATT_TILE: all its threads load the K and V rows of the
// tile into shared memory once, and every warp of the block reuses them.
// Inside a tile, lane j scores key kt0 + j; the softmax is updated online
// (running max m, running sum l, output rescaled when m grows), so the
// scores are never stored. Lane d accumulates output channels d, d+32, ...
// in registers and writes them once at the end. No T limit.
#define ATT_TILE 32   // keys per tile = one per lane
#define ATT_WARPS 8   // queries per block, one warp each
#define ATT_MAX_HS 128

__global__ static void attention_forward_kernel2(float* out, const float* q, const float* k,
                                            const float* v, int T, int NH, int HS, int ld) {
    extern __shared__ float smem[];
    float* Ks = smem;                        // [ATT_TILE][HS + 1], padded: lane j reads row j
    float* Vs = Ks + ATT_TILE * (HS + 1);    // [ATT_TILE][HS]
    float* Qs = Vs + ATT_TILE * HS;          // [ATT_WARPS][HS]

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int C = NH * HS;
    const int t0 = blockIdx.x * ATT_WARPS;
    const int t = t0 + warp;                     // this warp's query
    const bool valid = t < T;
    const int t_last = min(t0 + ATT_WARPS, T) - 1;  // last query of the block
    const float scale = 1.0f / sqrtf((float)HS);
    const size_t base = (size_t)b * T * ld + (size_t)h * HS;      // q/k/v element (b, 0, h, 0)
    const size_t out_base = (size_t)b * T * C + (size_t)h * HS;   // out element (b, 0, h, 0)

    float* qs = Qs + warp * HS;
    if (valid) {
        for (int c = lane; c < HS; c += 32) qs[c] = q[base + (size_t)t * ld + c];
    }

    float m = -INFINITY;  // running max of the scores
    float l = 0.0f;       // running sum of exp(score - m)
    float acc[ATT_MAX_HS / 32];
#pragma unroll
    for (int i = 0; i < ATT_MAX_HS / 32; ++i) acc[i] = 0.0f;
    const int nd = HS / 32;

    // Causal: the block needs keys 0..t_last. Every warp runs the same
    // number of iterations, so the barriers are reached by all threads.
    for (int kt0 = 0; kt0 <= t_last; kt0 += ATT_TILE) {
        __syncthreads();  // the previous tile is no longer in use (and Qs is written)
        for (int idx = threadIdx.x; idx < ATT_TILE * HS; idx += blockDim.x) {
            const int j = idx / HS;
            const int c = idx % HS;
            const int key = kt0 + j;
            float kv = 0.0f, vv = 0.0f;
            if (key < T) {
                const size_t off = base + (size_t)key * ld + c;
                kv = k[off];
                vv = v[off];
            }
            Ks[j * (HS + 1) + c] = kv;
            Vs[j * HS + c] = vv;
        }
        __syncthreads();

        if (!valid || kt0 > t) continue;  // whole tile is in this query's future

        const int key = kt0 + lane;
        float s = -INFINITY;
        if (key <= t) {
            float dot = 0.0f;
            for (int c = 0; c < HS; ++c) dot += qs[c] * Ks[lane * (HS + 1) + c];
            s = dot * scale;
        }

        // key kt0 <= t is always in the tile, so m_new is finite
        const float m_new = fmaxf(m, warp_max(s));
        const float p = key <= t ? expf(s - m_new) : 0.0f;
        const float corr = expf(m - m_new);  // 0 on the first tile (m = -inf)
        l = l * corr + warp_sum(p);
#pragma unroll
        for (int i = 0; i < ATT_MAX_HS / 32; ++i) acc[i] *= corr;

        const int nj = min(ATT_TILE, t - kt0 + 1);
        for (int j = 0; j < nj; ++j) {
            const float pj = __shfl_sync(0xffffffff, p, j);
#pragma unroll
            for (int i = 0; i < ATT_MAX_HS / 32; ++i) {
                if (i < nd) acc[i] += pj * Vs[j * HS + lane + 32 * i];
            }
        }
        m = m_new;
    }

    if (valid) {
        float* ot = out + out_base + (size_t)t * C;
#pragma unroll
        for (int i = 0; i < ATT_MAX_HS / 32; ++i) {
            if (i < nd) ot[lane + 32 * i] = acc[i] / l;
        }
    }
}


// Dispatches on `version`; q/k/v rows are `ld` floats apart (see top of file).
static void launch_attention(const int version, float* d_out, const float* d_q, const float* d_k,
                             const float* d_v, const int ld, const int B, const int T, const int NH,
                             const int HS) {
    switch (version) {
        case 1: {
            if (T > MAX_T) {
                std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                          << ", bump MAX_T in attention_forward.cu" << std::endl;
                std::exit(1);
            }
            const int total = B * NH * T;
            const int block = tuned_block(128);  // COMPAR_BLOCK overrides it (scripts/block_sweep.py)
            int grid = (total + block - 1) / block;
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS, ld);
            break;
        }

        case 2: {
            if (HS % 32 != 0 || HS > ATT_MAX_HS) {
                std::cerr << "attention_forward v2: HS=" << HS << " must be a multiple of 32 and <= "
                          << ATT_MAX_HS << std::endl;
                std::exit(1);
            }
            dim3 grid((T + ATT_WARPS - 1) / ATT_WARPS, NH, B);
            const size_t smem = (ATT_TILE * (HS + 1) + ATT_TILE * HS + ATT_WARPS * HS) * sizeof(float);
            attention_forward_kernel2<<<grid, ATT_WARPS * 32, smem>>>(d_out, d_q, d_k, d_v, T, NH, HS, ld);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    launch_attention(version, d_out, d_q, d_k, d_v, NH * HS, B, T, NH, HS);
}

void attention_forward_qkv(const int version, float* d_out, const float* d_qkv,
                           const int B, const int T, const int NH, const int HS) {
    const int C = NH * HS;
    launch_attention(version, d_out, d_qkv, d_qkv + C, d_qkv + 2 * C, 3 * C, B, T, NH, HS);
}
