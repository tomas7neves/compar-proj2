// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS) {
    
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
    const float* qt = q + r * C + h * HS;
    float scale = 1.0f / sqrtf((float)HS);

    // Compute the scores for this row
    float scores [MAX_T]; 
    float maxv = -1e30f;
    for (int j = 0; j <= t; ++j) {
        const float* kt = k + (r0 + j) * C + h * HS;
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
        const float* vt = v + (r0 + j) * C + h * HS;
        float w = scores[j] / sum;
        for (int s = 0; s < HS; s++) {
            ot[s] += w * vt[s];
        }
    }
}


void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    if (T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    const int total = B * NH * T;
    const int block = 128;  // TODO: test with other values
    int grid = (total + block - 1) / block;

    switch (version) {
        case 1:
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

