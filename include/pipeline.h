#ifndef COMPAR2627_PIPELINE_H
#define COMPAR2627_PIPELINE_H

// Extra launchers used only by the optimized pipeline (assemble/block_forward.cu).
// The launchers in project.h keep their original signatures.

// Attention reading Q, K and V straight from the QKV projection output:
// d_qkv is [B, T, 3*C] with the Q, K and V of each row side by side
// (C = NH*HS), so no split copies are needed. d_out is [B, T, C].
void attention_forward_qkv(int version, float* d_out, const float* d_qkv,
                           int B, int T, int NH, int HS);

#endif //COMPAR2627_PIPELINE_H
