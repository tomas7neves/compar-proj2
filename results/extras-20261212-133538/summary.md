| what | version | pipeline | streams | median ms | min | max | runs |
|---|---|---|---|---|---|---|---|
| gelu_forward | 1 |  |  | 0.0177 | 0.0141 | 0.0213 | 5 |
| gelu_forward | 2 |  |  | 0.0210 | 0.0145 | 0.0231 | 5 |
| gelu_forward | cpu |  |  | 19.5034 | 19.2726 | 19.7778 | 10 |
| residual_forward | 1 |  |  | 0.0209 | 0.0164 | 0.0234 | 5 |
| residual_forward | 2 |  |  | 0.0211 | 0.0142 | 0.0214 | 5 |
| residual_forward | cpu |  |  | 0.1452 | 0.1342 | 0.3713 | 10 |
| layernorm_forward | 1 |  |  | 0.0588 | 0.0587 | 0.0708 | 5 |
| layernorm_forward | 2 |  |  | 0.0230 | 0.0139 | 0.0286 | 5 |
| layernorm_forward | cpu |  |  | 0.4373 | 0.4329 | 0.4780 | 10 |
| softmax_forward | 1 |  |  | 0.1165 | 0.1059 | 0.1202 | 5 |
| softmax_forward | 2 |  |  | 0.0193 | 0.0183 | 0.0283 | 5 |
| softmax_forward | 3 |  |  | 0.0284 | 0.0230 | 0.0324 | 5 |
| softmax_forward | cpu |  |  | 2.3902 | 2.3688 | 2.5311 | 15 |
| attention_forward | 1 |  |  | 3.0630 | 3.0327 | 3.1825 | 5 |
| attention_forward | 2 |  |  | 0.1225 | 0.1217 | 0.1576 | 5 |
| attention_forward | cpu |  |  | 18.7879 | 18.5368 | 18.9753 | 10 |
| block_forward | 1 | 4 | 1 | 3.3509 | 3.2514 | 3.4457 | 5 |
| block_forward | 1 | 4 | 2 | 1.9297 | 1.9047 | 1.9757 | 5 |
| block_forward | 1 | 4 | 4 | 1.8996 | 1.8369 | 1.9475 | 5 |
| block_forward | 1 | 4 | 8 | 1.8312 | 1.8161 | 1.8517 | 5 |
| block_forward | 2 | 3 | 1 | 0.3692 | 0.3685 | 0.3943 | 5 |
| block_forward | 2 | 3 | 2 | 0.3700 | 0.3669 | 0.3817 | 5 |
| block_forward | 2 | 3 | 4 | 0.3792 | 0.3635 | 0.3858 | 5 |
| block_forward | 2 | 3 | 8 | 0.3688 | 0.3668 | 0.3948 | 5 |
| block_forward | 2 | 4 | 1 | 0.3693 | 0.3540 | 0.3802 | 5 |
| block_forward | 2 | 4 | 2 | 0.3642 | 0.3548 | 0.3765 | 5 |
| block_forward | 2 | 4 | 4 | 0.3664 | 0.3564 | 0.3779 | 5 |
| block_forward | 2 | 4 | 8 | 0.3727 | 0.3616 | 0.3762 | 5 |
