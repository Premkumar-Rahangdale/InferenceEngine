#include <iostream>
#include <vector>
#include "kernel.cuh"

constexpr int HEAD_DIM=64;

float *d_inv_freq = nullptr; 
float *d_cos_table = nullptr;
float *d_sin_table = nullptr;

__global__ void embeddingGatherkernel(int *gpu_input_tokens, __nv_bfloat16 *gpu_input_embeds, __nv_bfloat16 *embed_tokens, int num_input_tokens){
    int workindex = threadIdx.x + blockIdx.x * 2048;
    if(workindex < num_input_tokens * 2048){
        gpu_input_embeds[workindex] = embed_tokens[gpu_input_tokens[blockIdx.x]*2048 + threadIdx.x];
        // only 1024 threads per block therefore using one thread for 2 embeddgings
        gpu_input_embeds[workindex + 1024] = embed_tokens[gpu_input_tokens[blockIdx.x]*2048 + threadIdx.x + 1024];
    }
}

void embeddingGather(int *gpu_input_tokens, __nv_bfloat16 *gpu_input_embeds, __nv_bfloat16 *embed_tokens, int num_input_tokens){
    embeddingGatherkernel<<<num_input_tokens, 1024>>>(gpu_input_tokens, gpu_input_embeds, embed_tokens, num_input_tokens);
}

