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

__global__ void rmsNormkernel(__nv_bfloat16* input, __nv_bfloat16* output, __nv_bfloat16* norm_weights, int num_tokens){
    __shared__ float rms_vector[1024];
    int workindex = threadIdx.x + blockIdx.x*2048;
    if(workindex<num_tokens*2048){
        rms_vector[workindex]=(float)input[workindex]*(float)input[workindex]+(float)input[workindex+1024]*(float)input[workindex+1024];
        __syncthreads();
        // parallel tree reduction
        for(int i=1;i<1024;i*=2){
            if(threadIdx.x%(i*2)==0){
                rms_vector[threadIdx.x]=rms_vector[threadIdx.x]+rms_vector[threadIdx.x+i];
            }
            __syncthreads();
        }
        if(threadIdx.x==0){
            rms_vector[0] = sqrt(rms_vector[0]/2048.0 + 1.0e-5); 
        }
        __syncthreads();
        output[workindex] = (__nv_bfloat16)(((float)input[workindex] / rms_vector[0]) * (float)norm_weights[threadIdx.x]);
        output[workindex + 1024] = (__nv_bfloat16)(((float)input[workindex + 1024] / rms_vector[0]) * (float)norm_weights[threadIdx.x + 1024]);
    }
}

void rmsNorm(__nv_bfloat16* input, __nv_bfloat16* output, __nv_bfloat16* norm_weights, int num_tokens){
    rmsNormkernel<<<num_tokens,1024>>>(input,output,norm_weights,num_tokens);
}