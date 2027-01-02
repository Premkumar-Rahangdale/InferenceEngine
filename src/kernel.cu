#include <iostream>
#include <vector>
#include "kernel.cuh"

constexpr int HEAD_DIM=64;
constexpr int NUM_Q_HEADS = 32;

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
        rms_vector[threadIdx.x]=(float)input[workindex]*(float)input[workindex]+(float)input[workindex+1024]*(float)input[workindex+1024];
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

void init_rope_frequencies(int head_dim, int max_seq_len, float rope_theta,float factor, float low_freq_factor,float high_freq_factor, int original_max_len){
    int half_dim = head_dim/2;
    std::vector<float> inv_freq(half_dim);
    for(int i=0;i<half_dim;i++){
        inv_freq[i]=1.0f/std::pow(rope_theta,(2.0f*i)/head_dim);
    }
    float low_freq_wavelen = (float)original_max_len / low_freq_factor;
    float high_freq_wavelen = (float)original_max_len / high_freq_factor;

    std::vector<float> inv_freq_llama=inv_freq; // why copy?
    for(int i=0;i<half_dim;i++){
        float wavelen = 2.0f*M_PI/inv_freq[i];
        if(wavelen>low_freq_wavelen){
            inv_freq_llama[i] = inv_freq[i] / factor;
        }
        else if(wavelen>=high_freq_wavelen){
            float smooth = ((float)original_max_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
            inv_freq_llama[i] = (1.0f - smooth) * (inv_freq[i] / factor) + smooth * inv_freq[i];
        }
    }

    cudaMalloc(&d_inv_freq, half_dim*(sizeof(float)));
    cudaMemcpy(d_inv_freq, inv_freq_llama.data(), half_dim*(sizeof(float)), cudaMemcpyHostToDevice);

    std::vector<float> cos_table(max_seq_len * head_dim);
    std::vector<float> sin_table(max_seq_len * head_dim);

    for (int pos = 0; pos < max_seq_len; pos++){
        for (int i = 0; i < half_dim; i++){
            float angle = pos * inv_freq_llama[i];
            float c = std::cos(angle);
            float s = std::sin(angle);
            cos_table[pos * head_dim + 2 * i] = c;
            cos_table[pos * head_dim + 2 * i + 1] = c;
            sin_table[pos * head_dim + 2 * i] = s;
            sin_table[pos * head_dim + 2 * i + 1] = s;
        }
    }

    cudaMalloc(&d_cos_table, max_seq_len * head_dim * sizeof(float));
    cudaMalloc(&d_sin_table, max_seq_len * head_dim * sizeof(float));
    cudaMemcpy(d_cos_table, cos_table.data(), max_seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin_table, sin_table.data(), max_seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice);
}

void free_rope_frequencies(){
    if (d_inv_freq != nullptr){
        cudaFree(d_inv_freq);
        d_inv_freq = nullptr;
    }
    if (d_cos_table != nullptr){
        cudaFree(d_cos_table);
        d_cos_table = nullptr;
    }
    if (d_sin_table != nullptr){
        cudaFree(d_sin_table);
        d_sin_table = nullptr;
    }
}

__global__ void ropekernel(__nv_bfloat16 *input, int num_tokens, int proj_dim, int head_dim, const float *cos_table, const float *sin_table){
    int token_idx = blockIdx.x;
    int tid = threadIdx.x;
    int half_proj = proj_dim/2;
    int half_dim = head_dim/2;
    
    if(tid>=half_proj){
        return;
    }

    int head_idx = tid/half_dim;
    int pair_idx = tid%half_dim;

    int base = token_idx * proj_dim + head_idx * head_dim;
    int idx1 = base + pair_idx;
    int idx2 = base + pair_idx + half_dim;

    float x1 = (float)input[idx1];
    float x2 = (float)input[idx2];

    int table_idx = token_idx * head_dim + pair_idx * 2;
    float c = cos_table[table_idx];
    float s = sin_table[table_idx];

    input[idx1] = (__nv_bfloat16)(x1 * c - x2 * s);
    input[idx2] = (__nv_bfloat16)(x1 * s + x2 * c);
}

void rope(__nv_bfloat16 *input, int num_tokens, int proj_dim){

    int num_threads = proj_dim / 2;
    if (num_threads > 1024){
        std::cout << "Not enough threads per block";
        return;
    }

    ropekernel<<<num_tokens, num_threads>>>(input, num_tokens, proj_dim, HEAD_DIM, d_cos_table, d_sin_table);
}

__global__ void residualaddkernel(__nv_bfloat16 *input, __nv_bfloat16 *input_embeds){
    int workindex = threadIdx.x + blockIdx.x*2048;
    input[workindex] = input[workindex]+input_embeds[workindex];
    input[workindex+1024] = input[workindex+1024]+input_embeds[workindex+1024];
}

void residualadd(__nv_bfloat16* input, __nv_bfloat16* input_embeds, int num_tokens){
    residualaddkernel<<<num_tokens, 1024>>>(input,input_embeds);
}

__global__ void casualmaskkernel(__nv_bfloat16 *input, int num_tokens){
    if(threadIdx.x + blockIdx.x*blockDim.x >= num_tokens*num_tokens*NUM_Q_HEADS){
        return;
    }
    int column = threadIdx.x;
    int row = blockIdx.x%num_tokens;
    if(column>row){
        input[blockIdx.x * num_tokens + threadIdx.x] = -HUGE_VALF;
    }
}

void casualmask(__nv_bfloat16 *input, int num_tokens){
    if(num_tokens>1024){
        std::cerr<<"Not enough threads"<<std::endl;
        return;
    }
    casualmaskkernel<<<num_tokens*NUM_Q_HEADS,num_tokens>>>(input,num_tokens);
}

__global__ void softmaxkernel(__nv_bfloat16 *input, int num_tokens){
    __shared__ float m[1024];
    __shared__ float d[1024];

    int workindex = blockIdx.x*num_tokens+threadIdx.x;
    float token = (float)input[workindex];

    m[threadIdx.x]=token;
    d[threadIdx.x] = token==-HUGE_VALF?0.0f:1.0f;
    __syncthreads();
    
    for(int i=1;i<num_tokens;i*=2){
        if(threadIdx.x%(i*2)==0 && threadIdx.x+i<num_tokens){
            float m_a = m[threadIdx.x];
            float d_a = d[threadIdx.x];
            float m_b = m[threadIdx.x + i];
            float d_b = d[threadIdx.x + i];

            float m_new = fmaxf(m_a,m_b);
            float d_new = (d_a > 0.0f ? d_a * expf(m_a - m_new) : 0.0f) + (d_b > 0.0f ? d_b * expf(m_b - m_new) : 0.0f);

            m[threadIdx.x] = m_new;
            d[threadIdx.x] = d_new;
        }
        __syncthreads();
    }

    input[workindex]=(__nv_bfloat16)((d[0] > 0.0f && token != -HUGE_VALF)? expf(token - m[0]) / d[0]: 0.0f);

}

void softmax(__nv_bfloat16 *input, int num_tokens){
    if (num_tokens > 1024){
        std::cout << "only 1024 threads" <<std::endl;
        return;
    }

    softmaxkernel<<<num_tokens * NUM_Q_HEADS, num_tokens>>>(input, num_tokens);
}

__global__ void silukernel(__nv_bfloat16 *_1, __nv_bfloat16 *_2){
    int workidx = threadIdx.x + blockIdx.x*8192;
    for (int i = 0; i < 8192; i += 1024){
        _1[workidx + i] = (__nv_bfloat16)((float)_1[workidx + i] * (1 / (1 + expf(-(float)_1[workidx + i]))) * (float)_2[workidx + i]);
    }
}

void silu(__nv_bfloat16 *_1, __nv_bfloat16 *_2, int num_tokens){
    silukernel<<<num_tokens,1024>>>(_1,_2);
}

__global__ void decode_embeddingGatherkernel(int *gpu_last_tokens, int num_tokens, __nv_bfloat16 *output, __nv_bfloat16 *embed_tokens){
    int input_token = gpu_last_tokens[blockIdx.x];
    int workidx = blockIdx.x*2048+threadIdx.x;
    if(workidx<num_tokens*2048){
        output[workidx]=embed_tokens[input_token*2048+threadIdx.x];
        output[workidx+1024]=embed_tokens[input_token*2048+threadIdx.x+1024];
    }
}

void decode_embeddingGather(int *gpu_last_tokens, int num_tokens, __nv_bfloat16 *output, __nv_bfloat16 *embed_tokens){
    decode_embeddingGatherkernel<<<num_tokens, 1024>>>(gpu_last_tokens, num_tokens, output, embed_tokens);
}