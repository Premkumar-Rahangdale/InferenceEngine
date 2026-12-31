#include <iostream>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <queue>
#include <fstream>
#include <cstdint>
#include <string.h>
#include <unordered_map>
#include <vector>
#define JSON_USE_IMPLICIT_CONVERSIONS 0 // find out why
#include "../include/json.hpp"
#include "kernel.cuh"

using json = nlohmann::json;

constexpr int B_TO_MB = 1024 * 1024;
constexpr int B_TO_GB = 1024 * 1024 * 1024;
constexpr int N_Layers = 16;
constexpr int MAX_PROMPT_LENGTH = 512; // tune
constexpr int EMBEDDING_LENGTH = 2048;
constexpr int HEAD_DIM = 64;
constexpr int KV_DIM = 512;
constexpr int MAX_SEQ_LEN = 2048; // tune
constexpr size_t KVCACHE_SIZE_BYTES = 1ULL*1024*1024*1024; // 1 GB - may have to reduce (GPU constraint)
constexpr int BATCH_SIZE = 2; // dummy 
constexpr int BLOCK_SIZE = 16; // TODO: tunable as well, single page in pagedattn
constexpr int V_OFFSET = BLOCK_SIZE * KV_DIM * sizeof(__nv_bfloat16);
constexpr int BLOCK_BYTES = V_OFFSET * 2;   
constexpr int NUM_BLOCKS = KVCACHE_SIZE_BYTES / BLOCK_BYTES;
constexpr int MAX_BLOCKS_PER_SEQ = MAX_SEQ_LEN / BLOCK_SIZE;
constexpr int MAX_SEQUENCES = BATCH_SIZE;
constexpr int MAX_PROMPT_LEN = 512; // tune
constexpr int MAX_BUFFER_SIZE = std::max(MAX_PROMPT_LEN, BATCH_SIZE);
constexpr int NUM_Q_HEADS = 32;
constexpr int HIDDEN_DIM = 8192;
constexpr int VOCAB_SIZE = 128256;
constexpr int GQA_Q2K_RATIO = 4;
constexpr int GQA_ATTN_SCORES_TO_V_RATIO = 4;

// Device: NVIDIA GeForce RTX 3050 6GB Laptop GPU
// Compute capability: 8.6
// Global memory: 5825 MB
// SM count: 20
// Max threads per block: 1024
// Free memory: 5GB, total memory: 5GB
int checkGPUStatus()
{
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0)
    {
        std::cerr << "No CUDA devices found\n";
        return 1;
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << "\n";
    std::cout << "Compute capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "Global memory: " << prop.totalGlobalMem / B_TO_MB << " MB\n";
    std::cout << "SM count: " << prop.multiProcessorCount << "\n";
    std::cout << "Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
    size_t free_mem;
    size_t total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    std::cout << "Free memory: " << free_mem / B_TO_GB << "GB, total memory: " << total_mem / B_TO_GB << "GB\n";
    return 0;
}

struct Weights{
    __nv_bfloat16 *embed_tokens;
    __nv_bfloat16 *input_layernorm[N_Layers];
    __nv_bfloat16 *mlp_gate_proj[N_Layers];
    __nv_bfloat16 *mlp_up_proj[N_Layers];
    __nv_bfloat16 *mlp_down_proj[N_Layers];
    __nv_bfloat16 *post_attn_layernorms[N_Layers];
    __nv_bfloat16 *w_k[N_Layers];
    __nv_bfloat16 *w_o[N_Layers];
    __nv_bfloat16 *w_q[N_Layers];
    __nv_bfloat16 *w_v[N_Layers];
    __nv_bfloat16 *norm;
};

int loader(Weights &weights, void *&model_weights){

    if(checkGPUStatus()!=0){
        return 1;
    }

    std::ifstream model_safetensors("model.safetensors",std::ios_base::binary);
    if(!model_safetensors.is_open()){
        std::cerr << "Can't open model.safetensors file\n";
        model_safetensors.close();
        return 1;
    }

    // Safetensors file content [8 byte - size of header][header-n bytes - JSON format][binary tensors]
    std::uint64_t header_size;
    model_safetensors.read(reinterpret_cast<char *>(&header_size),8);
    std::string header;
    header.resize(header_size);
    model_safetensors.read(header.data(),header_size);

    std::unordered_map<std::string , std::uint64_t> offsets;
    json header_JSON = json::parse(header);
    std::uint64_t max_offset=0;

    for (auto &[key, value] : header_JSON.items()){
        if (key == "__metadata__"){
            continue;
        }
        uint64_t offset_end = value["data_offsets"].at(1).get<uint64_t>();
        if (offset_end > max_offset){
            max_offset = offset_end;
        }
        offsets[key] = value["data_offsets"].at(0).get<uint64_t>();
    }

    // try to implement a faster copy mechanism
    
    cudaMalloc(&model_weights,max_offset); // model_weights ---> [0....max_offset]
    std::vector<char> model_weights_cpu;
    model_weights_cpu.resize(max_offset);
    model_safetensors.read(model_weights_cpu.data(),max_offset);
    cudaMemcpy(model_weights,model_weights_cpu.data(),max_offset,cudaMemcpyHostToDevice);
    model_safetensors.close();

    weights.embed_tokens = (__nv_bfloat16*)((char*)model_weights + offsets.at("model.embed_tokens.weight"));
    weights.norm = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.norm.weight"));
    for (int i = 0; i < N_Layers; ++i){
        weights.input_layernorm[i] = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".input_layernorm.weight"));
        weights.mlp_down_proj[i] = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".mlp.down_proj.weight"));
        weights.mlp_gate_proj[i] = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".mlp.gate_proj.weight"));
        weights.mlp_up_proj[i] = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".mlp.up_proj.weight"));
        weights.post_attn_layernorms[i] = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".post_attention_layernorm.weight"));
        weights.w_k[i] = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.k_proj.weight"));
        weights.w_o[i] = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.o_proj.weight"));
        weights.w_q[i] = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.q_proj.weight"));
        weights.w_v[i] = (__nv_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.v_proj.weight"));
    }
    return 0;
}

void prefill(std::vector<int>&prompt, std::queue<std::vector<int>>&queue, int &prompt_len, std::vector<bool>is_slot_free,
    int slot, int *gpu_input_tokens, __nv_bfloat16 *input_embeddings, Weights &weights, __nv_bfloat16* hidden_states,
    __nv_bfloat16* rms_norms, __nv_bfloat16 *q_proj, __nv_bfloat16 *buf_2048_1, cublasHandle_t cublashandle, float &q_proj_alpha,
    float &q_proj_beta, float &k_proj_alpha, float &k_proj_beta, float &v_proj_alpha, float &v_proj_beta, __nv_bfloat16 *prefill_attn_scores,
    float &attn_alpha, float &attn_beta, __nv_bfloat16 *attn_scores_v, float &attn_scores_v_alpha, float &attn_scores_v_beta,
    __nv_bfloat16 *o_proj, __nv_bfloat16 *buf_2048_2, float &o_proj_alpha, float &o_proj_beta, float &gate_alpha, float &gate_beta,
    __nv_bfloat16 *gate, float &up_alpha, float &up_beta, __nv_bfloat16 *up, __nv_bfloat16 *down, float &down_alpha, float &down_beta,
    float &embed_alpha, float &embed_beta, __nv_bfloat16 *embed_proj, std::vector<__nv_bfloat16> &embed_proj_cpu, std::vector<std::vector<int>> &generatedtokens,
    std::vector<int> &last_generated_token, std::vector<int> &current_prompt_len, __nv_bfloat16 *k_proj_temp_buf, __nv_bfloat16 *v_proj_temp_buf,
    std::vector<int> &block_table, int *block_table_gpu, std::vector<int> &freeblocks, __nv_bfloat16 *kvcache){
        prompt = queue.front();
        prompt_len = (int)prompt.size();
        queue.pop();
        is_slot_free[slot]=false;
        cudaMemcpy(gpu_input_tokens,prompt.data(),prompt_len*sizeof(int),cudaMemcpyHostToDevice);
        embeddingGather(gpu_input_tokens,input_embeddings,weights.embed_tokens,prompt_len);

        cudaMemcpy(hidden_states,input_embeddings,prompt_len*EMBEDDING_LENGTH*sizeof(__nv_bfloat16),cudaMemcpyDeviceToDevice);
        
        for(int layers=0;layers<16;++layers){
            rmsNorm(hidden_states, rms_norms, weights.input_layernorm[layers], prompt_len);
            q_proj = buf_2048_1;
            cublasStatus_t q_proj_status = cublasGemmEx(cublashandle,
                                                        CUBLAS_OP_T,
                                                        CUBLAS_OP_N,
                                                        EMBEDDING_LENGTH,
                                                        prompt_len,
                                                        EMBEDDING_LENGTH,
                                                        &q_proj_alpha,
                                                        weights.w_q[layers],
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        rms_norms,
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        &q_proj_beta,
                                                        q_proj,
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        CUBLAS_COMPUTE_32F,
                                                        CUBLAS_GEMM_DEFAULT);
            cublasStatus_t k_proj_status = cublasGemmEx(cublashandle,
                                                        CUBLAS_OP_T,
                                                        CUBLAS_OP_N,
                                                        KV_DIM,
                                                        prompt_len,
                                                        EMBEDDING_LENGTH,
                                                        &k_proj_alpha,
                                                        weights.w_k[layers],
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        rms_norms,
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        &k_proj_beta,
                                                        k_proj_temp_buf,
                                                        CUDA_R_16BF,
                                                        KV_DIM,
                                                        CUBLAS_COMPUTE_32F,
                                                        CUBLAS_GEMM_DEFAULT);
            cublasStatus_t v_proj_status = cublasGemmEx(cublashandle,
                                                        CUBLAS_OP_T,
                                                        CUBLAS_OP_N,
                                                        KV_DIM,
                                                        prompt_len,
                                                        EMBEDDING_LENGTH,
                                                        &v_proj_alpha,
                                                        weights.w_v[layers],
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        rms_norms,
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        &v_proj_beta,
                                                        v_proj_temp_buf,
                                                        CUDA_R_16BF,
                                                        KV_DIM,
                                                        CUBLAS_COMPUTE_32F,
                                                        CUBLAS_GEMM_DEFAULT);
            rope(q_proj,prompt_len,EMBEDDING_LENGTH);
            rope(k_proj_temp_buf,prompt_len,KV_DIM);

            for(int token_idx = 0; token_idx<prompt_len; token_idx+=BLOCK_SIZE){
                int num_token_to_cpy = prompt_len-token_idx;
                if(num_token_to_cpy>BLOCK_SIZE){
                    num_token_to_cpy = BLOCK_SIZE;
                }
                int block_idx = token_idx/BLOCK_SIZE;
                int block = block_table[slot * N_Layers * MAX_BLOCKS_PER_SEQ + layers * MAX_BLOCKS_PER_SEQ + block_idx];
                if(block==-1){
                    int physical_block_idx = freeblocks.back();
                    freeblocks.pop_back();
                    block = physical_block_idx;
                    block_table[slot * N_Layers * MAX_BLOCKS_PER_SEQ + layers * MAX_BLOCKS_PER_SEQ + block_idx]=block;
                }
                else{
                    assert(false && "must be -1 during prefill?!");
                }

                __nv_bfloat16 *k_cache_ptr = (__nv_bfloat16 *)((char *)kvcache + block*BLOCK_BYTES);
                __nv_bfloat16 *k_proj_ptr = k_proj_temp_buf + token_idx*KV_DIM;
                cudaMemcpy(k_cache_ptr,k_proj_ptr,num_token_to_cpy*KV_DIM*sizeof(__nv_bfloat16),cudaMemcpyDeviceToDevice);
                
                __nv_bfloat16 *v_cache_ptr = (__nv_bfloat16 *)((char *)kvcache + block * BLOCK_BYTES + V_OFFSET);
                __nv_bfloat16 *v_proj_ptr = v_proj_temp_buf + token_idx * KV_DIM;
                cudaMemcpy(v_cache_ptr, v_proj_ptr, num_token_to_cpy * KV_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
            }
            for (int i = 0; i < NUM_Q_HEADS; ++i){
                int k_head_idx = i / GQA_Q2K_RATIO;
                __nv_bfloat16 *q_head = q_proj + i * HEAD_DIM;
                __nv_bfloat16 *k_head = k_proj_temp_buf + k_head_idx * HEAD_DIM;
                __nv_bfloat16 *attn_score_head = prefill_attn_scores + prompt_len * prompt_len * i;
                cublasStatus_t attn_score_status = cublasGemmEx(cublashandle,
                                                                CUBLAS_OP_T,
                                                                CUBLAS_OP_N,
                                                                prompt_len,
                                                                prompt_len,
                                                                HEAD_DIM,
                                                                &attn_alpha,
                                                                k_head,
                                                                CUDA_R_16BF,
                                                                KV_DIM,
                                                                q_head,
                                                                CUDA_R_16BF,
                                                                EMBEDDING_LENGTH,
                                                                &attn_beta,
                                                                attn_score_head,
                                                                CUDA_R_16BF,
                                                                prompt_len,
                                                                CUBLAS_COMPUTE_32F,
                                                                CUBLAS_GEMM_DEFAULT);
            }
            casualmask(prefill_attn_scores, prompt_len);
            softmax(prefill_attn_scores, prompt_len);

            attn_scores_v = buf_2048_1;
            for(int i=0;i<NUM_Q_HEADS;++i){
                int v_head_idx = i / GQA_ATTN_SCORES_TO_V_RATIO;
                __nv_bfloat16 *attn_scores_head = prefill_attn_scores + i * prompt_len * prompt_len;
                __nv_bfloat16 *v_head = v_proj_temp_buf + v_head_idx * HEAD_DIM;
                __nv_bfloat16 *output_attn_scores_head = attn_scores_v + i * HEAD_DIM;
                cublasStatus_t attn_score_status = cublasGemmEx(cublashandle,
                                                                CUBLAS_OP_N,
                                                                CUBLAS_OP_N,
                                                                HEAD_DIM,
                                                                prompt_len,
                                                                prompt_len,
                                                                &attn_scores_v_alpha,
                                                                v_head,
                                                                CUDA_R_16BF,
                                                                KV_DIM,
                                                                attn_scores_head,
                                                                CUDA_R_16BF,
                                                                prompt_len,
                                                                &attn_scores_v_beta,
                                                                output_attn_scores_head,
                                                                CUDA_R_16BF,
                                                                EMBEDDING_LENGTH,
                                                                CUBLAS_COMPUTE_32F,
                                                                CUBLAS_GEMM_DEFAULT);
            }
            o_proj = buf_2048_2;
            cublasStatus_t o_proj_status = cublasGemmEx(cublashandle,
                                                        CUBLAS_OP_T,
                                                        CUBLAS_OP_N,
                                                        EMBEDDING_LENGTH,
                                                        prompt_len,
                                                        EMBEDDING_LENGTH,
                                                        &o_proj_alpha,
                                                        weights.w_o[layers],
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        attn_scores_v,
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        &o_proj_beta,
                                                        o_proj,
                                                        CUDA_R_16BF,
                                                        EMBEDDING_LENGTH,
                                                        CUBLAS_COMPUTE_32F,
                                                        CUBLAS_GEMM_DEFAULT);
            residualAdd(hidden_states, o_proj, prompt_len);
            rmsNorm(hidden_states,rms_norms,weights.post_attn_layernorms[layers],prompt_len);
            cublasStatus_t gate_status = cublasGemmEx(cublashandle,
                                                  CUBLAS_OP_T,
                                                  CUBLAS_OP_N,
                                                  HIDDEN_DIM,
                                                  prompt_len,
                                                  EMBEDDING_LENGTH,
                                                  &gate_alpha,
                                                  weights.mlp_gate_proj[layers],
                                                  CUDA_R_16BF,
                                                  EMBEDDING_LENGTH,
                                                  rms_norms,
                                                  CUDA_R_16BF,
                                                  EMBEDDING_LENGTH,
                                                  &gate_beta,
                                                  gate,
                                                  CUDA_R_16BF,
                                                  HIDDEN_DIM,
                                                  CUBLAS_COMPUTE_32F,
                                                  CUBLAS_GEMM_DEFAULT);
            cublasStatus_t up_status = cublasGemmEx(cublashandle,
                                                CUBLAS_OP_T,
                                                CUBLAS_OP_N,
                                                HIDDEN_DIM,
                                                prompt_len,
                                                EMBEDDING_LENGTH,
                                                &up_alpha,
                                                weights.mlp_up_proj[layers],
                                                CUDA_R_16BF,
                                                EMBEDDING_LENGTH,
                                                rms_norms,
                                                CUDA_R_16BF,
                                                EMBEDDING_LENGTH,
                                                &up_beta,
                                                up,
                                                CUDA_R_16BF,
                                                HIDDEN_DIM,
                                                CUBLAS_COMPUTE_32F,
                                                CUBLAS_GEMM_DEFAULT);
            silu(gate,up,prompt_len);
            down = buf_2048_2;
            cublasStatus_t down_status = cublasGemmEx(cublashandle,
                                                  CUBLAS_OP_T,
                                                  CUBLAS_OP_N,
                                                  EMBEDDING_LENGTH,
                                                  prompt_len,
                                                  HIDDEN_DIM,
                                                  &down_alpha,
                                                  weights.mlp_down_proj[layers],
                                                  CUDA_R_16BF,
                                                  HIDDEN_DIM,
                                                  gate,
                                                  CUDA_R_16BF,
                                                  HIDDEN_DIM,
                                                  &down_beta,
                                                  down,
                                                  CUDA_R_16BF,
                                                  EMBEDDING_LENGTH,
                                                  CUBLAS_COMPUTE_32F,
                                                  CUBLAS_GEMM_DEFAULT);
        residualAdd(hidden_states, down, prompt_len);
        }
    rmsNorm(hidden_states,rms_norms,weights.norm,prompt_len);

    cublasStatus_t embed_status = cublasGemmEx(cublashandle,
                                               CUBLAS_OP_T,
                                               CUBLAS_OP_N,
                                               VOCAB_SIZE,
                                               prompt_len,
                                               EMBEDDING_LENGTH,
                                               &embed_alpha,
                                               weights.embed_tokens,
                                               CUDA_R_16BF,
                                               EMBEDDING_LENGTH,
                                               rms_norms,
                                               CUDA_R_16BF,
                                               EMBEDDING_LENGTH,
                                               &embed_beta,
                                               embed_proj,
                                               CUDA_R_16BF,
                                               VOCAB_SIZE,
                                               CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT);
        
    cudaMemcpy(embed_proj_cpu.data(), embed_proj, sizeof(__nv_bfloat16) * prompt_len * VOCAB_SIZE, cudaMemcpyDeviceToHost);
    // TODO: argmaxkernel
    int last_token_offset = (prompt_len - 1) * VOCAB_SIZE;
    float max_token = (float)embed_proj_cpu[last_token_offset];
    int max_token_idx = 0;
    for (int token_idx = 0; token_idx < VOCAB_SIZE; ++token_idx){
        if ((float)embed_proj_cpu[token_idx + last_token_offset] > max_token){
            max_token = embed_proj_cpu[token_idx + last_token_offset];
            max_token_idx = token_idx;
        }
    }
    std::cout << "Output token: " << (float)max_token << ", token index: " << std::to_string(max_token_idx) << std::endl;

    generatedtokens[slot].push_back(max_token_idx);
    last_generated_token[slot] = max_token_idx;
    current_prompt_len[slot] = prompt_len;

    // TODO: without copy
    cudaMemcpy(block_table_gpu, block_table.data(), MAX_SEQUENCES * N_Layers * MAX_BLOCKS_PER_SEQ * sizeof(int), cudaMemcpyHostToDevice);
}



int main(int argc, char* argv[]){

    cublasHandle_t cublashandle;
    cublasStatus_t status = cublasCreate(&cublashandle);
    if (status != CUBLAS_STATUS_SUCCESS){
        std::cerr << "cuBLAS init failed, status: " << status << "\n";
        return 1;
    }

    Weights weights{};
    void *model_weights=nullptr;
    if(loader(weights, model_weights)!=0){
        return 1;
    }

    init_rope_frequencies(HEAD_DIM, MAX_SEQ_LEN, 500000.0f, 32.0f, 1.0f, 4.0f, 8192);

    __nv_bfloat16 *kvcache;
    cudaMalloc(&kvcache, KVCACHE_SIZE_BYTES);
    std::vector<int> freeblocks (NUM_BLOCKS);
    std::iota(freeblocks.begin(), freeblocks.end(), 0);
    std::vector<int> block_table(MAX_SEQUENCES * N_Layers * MAX_BLOCKS_PER_SEQ, -1);
    int *block_table_gpu;
    cudaMalloc(&block_table_gpu, MAX_SEQUENCES * N_Layers * MAX_BLOCKS_PER_SEQ * sizeof(int));

    // static prompts ( TODO: online prompting )
    // PROMPT 0 (What is 2+2?) - length 17
    std::queue<std::vector<int>> queue;
    queue.push({128000, 128006, 882, 128007, 271, 3923, 374, 220, 17, 10, 17, 30, 128009, 128006, 78191, 128007, 271});

    // PROMPT 1 (Name a color.) - length 14
    queue.push({128000, 128006, 882, 128007, 271, 678, 264, 1933, 13, 128009, 128006, 78191, 128007, 271});

    // PROMPT 2 (Say hello.) - length 13
    queue.push({128000, 128006, 882, 128007, 271, 46864, 24748, 13, 128009, 128006, 78191, 128007, 271});

    // PROMPT 3 (Capital of France?) - length 14
    queue.push({128000, 128006, 882, 128007, 271, 64693, 315, 9822, 30, 128009, 128006, 78191, 128007, 271});

    std::vector<bool> is_slot_free(BATCH_SIZE,true);
    std::vector<std::vector<int>> generatedtokens(BATCH_SIZE);
    std::vector<int> last_generated_token(BATCH_SIZE);
    std::vector<int> current_prompt_len(BATCH_SIZE,0);

    std::vector<int> active_slots;
    std::vector<int> active_tokens;

    int *gpu_active_slots;
    cudaMalloc(&gpu_active_slots, BATCH_SIZE * sizeof(int));
    int *gpu_seq_lens;
    cudaMalloc(&gpu_seq_lens, BATCH_SIZE * sizeof(int));

    std::vector<int> prompt;
    int prompt_len;
    int *gpu_input_tokens;
    cudaMalloc(&gpu_input_tokens, MAX_PROMPT_LENGTH*sizeof(int));
    __nv_bfloat16 *input_embeddings;
    cudaMalloc(&input_embeddings, MAX_PROMPT_LENGTH*sizeof(__nv_bfloat16)*EMBEDDING_LENGTH);

    __nv_bfloat16 *hidden_states;
    cudaMalloc(&hidden_states,MAX_BUFFER_SIZE * sizeof(__nv_bfloat16) * EMBEDDING_LENGTH);

    __nv_bfloat16 *rms_norms;
    cudaMalloc(&rms_norms, MAX_BUFFER_SIZE * sizeof(__nv_bfloat16) * EMBEDDING_LENGTH);

    __nv_bfloat16 *buf_2048_1; // shared between q_proj and attn_scores_v
    cudaMalloc(&buf_2048_1, MAX_BUFFER_SIZE * sizeof(__nv_bfloat16) * EMBEDDING_LENGTH);

    __nv_bfloat16 *q_proj;
    float q_proj_alpha = 1.0f;
    float q_proj_beta = 0.0f;

    __nv_bfloat16 *k_proj_temp_buf;
    cudaMalloc(&k_proj_temp_buf, MAX_PROMPT_LEN * KV_DIM * sizeof(__nv_bfloat16));
    __nv_bfloat16 *v_proj_temp_buf;
    cudaMalloc(&v_proj_temp_buf, MAX_PROMPT_LEN * KV_DIM * sizeof(__nv_bfloat16));
    float k_proj_alpha = 1.0f;
    float k_proj_beta = 0.0f;
    float v_proj_alpha = 1.0f;
    float v_proj_beta = 0.0f;

    __nv_bfloat16 *prefill_attn_scores;
    cudaMalloc(&prefill_attn_scores, MAX_PROMPT_LEN * MAX_PROMPT_LEN * sizeof(__nv_bfloat16) * NUM_Q_HEADS);
    float attn_alpha = 1.0f / 8.0f;
    float attn_beta = 0.0f;

    __nv_bfloat16 *attn_scores_v;
    float attn_scores_v_alpha = 1.0f;
    float attn_scores_v_beta = 0.0f;

    __nv_bfloat16 *buf_2048_2; // shared between o_proj and down
    cudaMalloc(&buf_2048_2, MAX_BUFFER_SIZE * sizeof(__nv_bfloat16) * EMBEDDING_LENGTH);
    __nv_bfloat16 *o_proj;
    float o_proj_alpha = 1.0f;
    float o_proj_beta = 0.0f;

    __nv_bfloat16 *gate;
    cudaMalloc(&gate, MAX_BUFFER_SIZE * sizeof(__nv_bfloat16) * HIDDEN_DIM);
    float gate_alpha = 1.0f;
    float gate_beta = 0.0f;

    __nv_bfloat16 *up;
    cudaMalloc(&up, MAX_BUFFER_SIZE * sizeof(__nv_bfloat16) * HIDDEN_DIM);
    float up_alpha = 1.0f;
    float up_beta = 0.0f;

    __nv_bfloat16 *down;
    float down_alpha = 1.0f;
    float down_beta = 0.0f;

    __nv_bfloat16 *embed_proj;
    cudaMalloc(&embed_proj, sizeof(__nv_bfloat16) * MAX_BUFFER_SIZE * VOCAB_SIZE);
    float embed_alpha = 1.0f;
    float embed_beta = 0.0f;

    std::vector<__nv_bfloat16> embed_proj_cpu;
    embed_proj_cpu.resize(MAX_BUFFER_SIZE * VOCAB_SIZE);
    // decode-only allocation
    int *gpu_last_tokens;
    cudaMalloc(&gpu_last_tokens, BATCH_SIZE * sizeof(int));
    // TODO : argmax kernel

    __nv_bfloat16 *k_proj_batched_buffer;
    cudaMalloc(&k_proj_batched_buffer, BATCH_SIZE * sizeof(__nv_bfloat16) * KV_DIM);
    __nv_bfloat16 *v_proj_batched_buffer;
    cudaMalloc(&v_proj_batched_buffer, BATCH_SIZE * sizeof(__nv_bfloat16) * KV_DIM);

    for(int slot = 0; slot<is_slot_free.size() && !queue.size();++slot){
        if(!is_slot_free[slot]){continue;}
        prefill(prompt, queue, prompt_len, is_slot_free, slot, gpu_input_tokens, input_embeddings, weights, hidden_states, rms_norms, q_proj, buf_2048_1, cublashandle, q_proj_alpha, q_proj_beta, k_proj_alpha, k_proj_beta, v_proj_alpha, v_proj_beta, prefill_attn_scores, attn_alpha, attn_beta, attn_scores_v, attn_scores_v_alpha, attn_scores_v_beta, o_proj, buf_2048_2, o_proj_alpha, o_proj_beta, gate_alpha, gate_beta, gate, up_alpha, up_beta, up, down, down_alpha, down_beta, embed_alpha, embed_beta, embed_proj, embed_proj_cpu, generatedtokens, last_generated_token, current_prompt_len, k_proj_temp_buf, v_proj_temp_buf, block_table, block_table_gpu, freeblocks, kvcache);
    }

    cudaFree(model_weights);
    return 0;
}