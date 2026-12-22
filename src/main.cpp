#include <iostream>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <queue>
#include <fstream>
#include <cstdint>
#include <string.h>
#define JSON_USE_IMPLICIT_CONVERSIONS 0 // find out why
#include "../include/json.hpp"

using json = nlohmann::json;

constexpr int B_TO_MB = 1024 * 1024;
constexpr int B_TO_GB = 1024 * 1024 * 1024;
constexpr int N_Layers = 16;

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

int loader(Weights &weights){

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
    void *model_weights;
    cudaMalloc(&model_weights,max_offset); // model_weights ---> [0....max_offset]
    std::vector<char> model_weights_cpu;
    model_weights_cpu.resize(max_offset);
    model_safetensors.read(model_weights_cpu.data(),max_offset);
    cudaMemcpy(model_weights,model_weights_cpu.data(),max_offset,cudaMemcpyHostToDevice);
    model_safetensors.close();

    weights.embed_tokens = (__nv_bfloat16*)((char*)model_weights + offsets.at("model.embed_tokens.offset"));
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

int main(){
    return 0;
}