#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

cudaError_t qwen_rmsnorm_fp16(
    const half* x,
    const half* weight,
    half* y,
    int rows,
    int hidden,
    float eps,
    cudaStream_t stream);

cudaError_t qwen_rope_kv_cache_update_fp16(
    const half* q,
    const half* k,
    const half* v,
    half* q_out,
    half* k_out,
    half* k_cache,
    half* v_cache,
    const int* past_len,
    int q_heads,
    int kv_heads,
    int seq_len,
    int head_dim,
    int max_seq_len,
    int static_past_len,
    float rope_theta,
    cudaStream_t stream);

cudaError_t qwen_decode_attention_fp16(
    const half* q,
    const half* k_cache,
    const half* v_cache,
    half* out,
    const int* past_len,
    int q_heads,
    int kv_heads,
    int static_past_len,
    int head_dim,
    int max_seq_len,
    cudaStream_t stream);

cudaError_t qwen_awq_linear_smoke_fp16(
    const half* x,
    const half* dequant_weight,
    half* y,
    int rows,
    int in_features,
    int out_features,
    cudaStream_t stream);

cudaError_t qwen_awq_linear_w4a16_fp16(
    const half* x,
    const std::int32_t* qweight,
    const std::int32_t* qzeros,
    const half* scales,
    half* y,
    int rows,
    int in_features,
    int out_features,
    int group_size,
    cudaStream_t stream);

}
