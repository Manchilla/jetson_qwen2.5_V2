#include "qwen_plugin_kernels.h"

#include <cuda_fp16.h>
#include <math_constants.h>

namespace {

  //对两个维度执行一次 RoPE 旋转。
__device__ void apply_rope_half_pair(half& first, half& second, int position, int pair_idx, int head_dim, float rope_theta) {
  float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair_idx) / static_cast<float>(head_dim));
  float angle = static_cast<float>(position) * inv_freq;
  float c = cosf(angle);
  float s = sinf(angle);
  float x0 = __half2float(first);
  float x1 = __half2float(second);
  first = __float2half(x0 * c - x1 * s);
  second = __float2half(x0 * s + x1 * c);
}

__global__ void rope_update_kernel(
    const half* q,
    const half* k,
    const half* v,
    half* q_out,
    half* k_out,
    half* k_cache,
    half* v_cache,
    const int* past_len_ptr,
    int q_heads,
    int kv_heads,
    int seq_len,
    int head_dim,
    int max_seq_len,
    int static_past_len,
    float rope_theta) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int kv_total = kv_heads * seq_len * head_dim;
  int q_total = q_heads * seq_len * head_dim;
  int past_len = past_len_ptr != nullptr ? *past_len_ptr : static_past_len;

  if (idx < q_total) {
    int dim = idx % head_dim;
    int token = (idx / head_dim) % seq_len;
    int half_dim = head_dim / 2;
    if (dim < half_dim) {
      int base = idx;
      half first = q[base];
      half second = q[base + half_dim];
      apply_rope_half_pair(first, second, past_len + token, dim, head_dim, rope_theta);
      q_out[base] = first;
      q_out[base + half_dim] = second;
    }
  }

  if (idx < kv_total) {
    int dim = idx % head_dim;
    int token = (idx / head_dim) % seq_len;
    int head = (idx / head_dim / seq_len) % kv_heads;
    int cache_offset = ((head * max_seq_len + (past_len + token)) * head_dim + dim);
    int half_dim = head_dim / 2;
    if (dim < half_dim) {
      int base = idx;
      half first = k[base];
      half second = k[base + half_dim];
      apply_rope_half_pair(first, second, past_len + token, dim, head_dim, rope_theta);
      if (k_out != nullptr) {
        k_out[base] = first;
        k_out[base + half_dim] = second;
      }
      k_cache[cache_offset] = first;
      k_cache[cache_offset + half_dim] = second;
    }
    v_cache[cache_offset] = v[idx];
  }
}

}  // namespace

extern "C" cudaError_t qwen_rope_kv_cache_update_fp16(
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
    cudaStream_t stream) {
  int total = (q_heads > kv_heads ? q_heads : kv_heads) * seq_len * head_dim;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;
  rope_update_kernel<<<blocks, threads, 0, stream>>>(
      q,
      k,
      v,
      q_out,
      k_out,
      k_cache,
      v_cache,
      past_len,
      q_heads,
      kv_heads,
      seq_len,
      head_dim,
      max_seq_len,
      static_past_len,
      rope_theta);
  return cudaGetLastError();
}
