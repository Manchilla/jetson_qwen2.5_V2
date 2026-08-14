#include "qwen_plugin_kernels.h"

#include <cuda_fp16.h>
#include <cstddef>

namespace {

__global__ void decode_attention_kernel(
    const half* q,
    const half* k_cache,
    const half* v_cache,
    half* out,
    const int* past_len_ptr,
    int q_heads,
    int kv_heads,
    int static_past_len,
    int head_dim,
    int max_seq_len) {
  int q_head = blockIdx.x;
  int tid = threadIdx.x;
  if (q_head >= q_heads || tid >= head_dim) {
    return;
  }

  int kv_head = q_head / (q_heads / kv_heads);
  int past_len = past_len_ptr != nullptr ? *past_len_ptr : static_past_len;
  int total_len = past_len + 1;
  if (total_len > max_seq_len) {
    total_len = max_seq_len;
  }
  const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

  extern __shared__ float shared[];
  float* score = shared;
  float* q_shared = score + total_len;
  float* reduce = q_shared + head_dim;

  //把 Q 搬进 Shared Memory
  q_shared[tid] = __half2float(q[q_head * head_dim + tid]);
  __syncthreads();

  //计算Q*K^T
  for (int pos = 0; pos < total_len; ++pos) {
    float partial = 0.0f;
    for (int dim = tid; dim < head_dim; dim += blockDim.x) {
      float qv = q_shared[dim];
      int k_offset = (kv_head * max_seq_len + pos) * head_dim + dim;
      float kv = __half2float(k_cache[k_offset]);
      partial += qv * kv;
    }
    reduce[tid] = partial;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (tid < stride) {
        reduce[tid] += reduce[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      score[pos] = reduce[0] * inv_sqrt_d;
    }
    __syncthreads();
  }

  float local_max = -3.402823466e+38F;
  for (int pos = tid; pos < total_len; pos += blockDim.x) {
    local_max = fmaxf(local_max, score[pos]);
  }
  reduce[tid] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
    }
    __syncthreads();
  }
  float max_score = reduce[0];

  float local_sum = 0.0f;
  for (int pos = tid; pos < total_len; pos += blockDim.x) {
    float e = expf(score[pos] - max_score);
    score[pos] = e;
    local_sum += e;
  }
  reduce[tid] = local_sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce[tid] += reduce[tid + stride];
    }
    __syncthreads();
  }
  float denom = fmaxf(reduce[0], 1.0e-20f);

  for (int dim = tid; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int pos = 0; pos < total_len; ++pos) {
      float prob = score[pos] / denom;
      int v_offset = (kv_head * max_seq_len + pos) * head_dim + dim;
      acc += prob * __half2float(v_cache[v_offset]);
    }
    out[q_head * head_dim + dim] = __float2half(acc);
  }
}

}  // namespace

extern "C" cudaError_t qwen_decode_attention_fp16(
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
    cudaStream_t stream) {
  dim3 grid(q_heads);
  dim3 block(head_dim);
  std::size_t shared_bytes = static_cast<std::size_t>(max_seq_len + 2 * head_dim) * sizeof(float);
  decode_attention_kernel<<<grid, block, shared_bytes, stream>>>(
      q, k_cache, v_cache, out, past_len, q_heads, kv_heads, static_past_len, head_dim, max_seq_len);
  return cudaGetLastError();
}
