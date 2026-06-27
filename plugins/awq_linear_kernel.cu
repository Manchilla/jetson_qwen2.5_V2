#include "qwen_plugin_kernels.h"

#include <cuda_fp16.h>

namespace {

__global__ void linear_smoke_kernel(
    const half* x,
    const half* w,
    half* y,
    int rows,
    int in_features,
    int out_features) {
  int row = blockIdx.y;
  int out_col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || out_col >= out_features) {
    return;
  }

  float acc = 0.0f;
  for (int in_col = 0; in_col < in_features; ++in_col) {
    // This smoke kernel consumes already-dequantized FP16 weights. The real
    // AWQ path will replace this loop with packed INT4 unpack + group dequant.
    float xv = __half2float(x[row * in_features + in_col]);
    float wv = __half2float(w[out_col * in_features + in_col]);
    acc += xv * wv;
  }
  y[row * out_features + out_col] = __float2half(acc);
}

__device__ __forceinline__ int unpack_int4(std::int32_t packed, int nibble) {
  std::uint32_t bits = static_cast<std::uint32_t>(packed);
  return static_cast<int>((bits >> (4 * nibble)) & 0xFU);
}

__device__ __forceinline__ int awq_nibble_for_logical_col(int logical_col_mod8) {
  // AutoAWQ GEMM packs logical output columns in [0,2,4,6,1,3,5,7].
  constexpr int reverse_order[8] = {0, 4, 1, 5, 2, 6, 3, 7};
  return reverse_order[logical_col_mod8];
}

__global__ void awq_linear_w4a16_kernel(
    const half* x,
    const std::int32_t* qweight,
    const std::int32_t* qzeros,
    const half* scales,
    half* y,
    int rows,
    int in_features,
    int out_features,
    int out_packed,
    int group_size) {
  int row = blockIdx.y;
  int out_col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || out_col >= out_features) {
    return;
  }

  int pack_col = out_col >> 3;
  int nibble = awq_nibble_for_logical_col(out_col & 7);
  float acc = 0.0f;
  for (int in_col = 0; in_col < in_features; ++in_col) {
    int group = in_col / group_size;
    int w = unpack_int4(qweight[in_col * out_packed + pack_col], nibble);
    int z = unpack_int4(qzeros[group * out_packed + pack_col], nibble);
    float scale = __half2float(scales[group * out_features + out_col]);
    float xv = __half2float(x[row * in_features + in_col]);
    acc += xv * (static_cast<float>(w - z) * scale);
  }
  y[row * out_features + out_col] = __float2half(acc);
}

__global__ void awq_linear_w4a16_gemv_pack8_kernel(
    const half* x,
    const std::int32_t* qweight,
    const std::int32_t* qzeros,
    const half* scales,
    half* y,
    int in_features,
    int out_features,
    int out_packed,
    int group_size) {
  constexpr int kPackCols = 8;
  int pack_col = blockIdx.x;
  int base_out_col = pack_col * kPackCols;
  float thread_acc[kPackCols] = {};
  __shared__ std::int32_t shared_z;
  __shared__ float shared_scales[kPackCols];

  for (int group_start = 0; group_start < in_features; group_start += blockDim.x) {
    int group = group_start / group_size;
    if (threadIdx.x == 0) {
      shared_z = qzeros[group * out_packed + pack_col];
    }
    if (threadIdx.x < kPackCols) {
      int out_col = base_out_col + threadIdx.x;
      shared_scales[threadIdx.x] =
          out_col < out_features ? __half2float(scales[group * out_features + out_col]) : 0.0f;
    }
    __syncthreads();

    int in_col = group_start + threadIdx.x;
    if (in_col < in_features) {
      std::int32_t packed_w = qweight[in_col * out_packed + pack_col];
      float xv = __half2float(x[in_col]);
#pragma unroll
      for (int lane = 0; lane < kPackCols; ++lane) {
        int out_col = base_out_col + lane;
        if (out_col < out_features) {
          int nibble = awq_nibble_for_logical_col(lane);
          int w = unpack_int4(packed_w, nibble);
          int z = unpack_int4(shared_z, nibble);
          float scale = shared_scales[lane];
          thread_acc[lane] += xv * (static_cast<float>(w - z) * scale);
        }
      }
    }
    __syncthreads();
  }

  extern __shared__ float partial_sums[];
#pragma unroll
  for (int lane = 0; lane < kPackCols; ++lane) {
    partial_sums[lane * blockDim.x + threadIdx.x] = thread_acc[lane];
  }
  __syncthreads();

  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
#pragma unroll
      for (int lane = 0; lane < kPackCols; ++lane) {
        partial_sums[lane * blockDim.x + threadIdx.x] += partial_sums[lane * blockDim.x + threadIdx.x + stride];
      }
    }
    __syncthreads();
  }

  if (threadIdx.x < kPackCols) {
    int out_col = base_out_col + threadIdx.x;
    if (out_col < out_features) {
      y[out_col] = __float2half(partial_sums[threadIdx.x * blockDim.x]);
    }
  }
}

}  // namespace

extern "C" cudaError_t qwen_awq_linear_smoke_fp16(
    const half* x,
    const half* dequant_weight,
    half* y,
    int rows,
    int in_features,
    int out_features,
    cudaStream_t stream) {
  dim3 block(128);
  dim3 grid((out_features + block.x - 1) / block.x, rows);
  linear_smoke_kernel<<<grid, block, 0, stream>>>(x, dequant_weight, y, rows, in_features, out_features);
  return cudaGetLastError();
}

extern "C" cudaError_t qwen_awq_linear_w4a16_fp16(
    const half* x,
    const std::int32_t* qweight,
    const std::int32_t* qzeros,
    const half* scales,
    half* y,
    int rows,
    int in_features,
    int out_features,
    int group_size,
    cudaStream_t stream) {
  int out_packed = (out_features + 7) / 8;
  if (rows == 1 && group_size == 128) {
    dim3 block(128);
    dim3 grid(out_packed);
    std::size_t shared_bytes = 8 * block.x * sizeof(float);
    awq_linear_w4a16_gemv_pack8_kernel<<<grid, block, shared_bytes, stream>>>(
        x, qweight, qzeros, scales, y, in_features, out_features, out_packed, group_size);
    return cudaGetLastError();
  }
  dim3 block(128);
  dim3 grid((out_features + block.x - 1) / block.x, rows);
  awq_linear_w4a16_kernel<<<grid, block, 0, stream>>>(
      x, qweight, qzeros, scales, y, rows, in_features, out_features, out_packed, group_size);
  return cudaGetLastError();
}
