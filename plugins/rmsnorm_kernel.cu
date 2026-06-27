#include "qwen_plugin_kernels.h"

#include <cuda_fp16.h>

namespace {

__global__ void rmsnorm_kernel(const half* x, const half* weight, half* y, int hidden, float eps) {
  int row = blockIdx.x;
  int tid = threadIdx.x;

  extern __shared__ float scratch[];
  float sum = 0.0f;
  for (int col = tid; col < hidden; col += blockDim.x) {
    float v = __half2float(x[row * hidden + col]);
    sum += v * v;
  }
  scratch[tid] = sum;
  __syncthreads();

  // Block reduction for mean(x^2). This simple version is correctness-first;
  // later performance work can replace it with warp reductions/vectorized IO.
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      scratch[tid] += scratch[tid + stride];
    }
    __syncthreads();
  }

  float inv_rms = rsqrtf(scratch[0] / static_cast<float>(hidden) + eps);
  for (int col = tid; col < hidden; col += blockDim.x) {
    float v = __half2float(x[row * hidden + col]);
    float w = __half2float(weight[col]);
    y[row * hidden + col] = __float2half(v * inv_rms * w);
  }
}

}  // namespace

extern "C" cudaError_t qwen_rmsnorm_fp16(
    const half* x,
    const half* weight,
    half* y,
    int rows,
    int hidden,
    float eps,
    cudaStream_t stream) {
  int threads = 256;
  rmsnorm_kernel<<<rows, threads, threads * sizeof(float), stream>>>(x, weight, y, hidden, eps);
  return cudaGetLastError();
}
