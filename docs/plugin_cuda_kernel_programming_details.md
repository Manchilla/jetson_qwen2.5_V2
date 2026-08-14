# 三个 Plugin 的 CUDA Kernel 编程细节

本文只说明当前项目中三个 TensorRT plugin 背后的 CUDA kernel 编程细节，不展开 plugin 如何注册、如何加入 TensorRT layer、如何序列化到 `.plan` 等 C++ plugin 接入流程。

涉及的 CUDA 文件是：

```text
plugins/awq_linear_kernel.cu
plugins/rope_kv_cache_kernel.cu
plugins/decode_attention_kernel.cu
```

三个 kernel 的职责分别是：

| CUDA 文件 | 核心 kernel | 主要作用 |
|---|---|---|
| `awq_linear_kernel.cu` | `awq_linear_w4a16_kernel` / `awq_linear_w4a16_gemv_pack8_kernel` | 直接消费 AWQ INT4 packed 权重，执行 unpack、dequant、Linear/GEMV，输出 FP16 |
| `rope_kv_cache_kernel.cu` | `rope_update_kernel` | 对 Q/K 做 RoPE，把 RoPE 后 K 写入 K cache，把原始 V 写入 V cache |
| `decode_attention_kernel.cu` | `decode_attention_kernel` | decode 阶段读取 K/V cache，对当前 token 做单 token attention |

## 1. AWQ Linear CUDA Kernel

### 1.1 输入输出与数据布局

正式 AWQ 路径的 host wrapper 是：

```cpp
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
    cudaStream_t stream)
```

其中：

- `x`: FP16 activation，逻辑 shape 是 `[rows, in_features]`。
- `qweight`: packed INT4 weight，逻辑 shape 是 `[in_features, out_packed]`，其中 `out_packed = ceil(out_features / 8)`。
- `qzeros`: packed INT4 zero point，逻辑 shape 是 `[num_groups, out_packed]`。
- `scales`: FP16 scale，逻辑 shape 是 `[num_groups, out_features]`。
- `y`: FP16 output，逻辑 shape 是 `[rows, out_features]`。

W4A16 的含义是：

```text
weight: INT4 packed
activation: FP16
accumulator: float
output: FP16
```

kernel 中每个 INT4 权重的反量化公式是：

```text
dequant_w = (w_int4 - zero_int4) * scale
y[row, out_col] += x[row, in_col] * dequant_w
```

### 1.2 INT4 unpack 与 AutoAWQ nibble 顺序

每个 `int32` 中有 8 个 4-bit 值。基础 unpack 函数是：

```cpp
__device__ __forceinline__ int unpack_int4(std::int32_t packed, int nibble) {
  std::uint32_t bits = static_cast<std::uint32_t>(packed);
  return static_cast<int>((bits >> (4 * nibble)) & 0xFU);
}
```

这里的 `nibble` 表示读取第几个 4-bit 槽：

```text
nibble 0 -> bit [3:0]
nibble 1 -> bit [7:4]
...
nibble 7 -> bit [31:28]
```

当前 AutoAWQ GEMM layout 不是简单的逻辑列顺序。代码中使用：

```cpp
__device__ __forceinline__ int awq_nibble_for_logical_col(int logical_col_mod8) {
  constexpr int reverse_order[8] = {0, 4, 1, 5, 2, 6, 3, 7};
  return reverse_order[logical_col_mod8];
}
```

含义是：

```text
逻辑输出列 out_col % 8:  0 1 2 3 4 5 6 7
实际 nibble index:       0 4 1 5 2 6 3 7
```

这个映射很关键。如果顺序错了，解出来的权重和 zero point 会落到错误输出通道，Linear 输出会明显错误。

### 1.3 General GEMM kernel：`awq_linear_w4a16_kernel`

该 kernel 用于 `rows > 1`，典型场景是 prefill 或较长 sequence：

```cpp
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
    int group_size)
```

线程映射是：

```cpp
int row = blockIdx.y;
int out_col = blockIdx.x * blockDim.x + threadIdx.x;
```

也就是一个 thread 负责计算一个输出元素：

```text
y[row, out_col]
```

grid/block 配置来自 host wrapper：

```cpp
dim3 block(128);
dim3 grid((out_features + block.x - 1) / block.x, rows);
```

所以：

- `grid.x` 覆盖输出通道。
- `grid.y` 覆盖 `rows`。
- `block.x = 128`，每个 block 中最多 128 个输出列 thread。

核心循环是：

```cpp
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
```

关键点：

- `pack_col = out_col / 8`，定位 packed output column。
- `nibble = awq_nibble_for_logical_col(out_col % 8)`，定位当前逻辑输出列在 packed int32 里的真实 nibble。
- `group = in_col / group_size`，定位 group-wise zero/scale。
- `qweight[in_col * out_packed + pack_col]` 读取当前输入列和 packed 输出列的 8 个 INT4 weight。
- `qzeros[group * out_packed + pack_col]` 读取当前 group 和 packed 输出列的 8 个 zero。
- `scales[group * out_features + out_col]` 每个输出通道都有自己的 scale。
- `acc` 用 float 累加，最后转回 FP16。

这个 kernel 的优点是结构简单，支持任意 `rows`。缺点是 decode 单 token 时相邻 8 个输出列会重复读取同一个 packed qweight/qzero，所以项目又写了 packed-8 GEMV kernel。

### 1.4 Decode packed-8 GEMV kernel：`awq_linear_w4a16_gemv_pack8_kernel`

当 `rows == 1` 时，host wrapper 会走 decode 专用 kernel：

```cpp
if (rows == 1) {
  dim3 block(128);
  dim3 grid(out_packed);
  std::size_t shared_bytes = 8 * block.x * sizeof(float);
  awq_linear_w4a16_gemv_pack8_kernel<<<grid, block, shared_bytes, stream>>>(
      x, qweight, qzeros, scales, y, in_features, out_features, out_packed, group_size);
}
```

这个 kernel 的并行粒度是：

```text
一个 block 负责一个 pack_col
一个 pack_col 对应最多 8 个真实输出通道
```

核心代码：

```cpp
constexpr int kPackCols = 8;
int pack_col = blockIdx.x;
int base_out_col = pack_col * kPackCols;
float thread_acc[kPackCols] = {};

for (int in_col = threadIdx.x; in_col < in_features; in_col += blockDim.x) {
  int group = in_col / group_size;
  std::int32_t packed_w = qweight[in_col * out_packed + pack_col];
  std::int32_t packed_z = qzeros[group * out_packed + pack_col];
  float xv = __half2float(x[in_col]);
#pragma unroll
  for (int lane = 0; lane < kPackCols; ++lane) {
    int out_col = base_out_col + lane;
    if (out_col < out_features) {
      int nibble = awq_nibble_for_logical_col(lane);
      int w = unpack_int4(packed_w, nibble);
      int z = unpack_int4(packed_z, nibble);
      float scale = __half2float(scales[group * out_features + out_col]);
      thread_acc[lane] += xv * (static_cast<float>(w - z) * scale);
    }
  }
}
```

与 general kernel 不同，这里一次读取：

```text
packed_w = qweight[in_col, pack_col]
packed_z = qzeros[group, pack_col]
```

然后在 `lane=0..7` 中同时解出最多 8 个输出通道的值。这样可以减少：

- 重复读取同一个 packed int32。
- 重复 unpack。
- decode 单 token 下的 block 数量。

每个 thread 只负责一部分 `in_col`，所以需要 block 内 reduction。shared memory 布局是：

```text
partial_sums[lane * blockDim.x + threadIdx.x]
```

也就是 8 个 lane，每个 lane 有 `blockDim.x` 个 partial sum。

reduction 代码：

```cpp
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
      partial_sums[lane * blockDim.x + threadIdx.x] +=
          partial_sums[lane * blockDim.x + threadIdx.x + stride];
    }
  }
  __syncthreads();
}
```

最后由前 8 个 thread 写出：

```cpp
if (threadIdx.x < kPackCols) {
  int out_col = base_out_col + threadIdx.x;
  if (out_col < out_features) {
    y[out_col] = __float2half(partial_sums[threadIdx.x * blockDim.x]);
  }
}
```

这个 decode kernel 的设计重点是让计算粒度贴近 AWQ packed layout，而不是每个输出列独立重复读取同一份 packed 数据。

### 1.5 smoke kernel

文件里还有一个 `linear_smoke_kernel`：

```cpp
__global__ void linear_smoke_kernel(
    const half* x,
    const half* w,
    half* y,
    int rows,
    int in_features,
    int out_features)
```

它消费的是已经 dequant 的 FP16 weight，不是正式 AWQ INT4 path。它主要用于早期 smoke 验证，不执行 packed INT4 unpack 和 group-wise dequant。

## 2. RoPE + KV Cache CUDA Kernel

### 2.1 输入输出与 cache 约定

host wrapper 是：

```cpp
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
    cudaStream_t stream)
```

输入输出约定：

- `q`: 输入 Q，逻辑 shape 是 `[q_heads, seq_len, head_dim]`。
- `k`: 输入 K，逻辑 shape 是 `[kv_heads, seq_len, head_dim]`。
- `v`: 输入 V，逻辑 shape 是 `[kv_heads, seq_len, head_dim]`。
- `q_out`: RoPE 后 Q。
- `k_out`: RoPE 后 K。
- `k_cache`: 外部 K cache，逻辑 shape 是 `[kv_heads, max_seq_len, head_dim]`。
- `v_cache`: 外部 V cache，逻辑 shape 是 `[kv_heads, max_seq_len, head_dim]`。
- `past_len`: decode 阶段可传入 runtime past length；为空时使用 `static_past_len`。

cache 内容非常重要：

```text
k_cache 保存 RoPE 后的 K，即 k_rope
v_cache 保存原始 V，不做 RoPE
```

也就是：

```text
k_cache[pos] = RoPE(K[pos])
v_cache[pos] = V[pos]
```

原因是 attention score 使用 `Q_rope dot K_rope`，而 V 只参与 softmax 后的加权求和，不做位置旋转。

### 2.2 RoPE 单 pair 计算

RoPE 的基础函数是：

```cpp
__device__ void apply_rope_half_pair(
    half& first,
    half& second,
    int position,
    int pair_idx,
    int head_dim,
    float rope_theta)
```

代码：

```cpp
float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair_idx) / static_cast<float>(head_dim));
float angle = static_cast<float>(position) * inv_freq;
float c = cosf(angle);
float s = sinf(angle);
float x0 = __half2float(first);
float x1 = __half2float(second);
first = __float2half(x0 * c - x1 * s);
second = __float2half(x0 * s + x1 * c);
```

当前实现把 head dimension 分成前后两半，对 `(dim, dim + head_dim/2)` 做旋转：

```text
first  = x[dim]
second = x[dim + half_dim]
```

这对应 Qwen 的 rotate-half 风格，而不是相邻维度两两配对。

### 2.3 线程映射

kernel wrapper 使用：

```cpp
int total = (q_heads > kv_heads ? q_heads : kv_heads) * seq_len * head_dim;
int threads = 256;
int blocks = (total + threads - 1) / threads;
```

每个 thread 对应一个 flatten `idx`。kernel 内部分两段处理：

- `idx < q_total` 时处理 Q。
- `idx < kv_total` 时处理 K/V。

因为 `q_heads` 可能大于 `kv_heads`，`total` 取二者最大，保证 Q 和 KV 两段都能覆盖。

### 2.4 Q 的 RoPE 输出

Q 分支：

```cpp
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
```

关键点：

- 只有 `dim < half_dim` 的 thread 做计算。
- 一个 thread 同时处理一对维度：`dim` 和 `dim + half_dim`。
- RoPE position 使用 `past_len + token`。
- 输出写到 `q_out`，不会写入 Q cache。

### 2.5 K 的 RoPE 与 K cache 写入

K/V 分支先计算索引：

```cpp
int dim = idx % head_dim;
int token = (idx / head_dim) % seq_len;
int head = (idx / head_dim / seq_len) % kv_heads;
int cache_offset = ((head * max_seq_len + (past_len + token)) * head_dim + dim);
```

K 的 RoPE 与写 cache：

```cpp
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
```

这里写入 K cache 的是 RoPE 后 K：

```text
k_cache[head, past_len + token, dim] = k_rope[head, token, dim]
```

由于一个 thread 处理 `(dim, dim + half_dim)` 两个值，所以它同时写：

```text
k_cache[cache_offset]
k_cache[cache_offset + half_dim]
```

### 2.6 V cache 写入

V 不做 RoPE，直接写：

```cpp
v_cache[cache_offset] = v[idx];
```

注意这个语句在 `if (dim < half_dim)` 外部，因此每个 `dim` 都会写一次 V cache。K 只在前半维度 thread 中成对写入；V 则按完整 `idx` 逐元素写入。

### 2.7 prefill 与 decode 的差异

prefill 通常是：

```text
seq_len = prompt_len
past_len = 0
```

写入：

```text
k_cache[:, token, :] = RoPE(K[:, token, :])
v_cache[:, token, :] = V[:, token, :]
```

decode 通常是：

```text
seq_len = 1
past_len = runtime input
```

写入：

```text
k_cache[:, past_len, :] = RoPE(K_current)
v_cache[:, past_len, :] = V_current
```

这就是后续 decode attention 可以直接读取历史 `K_rope` 和原始 `V` 的原因。

## 3. Decode Attention CUDA Kernel

### 3.1 输入输出与并行粒度

host wrapper 是：

```cpp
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
    cudaStream_t stream)
```

kernel launch：

```cpp
dim3 grid(q_heads);
dim3 block(head_dim);
std::size_t shared_bytes = static_cast<std::size_t>(max_seq_len + 2 * head_dim) * sizeof(float);
decode_attention_kernel<<<grid, block, shared_bytes, stream>>>(
    q, k_cache, v_cache, out, past_len, q_heads, kv_heads, static_past_len, head_dim, max_seq_len);
```

并行粒度：

```text
一个 block 负责一个 q_head
blockDim.x = head_dim
一个 thread 通常对应一个 head_dim 维度
```

当前 kernel 假设 `head_dim` 和 `blockDim.x` 对齐，项目中 Qwen head_dim 是 128，因此一个 head 用 128 个 thread。

### 3.2 GQA head 映射

decode attention 支持 GQA。Q head 数可能大于 KV head 数。映射逻辑：

```cpp
int q_head = blockIdx.x;
int kv_head = q_head / (q_heads / kv_heads);
```

例如 `q_heads=12`、`kv_heads=2`，则每 6 个 Q head 共享一个 KV head：

```text
q_head 0..5   -> kv_head 0
q_head 6..11  -> kv_head 1
```

### 3.3 past_len 与 total_len

kernel 中：

```cpp
int past_len = past_len_ptr != nullptr ? *past_len_ptr : static_past_len;
int total_len = past_len + 1;
if (total_len > max_seq_len) {
  total_len = max_seq_len;
}
```

decode 当前 token 已经通过 RoPE/KV cache update 写到 `past_len` 位置，所以 attention 需要看：

```text
pos = 0..past_len
total_len = past_len + 1
```

如果超过 `max_seq_len`，则截断到 `max_seq_len`，避免越界读取 cache。

### 3.4 shared memory 布局

kernel 使用一段动态 shared memory：

```cpp
extern __shared__ float shared[];
float* score = shared;
float* q_shared = score + total_len;
float* reduce = q_shared + head_dim;
```

逻辑布局是：

```text
score:    total_len 个 float，用于保存当前 q_head 对每个历史位置的 attention score 或 exp(score)
q_shared: head_dim 个 float，用于缓存当前 Q 向量
reduce:   head_dim 个 float，用于 block 内 reduction
```

注意：host wrapper 当前按 `max_seq_len + 2 * head_dim` 申请 shared memory，而不是按 runtime `total_len + 2 * head_dim`。kernel 内部的 `score` 实际只使用 `total_len` 个位置。

### 3.5 加载 Q 到 shared memory

```cpp
q_shared[tid] = __half2float(q[q_head * head_dim + tid]);
__syncthreads();
```

每个 thread 加载一个 Q 维度。后续每个 position 计算 QK score 时直接从 `q_shared` 读取 Q，避免重复从 global memory 读 Q。

### 3.6 计算 QK score

对每个历史位置 `pos`：

```cpp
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
  ...
  if (tid == 0) {
    score[pos] = reduce[0] * inv_sqrt_d;
  }
  __syncthreads();
}
```

这里的 `k_cache` 中已经是 RoPE 后 K，所以 score 实际是：

```text
score[pos] = dot(Q_rope_current, K_rope_cache[pos]) / sqrt(head_dim)
```

block 内 reduction：

```cpp
for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
  if (tid < stride) {
    reduce[tid] += reduce[tid + stride];
  }
  __syncthreads();
}
```

当 `blockDim.x == head_dim` 时，每个 thread 负责一个 dim，reduce 后 `reduce[0]` 就是完整 dot product。

### 3.7 softmax

softmax 分三步：求最大值、求 exp 和 sum、归一化。

求最大值：

```cpp
float local_max = -3.402823466e+38F;
for (int pos = tid; pos < total_len; pos += blockDim.x) {
  local_max = fmaxf(local_max, score[pos]);
}
reduce[tid] = local_max;
__syncthreads();
```

再用 block reduction 得到 `max_score`。

求 exp 和 sum：

```cpp
float local_sum = 0.0f;
for (int pos = tid; pos < total_len; pos += blockDim.x) {
  float e = expf(score[pos] - max_score);
  score[pos] = e;
  local_sum += e;
}
reduce[tid] = local_sum;
__syncthreads();
```

再 reduction 得到 denominator：

```cpp
float denom = fmaxf(reduce[0], 1.0e-20f);
```

这里用 `max_score` 做数值稳定处理，用 `1.0e-20f` 避免分母为 0。

### 3.8 加权 V 并写 output

最后每个维度计算：

```cpp
for (int dim = tid; dim < head_dim; dim += blockDim.x) {
  float acc = 0.0f;
  for (int pos = 0; pos < total_len; ++pos) {
    float prob = score[pos] / denom;
    int v_offset = (kv_head * max_seq_len + pos) * head_dim + dim;
    acc += prob * __half2float(v_cache[v_offset]);
  }
  out[q_head * head_dim + dim] = __float2half(acc);
}
```

这里：

- `score[pos] / denom` 是 softmax probability。
- `v_cache` 中保存的是原始 V。
- `acc` 用 float 累加。
- 输出转成 FP16。

输出 shape 对应：

```text
out[q_head, dim]
```

后续外层逻辑会把所有 head merge 回 hidden 维度。

## 4. 三个 CUDA Kernel 的配合关系

只看 CUDA kernel，当前推理中的核心数据流可以概括为：

```text
AWQ Linear kernel
  输入 FP16 activation + packed INT4 qweight/qzeros/scales
  输出 FP16 Q/K/V/O/MLP activation

RoPE + KV cache kernel
  输入 Q/K/V
  输出 q_rope/k_rope
  写入 k_cache = RoPE(K)
  写入 v_cache = V

Decode attention kernel
  输入 q_rope + k_cache + v_cache
  读取历史 RoPE(K) 与原始 V
  输出当前 token attention result
```

prefill 阶段通常会使用：

```text
AWQ Linear kernel
RoPE + KV cache kernel
TensorRT 原生 full attention 子图
```

decode 阶段通常会使用：

```text
AWQ Linear kernel
RoPE + KV cache kernel
Decode attention kernel
```

其中最关键的 cache 约定是：

```text
K cache = RoPE 后 K
V cache = 原始 V
```

`DecodeAttentionPlugin` 正是基于这个约定，直接计算：

```text
softmax(Q_rope_current * K_rope_cache^T / sqrt(head_dim)) * V_cache
```

## 5. 当前实现的编程特点与限制

### 5.1 编程特点

- 三个文件都通过 `extern "C" cudaError_t qwen_xxx(..., cudaStream_t stream)` 暴露 host wrapper。
- 所有 kernel launch 都使用调用方传入的 CUDA stream。
- 输入输出 tensor 主要使用 FP16，内部关键累加使用 float。
- AWQ Linear 避免提前反量化整张 FP16 weight，而是在 kernel 内即时 unpack/dequant。
- RoPE/KV cache kernel 把 RoPE 和 cache 写入融合在一次 kernel launch 中。
- Decode attention kernel 把 QK score、softmax、加权 V 都放在一个 block 内完成。

### 5.2 当前限制

- `awq_linear_w4a16_kernel` 的 general path 是一 thread 一个输出元素，结构清楚但不是高性能 GEMM 级实现。
- `awq_linear_w4a16_gemv_pack8_kernel` 专门优化 `rows == 1`，适合 decode 单 token。
- `rope_update_kernel` 中每个 thread 处理一个 flatten index，RoPE 使用 `powf/cosf/sinf` 即时计算，后续可考虑查表或更高效的 sin/cos 路径。
- `decode_attention_kernel` 使用一个 block 处理一个 q_head，适合当前 head_dim=128 的场景；如果 head_dim 或 max_seq_len 变化较大，需要重新评估 shared memory 与 blockDim。
- `qwen_decode_attention_fp16` host wrapper 当前按 `max_seq_len + 2 * head_dim` 申请 shared memory，kernel 实际只使用 `total_len + 2 * head_dim`。这实现简单，但 shared memory 申请不是最小值。
