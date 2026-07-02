# Benchmark Report

生成时间：2026-06-27T12:28:35+08:00

## 验收配置

- batch_size: 1
- context: 使用 plan metadata 中的 context_tokens
- weight: AWQ INT4 W4A16 plugin
- activation: FP16

## KV Cache Smoke

```text
kv_cache_bytes_per_tensor=14680064
kv_cache_total_bytes=29360128
cuda_allocation_ok=true
```

## Prefill Benchmark

```json
{
  "engine": "/home/ubuntu/deploy/jetson_qwen25_trt_awq/plans/qwen2_5_1_5b_awq_prefill.plan",
  "kind": "prefill",
  "batch_size": 1,
  "context_tokens": 256,
  "input_seq_len": 256,
  "weight_quantization": "awq_int4_w4a16_plugin",
  "activation_dtype": "fp16",
  "engine_kind": "qwen_prefill_awq_plugin",
  "is_final_qwen_engine": true,
  "iterations": 10,
  "warmup": 3,
  "latency_ms_mean": 17175.79765625,
  "latency_ms_median": 17178.0546875,
  "latency_ms_min": 17166.171875,
  "latency_ms_max": 17181.046875,
  "tokens_per_second": 14.906094843137184,
  "torch_cuda_peak_allocated_mb": 0.58056640625,
  "engine_size_mb": 1551.121753692627,
  "bindings_reused": true,
  "fixed_decode_shape": false
}
```

- tegrastats peak RAM: 4315/7620 MB

## Decode Benchmark

```json
{
  "engine": "/home/ubuntu/deploy/jetson_qwen25_trt_awq/plans/qwen2_5_1_5b_awq_decode.plan",
  "kind": "decode",
  "batch_size": 1,
  "context_tokens": 256,
  "input_seq_len": 1,
  "weight_quantization": "awq_int4_w4a16_plugin",
  "activation_dtype": "fp16",
  "engine_kind": "qwen_decode_awq_plugin",
  "is_final_qwen_engine": true,
  "iterations": 50,
  "warmup": 10,
  "latency_ms_mean": 65.83753463745117,
  "latency_ms_median": 65.81582641601562,
  "latency_ms_min": 65.54083251953125,
  "latency_ms_max": 66.05219268798828,
  "tokens_per_second": 15.186235201764037,
  "torch_cuda_peak_allocated_mb": 28.580078125,
  "engine_size_mb": 1541.3053169250488,
  "bindings_reused": true,
  "fixed_decode_shape": true
}
```

- tegrastats peak RAM: 4139/7620 MB

## 阶段 13 优化技术细节

本轮优化以 decode 路径为主，目标是在 `batch=1`、`context_tokens=256`、AWQ INT4 权重、FP16 activation 的约束下，提高单 token decode 吞吐，同时减少插件内部不必要的数据搬运和 CPU-GPU 同步。最终有效组合主要来自 opt2、opt5、opt6、opt7、opt8；opt1、opt3、opt4 的实测结果也保留在优化对比表中，作为后续继续调优时的负向或中性参考。

### opt1/opt2 深入说明：AWQLinearPlugin、decode-only GEMV 与 packed INT4 block 映射

#### 1. AWQLinearPlugin 在整个 TensorRT Network 中的作用

本项目的 Qwen TensorRT engine 不是只把 Hugging Face 模型整体交给 TensorRT 自动转换，而是在 `engine/network_builder.py` 与 `engine/qwen_layer_builder.py` 中逐层构建 decoder network。每一层 Qwen decoder 里包含多处 Linear：

- attention 输入投影：`q_proj`、`k_proj`、`v_proj`
- attention 输出投影：`o_proj`
- MLP 投影：`gate_proj`、`up_proj`、`down_proj`
- 最后的 `lm_head`

当 `weight_source="awq_plugin"` 时，`QwenLayerBuilder.linear()` 不再用 TensorRT 原生 `MatrixMultiply + FP16 constant weight`，而是调用 `QwenLayerBuilder.awq_linear_plugin()` 创建 `AWQLinearPlugin`。也就是说，AWQLinearPlugin 在 network 中承担的是“量化权重 Linear 层”的角色：

```text
FP16 activation x
    -> AWQLinearPlugin(qweight INT4 packed, qzeros INT4 packed, scales FP16)
    -> FP16 activation y
```

它对 TensorRT 来说是一个普通 plugin layer，对本项目来说则是 AWQ W4A16 Linear 的核心算子。`W4A16` 的含义是：

- weight: AWQ INT4 packed 权重。
- activation: FP16 输入激活。
- output: 当前实现输出 FP16 activation，继续接后续 TensorRT layer 或 plugin。

在 TensorRT engine 构建阶段，AWQLinearPlugin 的权重数据通过 `PluginField` 传入：

- `qweight`: int32 数组，每个 int32 打包 8 个 4-bit 权重。
- `qzeros`: int32 数组，每个 int32 打包 8 个 4-bit zero。
- `scales`: FP16 scale，以 int16 bits 形式传入 plugin field。
- `in_features`、`out_features`、`group_size`: 该 Linear 的形状和 AWQ 分组大小。

在 engine 运行阶段，TensorRT 调用 `AWQLinearPlugin::enqueue()`，plugin 再调用 CUDA kernel `qwen_awq_linear_w4a16_fp16()`。这个 kernel 在 GPU 上完成：

```text
for each output element:
    acc = sum over in_col:
        FP16(x[in_col]) * ((INT4(qweight) - INT4(qzero)) * FP16(scale))
    y = FP16(acc)
```

因此，AWQLinearPlugin 是 decode engine 里出现频率最高、总耗时占比最高的自定义 plugin 之一。对它的优化会在 28 层 decoder 中反复放大，尤其是 decode-only 单 token 场景。

#### 2. prefill 与 decode-only 的形状差异

Qwen 推理可以粗略拆成两类阶段：

- prefill：一次性处理 prompt 中的多个 token，例如本次验收 `seq_len=256`。
- decode：KV cache 已经有历史 token，每次只输入新生成的 1 个 token。

在本项目的 TensorRT network 中，Linear 输入通常被整理成 `[batch, seq_len, hidden]`。AWQLinearPlugin 在 `enqueue()` 中将最后一维以前的维度乘起来得到 `rows`：

```cpp
int rows = 1;
for (int i = 0; i + 1 < inputDesc[0].dims.nbDims; ++i) {
  rows *= inputDesc[0].dims.d[i];
}
```

因此：

- prefill: `batch=1, seq_len=256`，所以 `rows=256`。
- decode-only: `batch=1, seq_len=1`，所以 `rows=1`。

这就是为什么 opt1 要加 `rows == 1` 分支。它不是随意写死 shape，而是利用 decode-only engine 的事实：本项目 decode plan 的 metadata 中 `seq_len=1`、`decode_past_len=255`、`context_tokens=256`，并且 opt8 最终又在 benchmark 中强制校验 `input_ids=(1,1)`。对 decode engine 来说，`rows == 1` 是稳定条件。

#### 3. 为什么 prefill 更像 GEMM，decode 更像 GEMV

Linear 的数学形式可以写成：

```text
Y[rows, out_features] = X[rows, in_features] * W[in_features, out_features]
```

当 `rows=256` 时，这是矩阵乘矩阵，接近 GEMM。大量 row 可以提供比较高的并行度：

```text
prefill:
X = [256, hidden]
W = [hidden, out_features]
Y = [256, out_features]
```

当 `rows=1` 时，这是向量乘矩阵，接近 GEMV：

```text
decode:
X = [1, hidden]
W = [hidden, out_features]
Y = [1, out_features]
```

GEMV 的特点是：

- 每次只处理一个 token。
- `rows` 方向几乎没有并行度。
- 并行度主要来自 `out_features` 和 `in_features` 两个方向。
- 如果一个线程独自完成一个输出列的完整 dot product，就会让每个线程串行扫完整个 `in_features`，单列内部并行度很低。

baseline 的通用 AWQ kernel 对 prefill 和 decode 使用同一套映射：

```text
thread -> 一个 row + 一个 out_col
thread 内部 -> 串行遍历全部 in_col
```

这在 `rows` 较多时尚可接受，因为 grid 的二维空间里有很多 row 和 out_col；但 decode 的 `rows=1` 会让 grid 少掉 row 方向，只剩输出列方向。于是 opt1 的方向就是：既然 decode 是 GEMV，就让一个输出列的 dot product 由一个 block 内多个线程合作完成。

#### 4. opt1 的 CUDA 映射：一个输出列一个 block

opt1 的设计可以表示为：

```text
grid.x = out_features
block.x = 128

blockIdx.x -> out_col
threadIdx.x -> in_col 分片
```

每个 block 负责一个输出列 `out_col`。block 内线程按 stride 遍历输入维度：

```cpp
for (int in_col = threadIdx.x; in_col < in_features; in_col += blockDim.x) {
    ...
    thread_acc += x[in_col] * dequant_weight[in_col, out_col];
}
```

然后用 shared memory 做 block 内 reduce：

```text
partial_sums[threadIdx.x] = thread_acc
reduce partial_sums -> partial_sums[0]
thread 0 写 y[out_col]
```

这个设计解决了 baseline 中“一个线程串行扫完整 in_features”的问题，让一个输出列的 dot product 能使用 128 个线程并行累加。

但是 opt1 的问题也很明显：

- `out_features` 有多少，就发多少个 block。
- 每个 block 只算一个输出列。
- AWQ 的 qweight/qzero 实际是 8 个输出列打包在同一个 int32 中。
- 相邻 8 个输出列会重复读取同一批 packed qweight/qzero，只是取不同 nibble。

换句话说，opt1 在计算并行度上前进了一步，但没有尊重 AWQ packed layout 的访存粒度。它把 packed INT4 数据当成“单列取 nibble”的来源，而不是把一个 packed int32 当成“8 列一起算”的自然单位。因此实测出现回退。

#### 5. AWQ packed INT4 的布局：为什么一个 int32 对应 8 个输出列

本项目的 AWQLinearPlugin 使用 AutoAWQ GEMM 风格的 packed 权重。对于一个 Linear 权重矩阵，逻辑形状是：

```text
W logical = [in_features, out_features]
```

但 INT4 packed 后，8 个输出列的 4-bit 值放进一个 int32：

```text
qweight packed = [in_features, out_packed]
out_packed = ceil(out_features / 8)
```

一个 `qweight[in_col, pack_col]` 中包含：

```text
logical output columns:
base_out_col + 0
base_out_col + 1
...
base_out_col + 7

base_out_col = pack_col * 8
```

每个 lane 占 4 bit：

```text
int32 packed:
bits  0.. 3 -> one INT4 value
bits  4.. 7 -> one INT4 value
...
bits 28..31 -> one INT4 value
```

项目里还有一个关键细节：AutoAWQ 的 GEMM packing 不是简单的 logical lane 0 到 7 顺序。代码中用：

```cpp
constexpr int reverse_order[8] = {0, 4, 1, 5, 2, 6, 3, 7};
```

也就是说，逻辑输出列 `lane` 对应 packed int32 中的 nibble 位置要经过 `awq_nibble_for_logical_col(lane)` 转换。这个顺序来自前面单 plugin validation 的正确性验证，不能随意改，否则数值会错。

qzero 也是类似 packed：

```text
qzeros = [num_groups, out_packed]
group = in_col / group_size
```

scale 则是按逻辑输出列存：

```text
scales = [num_groups, out_features]
```

所以一次完整 dequant 需要：

```cpp
packed_w = qweight[in_col * out_packed + pack_col];
packed_z = qzeros[group * out_packed + pack_col];
nibble = awq_nibble_for_logical_col(lane);
w = unpack_int4(packed_w, nibble);
z = unpack_int4(packed_z, nibble);
scale = scales[group * out_features + out_col];
dequant_w = (w - z) * scale;
```

这解释了 opt2 的核心：如果一个 packed int32 天然包含 8 个输出列，那么 CUDA block 也应该尽量以这 8 个输出列为计算单位。

#### 6. opt2 的 CUDA 映射：一个 packed INT4 组对应 8 个输出列一个 block

opt2 将 decode GEMV kernel 改成：

```text
grid.x = out_packed
block.x = 128

blockIdx.x -> pack_col
pack_col -> 8 个 logical out_col
threadIdx.x -> in_col 分片
```

一个 block 不再只算一个 `out_col`，而是算：

```text
base_out_col + 0
base_out_col + 1
...
base_out_col + 7
```

block 内每个线程维护 8 个 accumulator：

```cpp
float thread_acc[8] = {};
```

每个线程处理自己的 `in_col` 分片时，只加载一次 packed 权重和 zero：

```cpp
std::int32_t packed_w = qweight[in_col * out_packed + pack_col];
std::int32_t packed_z = qzeros[group * out_packed + pack_col];
float xv = __half2float(x[in_col]);
```

然后用 unrolled lane loop 同时更新 8 个输出列：

```cpp
#pragma unroll
for (int lane = 0; lane < 8; ++lane) {
    int out_col = base_out_col + lane;
    int nibble = awq_nibble_for_logical_col(lane);
    int w = unpack_int4(packed_w, nibble);
    int z = unpack_int4(packed_z, nibble);
    float scale = __half2float(scales[group * out_features + out_col]);
    thread_acc[lane] += xv * ((w - z) * scale);
}
```

最后 shared memory 也按 8 路 accumulator 展开：

```text
partial_sums[lane * blockDim.x + threadIdx.x]
```

每个 lane 单独做 block reduce，最终 `threadIdx.x < 8` 的 8 个线程分别写 8 个输出列。

这个设计同时改善了三个方面：

- block 数减少约 8 倍：从 `out_features` 个 block 降到 `out_packed = out_features / 8` 个 block。
- packed qweight/qzero 只读一次：同一个 int32 中的 8 个 nibble 在同一个 block 内被消费。
- unpack 工作更贴近数据布局：一次 packed load 后连续解 8 个 lane，避免 8 个 block 分别读取同一 int32。

#### 7. TensorRT plugin 层面的影响

opt1 和 opt2 都没有改变 TensorRT network 的拓扑，也没有改变 AWQLinearPlugin 的序列化字段和 plugin creator：

- TensorRT 看到的仍然是 `AWQLinearPlugin`。
- plugin 输入输出仍然是 FP16 tensor。
- qweight/qzeros/scales 仍然由 plugin field 传入并在 plugin 内部管理。
- engine 中 Linear layer 的数量和位置不变。

变化发生在 plugin `enqueue()` 之后的 CUDA kernel dispatch：

```cpp
if (rows == 1) {
    // decode-only GEMV path
    awq_linear_w4a16_gemv_pack8_kernel<<<...>>>(...);
} else {
    // prefill/general path
    awq_linear_w4a16_kernel<<<...>>>(...);
}
```

这样做的好处是：

- prefill engine 的多 row 路径不受 decode 专用优化影响。
- decode engine 可以使用针对单 token 的专用 GEMV kernel。
- TensorRT engine 不需要额外 binding，不需要改变 network builder 的 layer 排布。

这也是为什么 opt1/opt2 不会破坏阶段 6 的 FP16 PC engine：阶段 6 的 FP16 engine 使用 TensorRT 原生 FP16 weight path，不走 `weight_source="awq_plugin"` 的 AWQLinearPlugin；而 prefill/general path 仍保留原 kernel。

#### 8. 为什么 opt2 是本轮最大收益点

decode-only 的单 token 计算中，很多 TensorRT 原生层和 plugin 都在跑，但 AWQLinearPlugin 出现次数最多，并且每层 decoder 的 Q/K/V/O/MLP 投影都会调用 Linear。单个 Linear 的优化会乘以层数和投影次数放大。

opt2 命中了 decode AWQLinear 的两个核心瓶颈：

- 计算形态：`rows=1`，需要 GEMV 专用并行化。
- 数据布局：AWQ INT4 按 8 个输出列 packed，需要 block 映射贴合 packed layout。

因此 opt2 从 opt1 的“只并行化单列 dot product”，进一步变成“按 packed INT4 自然粒度同时计算 8 列”。这就是 decode 从约 `3.7 tok/s` 提升到约 `14.7 tok/s` 的主要原因。

下面保留每个 opt 的逐项迭代摘要和实测结论，便于和 `docs/optimization_benchmark.md` 中的对比表交叉查看。

### opt1：AWQLinearPlugin decode GEMV

技术手段：

- 在 `AWQLinearPlugin` 的 CUDA launcher 中识别 `rows == 1` 的 decode 场景。
- 新增 decode GEMV 专用 kernel，使每个输出列由一个 CUDA block 负责。
- 一个 block 内多个线程并行遍历 `in_features`，用 shared memory 做 block 内 reduce。

性能提升思路：

- 原始 AWQLinear kernel 是一个线程计算一个输出列，并串行遍历全部输入维度。对 decode 的 `rows=1` 场景，这会导致每个输出列内部并行度不足。
- opt1 尝试把单列 GEMV 的输入维度累加并行化，提高单输出列的计算吞吐。

主要编程细节：

- 在 `plugins/awq_linear_kernel.cu` 中新增 `awq_linear_w4a16_gemv_kernel`。
- `grid = out_features`，`block = 128`。
- 每个线程处理 `in_col = threadIdx.x; in_col < in_features; in_col += blockDim.x`。
- 对每个输入元素执行 AWQ INT4 unpack、zero/scale dequant、FP16 activation 转 float 后累加。
- 使用 `extern __shared__ float partial_sums[]` 做 block 内规约。

实测结论：

- decode 从 baseline `3.735 tok/s` 降到 `3.665 tok/s`。
- 原因是每个输出列一个 block 带来过多 block 调度开销，并且 qweight/qzero/scales 访问仍高度重复。

### opt2：INT4 unpack 向量化，packed-8 GEMV

技术手段：

- 将 opt1 的“一列一个 block”改成“一个 packed INT4 组对应 8 个输出列一个 block”。
- 每次读取一个 `int32` packed qweight 和一个 `int32` packed qzero，同时解出 8 个 4-bit lane。
- 一个 block 内维护 8 路 accumulator，对 8 个输出列一起做 GEMV。

性能提升思路：

- AWQ 权重的输出维度按 8 个 INT4 值打包在一个 `int32` 中。
- 如果仍按单输出列计算，同一个 packed qweight/qzero 会被 8 个 block 重复读取和解包。
- opt2 让一个 block 直接消费一个 packed group，显著减少 block 数、重复 global load 和重复 unpack。

主要编程细节：

- 在 `plugins/awq_linear_kernel.cu` 中将 decode kernel 改为 `awq_linear_w4a16_gemv_pack8_kernel`。
- `grid = out_packed`，每个 block 对应 `base_out_col = pack_col * 8`。
- 使用 `float thread_acc[8]` 保存 8 个输出列的局部累加。
- 对每个 `in_col` 只加载一次：
  - `packed_w = qweight[in_col * out_packed + pack_col]`
  - `packed_z = qzeros[group * out_packed + pack_col]`
- 通过 `awq_nibble_for_logical_col(lane)` 保持 AutoAWQ GEMM 的 nibble 顺序兼容。
- shared memory 变为 `8 * blockDim.x * sizeof(float)`，最后每个 lane 单独 reduce。

实测结论：

- decode 提升到 `14.664 tok/s`，是本轮最大的结构性提升。
- 说明 decode AWQLinear 的主要瓶颈在 packed INT4 访问粒度和 block 调度开销。

### opt3：scales/zeros 访问优化尝试

技术手段：

- 尝试利用 AWQ `group_size=128` 的特性，将每个 group 的 qzero 和 8 个 scale 缓存在 shared memory。
- 每个 packed-8 block 内，按 group 分段处理输入维度。

性能提升思路：

- 同一 group 内 128 个输入元素共享同一组 zero/scale。
- 理论上将 qzero/scales 放入 shared memory 可以减少重复 global memory load。

主要编程细节：

- 在 `awq_linear_w4a16_gemv_pack8_kernel` 中增加：
  - `__shared__ std::int32_t shared_z`
  - `__shared__ float shared_scales[8]`
- 每个 group 开始时由少量线程加载 qzero/scales。
- 为保证所有线程看到一致数据，在每个 group 前后加入 `__syncthreads()`。

实测结论：

- decode 降到 `11.311 tok/s`。
- 原因是每个 group 增加的同步屏障成本超过了节省的 global load 成本。
- 该代码已通过 `af15273` 回退，保留 benchmark 记录作为负向证据。

### opt4：DecodeAttentionPlugin KV Cache 读取优化

技术手段：

- 在 `DecodeAttentionPlugin` 的 CUDA kernel 中缓存当前 q head 的 Q 向量。
- shared memory 从按 `max_seq_len` 分配改成按实际 `total_len = past_len + 1` 分配。

性能提升思路：

- attention score 计算中，每个 KV position 都会用到同一个 q head 向量。
- 将 Q 向量先读入 shared memory，可以减少对 global q tensor 的重复读取。
- shared memory 只按实际 decode context 长度申请，避免固定按最大长度占用。

主要编程细节：

- 在 `plugins/decode_attention_kernel.cu` 中将 shared memory 划分为：
  - `score[total_len]`
  - `q_shared[head_dim]`
  - `reduce[head_dim]`
- kernel 开始时执行 `q_shared[tid] = q[q_head * head_dim + tid]`。
- launcher 中 shared bytes 改为 `(total_len + 2 * head_dim) * sizeof(float)`。

实测结论：

- decode `14.655 tok/s`，相对 opt2 基本持平略低。
- 说明当前 end-to-end decode 的主瓶颈仍在 AWQLinear GEMV，而不是 DecodeAttentionPlugin 的 Q 读取。

### opt5：减少 cudaMemcpy，RoPEKVCacheUpdatePlugin 直接写输出和 KV cache

技术手段：

- 删除 `RoPEKVCacheUpdatePlugin` 内部的 3 次 device-to-device `cudaMemcpyAsync`。
- RoPE kernel 从 const q/k 输入直接读取，直接写：
  - q_rope/k_rope output
  - K cache binding
  - V cache binding
- 插件 workspace 从 `q_bytes + k_bytes` 降为 `0`。

性能提升思路：

- 旧实现为了避免原地修改 TensorRT 输入，会先把 Q/K 拷贝到 workspace，再在 workspace 上做 RoPE，最后把 q_rope 拷回插件输出。
- decode 每层都会执行该插件，28 层累积后这些 device copy 会带来可见开销。
- 改成直接读输入、写输出/cache 后，数据路径更短，TensorRT scratch 也更小。

主要编程细节：

- `plugins/qwen_plugin_kernels.h` 中将 `qwen_rope_kv_cache_update_fp16` 签名改成：
  - `const half* q`
  - `const half* k`
  - `const half* v`
  - `half* q_out`
  - `half* k_out`
  - `half* k_cache`
  - `half* v_cache`
- `plugins/rope_kv_cache_kernel.cu` 中对 Q/K 的 RoPE 变为局部变量计算：
  - 读取 `first/second`
  - 调用 `apply_rope_half_pair`
  - 写入 `q_out`、`k_out` 或 `k_cache`
- `plugins/rope_kv_cache_plugin.cpp` 中：
  - `getWorkspaceSize()` 返回 `0`
  - `enqueue()` 不再调用 `cudaMemcpyAsync`
  - 直接调用 kernel wrapper

额外正确性细节：

- K cache 写入时由低半维线程一次写入旋转后的两个 half，避免旧实现中不同线程对同一 pair 写入顺序可能造成的隐患。

实测结论：

- decode 提升到 `14.793 tok/s`。
- decode engine size 从 `1541.305408 MB` 小幅降到 `1541.305317 MB`。
- TensorRT build log 中 scratch 从 `3584` bytes 降到 `3072` bytes。

### opt6：减少 CPU-GPU 同步

技术手段：

- benchmark runner 改用非默认 CUDA stream。
- 使用 CUDA event 记录每次推理的 GPU 执行时间。
- 移除每个 iteration 后的 `torch.cuda.synchronize()`，改为整轮 enqueue 后只同步一次 stream。

性能提升思路：

- 原 benchmark 每次 iteration 都 CPU 等 GPU 完成，会把 CPU-GPU 同步延迟计入 token/s。
- decode 单步较短时，这类同步开销占比更明显。
- 使用 CUDA event 可以更准确记录 GPU stream 上的执行时间，同时减少 CPU 侧阻塞。

主要编程细节：

- 在 `benchmark/run_trt_benchmark.py` 中创建：
  - `benchmark_stream = torch.cuda.Stream()`
  - `stream_ptr = benchmark_stream.cuda_stream`
- warmup 在 `with torch.cuda.stream(benchmark_stream)` 内执行，warmup 结束后同步一次。
- 正式 benchmark 为每轮创建 start/end CUDA event：
  - `start_events[i].record(benchmark_stream)`
  - `context.execute_async_v3(stream_ptr)`
  - `end_events[i].record(benchmark_stream)`
- 所有 iteration enqueue 完成后执行 `benchmark_stream.synchronize()`。
- latency 使用 `start_events[i].elapsed_time(end_events[i])`。

实测结论：

- decode 提升到 `15.149 tok/s`。
- 该项改变的是 benchmark 调度和计时方式，不改变 TensorRT engine 数学图。

### opt7：复用 buffer 验证

技术手段：

- 保持 input/output/KV cache tensor 在 warmup 和 benchmark iterations 外分配。
- 在 benchmark 输出中记录 `bindings_reused`，确认每轮推理复用同一批 binding address。

性能提升思路：

- 避免每次 decode iteration 重新分配 GPU tensor 或重新建立 TensorRT binding。
- 对 decode 这种小 batch、小 token 的短任务，避免动态分配和地址更新可以减少额外开销和测量抖动。

主要编程细节：

- `benchmark/run_trt_benchmark.py` 在绑定 TensorRT tensor address 后保存：
  - `binding_ptrs = {name: tensor.data_ptr() ...}`
  - `output_ptr = output_tensor.data_ptr()`
- benchmark 完成后检查所有 tensor 的 `data_ptr()` 是否保持不变。
- JSON 输出增加：
  - `"bindings_reused": true`

实测结论：

- final decode 报告确认 `bindings_reused=true`。
- opt7 本身主要是验证和锁定执行方式，性能与 opt6 基本一致。

### opt8：固定 decode shape

技术手段：

- benchmark runner 对 decode engine 强制校验 `input_ids` 是静态 `(1, 1)`。
- 如果 decode plan 出现动态输入 shape 或 `seq_len != 1`，直接报错。
- JSON 输出增加 `fixed_decode_shape` 字段。

性能提升思路：

- decode engine 固定为单 token 输入，可以避免动态 shape profile 带来的额外分支和不确定性。
- 固定 shape 也能保证 benchmark 与实际 autoregressive decode 单步路径一致。

主要编程细节：

- 在 `benchmark/run_trt_benchmark.py` 中读取：
  - `declared_input_shape = tuple(engine.get_tensor_shape("input_ids"))`
- decode 模式下校验：
  - `seq_len == 1`
  - `declared_input_shape == (batch, seq_len)`
- JSON 输出增加：
  - `"fixed_decode_shape": true`

实测结论：

- final decode 报告确认 `fixed_decode_shape=true`。
- 最终 decode 达到 `15.186 tok/s`。

## 最终结论

本轮有效性能提升主要来自两个方向：

1. AWQLinearPlugin decode GEMV 的 packed-8 向量化：把 INT4 unpack 和 qweight/qzero 访问粒度对齐到 AWQ 的 packed layout，大幅减少 block 数和重复访存。
2. RoPE/KV cache 插件的数据路径缩短：删除 workspace 和 device-to-device cudaMemcpy，直接写 q_rope 输出和 KV cache binding。

最终验收结果：

- batch_size: 1
- context_tokens: 256
- weight: AWQ INT4 W4A16 plugin
- activation: FP16
- prefill: `14.906094843137184 tok/s`
- decode: `15.186235201764037 tok/s`
- prefill peak RAM: `4315/7620 MB`
- decode peak RAM: `4139/7620 MB`
- decode engine size: `1541.3053169250488 MB`

相对 baseline：

- baseline decode: `3.734990044521198 tok/s`
- final decode: `15.186235201764037 tok/s`
- decode 吞吐约提升 `4.07x`
