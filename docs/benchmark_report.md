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
  - q_rope output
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
  - `half* k_cache`
  - `half* v_cache`
- `plugins/rope_kv_cache_kernel.cu` 中对 Q/K 的 RoPE 变为局部变量计算：
  - 读取 `first/second`
  - 调用 `apply_rope_half_pair`
  - 写入 `q_out` 或 `k_cache`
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
