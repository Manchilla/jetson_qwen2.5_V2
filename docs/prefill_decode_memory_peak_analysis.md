# Prefill 与 Decode 显存峰值占用分析

本文分析当前工程在 Jetson 上运行 Qwen2.5-1.5B AWQ TensorRT engine 时，prefill 与 decode 两条路径的峰值内存占用。这里的“显存峰值”主要来自 `benchmark/bench_memory.sh` 中 `tegrastats` 的 `RAM used/total` 读数。由于 Jetson Orin Nano 使用统一内存架构，这个数字不是桌面独显语境下的“独立 GPU VRAM”，而是 CPU/GPU 共享系统内存中的总占用峰值。

注意：本文早期数据来自阶段 13 benchmark，当时 prefill benchmark 还没有外部 KV cache binding。当前工程已经采用路线 2：prefill engine 也接收每层 `layer*_k_cache/layer*_v_cache` binding，并通过 `RoPEKVCacheUpdatePlugin` 写入 prompt KV cache。因此当前口径下，prefill 和 decode 都会显式绑定约 28 MiB 的 K/V cache；旧数据仍可作为阶段 13 优化记录，但不再代表最新 prefill engine 的输入集合。

## 1. 当前验收数据

最终 benchmark 配置：

- batch_size: 1
- context_tokens: 256
- weight: AWQ INT4 W4A16 plugin
- activation: FP16
- prefill input_seq_len: 256
- decode input_seq_len: 1
- decode_past_len: 255
- decode fixed shape: true
- buffer reuse: true
- 当前 prefill cache strategy: `RoPEKVCacheUpdatePlugin` 写 prompt KV cache

最终 benchmark 结果：

| 项目 | Prefill | Decode |
|---|---:|---:|
| tokens/s | 14.906094843137184 | 15.186235201764037 |
| mean latency | 17175.79765625 ms | 65.83753463745117 ms |
| tegrastats peak RAM | 4315/7620 MB | 4139/7620 MB |
| torch_cuda_peak_allocated_mb | 0.58056640625 MB | 28.580078125 MB |
| engine_size_mb | 1551.121753692627 MB | 1541.3053169250488 MB |

可以看到：

- prefill 峰值约 `4315 MB`。
- decode 峰值约 `4139 MB`。
- prefill 比 decode 高约 `176 MB`。
- decode 额外有 KV cache tensor，但 full attention activation 很小，因此总峰值仍低于 prefill。

当前 token-id runtime 改造后，轻量复测中 prefill/decode 的 `torch_cuda_peak_allocated_mb` 都约为 `28.58 MB`。原因是 prefill 现在也绑定同一套 KV cache；而旧阶段 13 表中的 prefill `0.58 MB` 是“prefill 未显式分配外部 KV cache tensor”的历史口径。

## 2. 当前内存统计口径

本项目当前有三类容易混淆的内存数字。

### 2.1 tegrastats peak RAM

`benchmark/bench_memory.sh` 使用：

```bash
tegrastats --interval 200
```

分别包裹 prefill benchmark 和 decode benchmark，最后取输出中的：

```text
RAM used/total MB
```

因此 `4315/7620 MB` 与 `4139/7620 MB` 表示在 benchmark 子进程运行期间，Jetson 统一内存的峰值使用量。

这个数字包含：

- Linux 系统和后台服务占用。
- Python 进程占用。
- TensorRT runtime / CUDA context / CUDA library 占用。
- 反序列化 TensorRT engine 的内存。
- TensorRT engine 权重和执行计划。
- plugin 反序列化后的 host 权重。
- plugin 首次执行时分配到 GPU 侧的 device 权重。
- benchmark 分配的 input/output/KV cache tensor。
- TensorRT 激活内存、workspace/scratch。

所以这个数字更接近“端到端运行时峰值”，不是某个单独 tensor 或单独 engine 的大小。

### 2.2 torch_cuda_peak_allocated_mb

benchmark JSON 中还有：

```json
"torch_cuda_peak_allocated_mb": ...
```

这个数字来自：

```python
torch.cuda.max_memory_allocated()
```

它只统计 PyTorch CUDA allocator 分配的 tensor 内存，不包含 TensorRT 自己分配的 engine 权重、activation memory、plugin device weight、CUDA context 等。因此它明显小于 tegrastats peak RAM。

阶段 13 历史结果中：

- prefill: `0.58056640625 MB`
- decode: `28.580078125 MB`

当时 prefill 的 PyTorch tensor 很少，主要是 `input_ids` 和 output tensor；decode 的 PyTorch tensor 多了显式 KV cache bindings，因此 torch peak 接近 28 MB。

当前工程中 prefill 也有显式 KV cache bindings，因此 prefill 的 Python benchmark 或 C++ runtime 显式 cache buffer 也会接近这 28 MB。这个变化不是模型权重变大，而是 prefill 从“只算 logits”升级为“算 logits 并写 prompt KV cache”。

### 2.3 engine_size_mb

benchmark JSON 中的：

```json
"engine_size_mb": ...
```

来自 `.plan` 文件大小：

```python
engine_path.stat().st_size / (1024 * 1024)
```

它表示 TensorRT serialized engine 文件在磁盘上的大小，不等同于运行时显存占用，但能反映 engine 里序列化了大量权重和 plugin 数据。

当前：

- prefill plan: `1551.121753692627 MB`
- decode plan: `1541.3053169250488 MB`

两个 engine 都在 1.5GB 左右，是总内存占用的大头之一。

## 3. Decode KV cache 的精确大小

decode benchmark 的 KV cache smoke 输出：

```text
kv_cache_bytes_per_tensor=14680064
kv_cache_total_bytes=29360128
cuda_allocation_ok=true
```

当前模型和 engine 配置：

- num_layers: 28
- num_key_value_heads: 2
- max_seq_len: 1024
- head_dim: 128
- dtype: FP16，2 bytes

单侧 K cache 或 V cache 总大小为：

```text
28 layers * 2 kv_heads * 1024 max_seq_len * 128 head_dim * 2 bytes
= 14,680,064 bytes
= 14.00 MiB
```

K + V 合计：

```text
14,680,064 * 2
= 29,360,128 bytes
= 28.00 MiB
```

这解释了为什么 decode 的 `torch_cuda_peak_allocated_mb` 是 `28.58 MB`：benchmark 需要为 56 个 KV cache input binding 分配 GPU tensor，再加上 `input_ids`、`logits_last` 和一些 allocator 对齐开销。

注意：当前 decode engine 的 cache binding shape 使用的是 `max_seq_len=1024`，虽然本次验收只使用 `context_tokens=256`，cache tensor 仍按 1024 长度分配。因此 KV cache 占用与 `decode_past_len=255` 不线性等于 256 token，而是由 engine 设计的最大 cache 长度决定。

## 4. Prefill 内存主要来自哪里

当前 prefill engine 有外部 KV cache input，因此 runtime/benchmark 侧会显式分配或绑定 K/V cache buffer。除此之外，prefill 的 TensorRT 内部激活和 attention 计算仍然更重。

prefill 的主要内存来源包括：

1. TensorRT engine 和 AWQ 权重。
2. CUDA context、TensorRT runtime、CUDA library。
3. embedding、RMSNorm、Linear、MLP 等中间 activation。
4. full causal attention 的 score/prob/context 相关 activation。
5. TensorRT tactic 需要的 workspace/scratch。
6. plugin 反序列化和 device 权重。
7. 外部 KV cache buffer，当前配置下 K+V 约 28 MiB。

prefill attention 的核心区别是它一次处理 `seq_len=256`，attention score 形状接近：

```text
[batch, num_heads, seq_len, seq_len]
= [1, 12, 256, 256]
```

如果用 FP32 score 存储，单层 attention score 大小约：

```text
1 * 12 * 256 * 256 * 4 bytes
= 3,145,728 bytes
= 3.0 MiB
```

再加上 softmax probability、context、Q/K/V、MLP 中间激活和 TensorRT layer 调度需要的临时 buffer，prefill 的运行时峰值会高于 decode。

阶段 13 历史 prefill peak RAM：

```text
4315/7620 MB
```

其中 `torch_cuda_peak_allocated_mb` 只有 `0.58 MB`，说明当时 prefill 峰值主要不是 benchmark 显式 tensor，而是 TensorRT/CUDA/plugin 在运行 engine 时产生的内存。当前 prefill 接入外部 KV cache binding 后，显式 cache buffer 会增加约 28 MiB。

## 5. Decode 内存主要来自哪里

decode engine 一次只处理一个新 token：

```text
input_ids shape = [1, 1]
```

因此 decode 的中间 activation 很小。当前 decode 内存主要来自：

1. TensorRT decode engine 和 AWQ 权重。
2. CUDA context、TensorRT runtime、CUDA library。
3. 56 个显式 KV cache input binding。
4. 当前 token 的 Q/K/V、attention output、MLP activation。
5. `RoPEKVCacheUpdatePlugin` 和 `DecodeAttentionPlugin` 的少量 workspace/shared memory。
6. plugin device 权重。

decode attention 不再构造 `[seq_len, seq_len]` full causal attention matrix，而是使用：

```text
q: 当前 token
k_cache/v_cache: 历史 token + 当前 token
```

当前 decode 插件固定：

```text
decode_past_len = 255
total_len = 256
```

`DecodeAttentionPlugin` 内部会在 shared memory 中维护 score/reduce buffer，数量级远小于 prefill full attention 的全局 activation。

当前 decode peak RAM：

```text
4139/7620 MB
```

它比 prefill 低约 `176 MB`。虽然 decode 多了约 `28 MB` 的 KV cache tensor，但少了 prefill 的 full attention 大量中间激活，因此总峰值仍更低。

## 6. 为什么 prefill 和 decode 峰值差距没有特别大

直觉上 decode 只算一个 token，似乎应该比 prefill 小很多。但实际峰值只低了约 176 MB，主要原因是两者共享很多固定成本：

| 固定成本 | Prefill | Decode |
|---|---|---|
| TensorRT runtime/CUDA context | 有 | 有 |
| AWQ INT4 serialized engine | 有 | 有 |
| plugin host/device 权重 | 有 | 有 |
| Python benchmark 进程 | 有 | 有 |
| logits output | 有 | 有 |

这些固定成本占了几 GB 中的大部分。真正随 `seq_len` 明显变化的是 activation 和 attention 临时内存，但在当前 `seq_len=256`、AWQ INT4、batch=1 的设置下，变动部分没有大到压过 engine/runtime 固定成本。

换句话说：

```text
总峰值 = 固定成本 + 路径相关成本
```

其中固定成本包括 engine、权重、runtime、CUDA context；路径相关成本才是 prefill activation 或 decode KV cache。

## 7. AWQ INT4 权重对内存的影响

当前 engine 使用：

```text
weight_source = awq_plugin
weight_quantization = awq_int4_w4a16_plugin
activation_dtype = fp16
```

AWQ INT4 权重的内存形态有几个层次：

1. 构建 engine 时，`AWQPluginWeightLoader` 从 AWQ 模型目录读取 qweight/qzeros/scales。
2. `QwenLayerBuilder.awq_linear_plugin()` 通过 `PluginField` 把这些数据传给 `AWQLinearPlugin`。
3. TensorRT build 时，plugin 的 `serialize()` 把 qweight/qzeros/scales 写入 `.plan`。
4. runtime 反序列化 `.plan` 时，plugin 恢复 host vector。
5. plugin 第一次执行时，`ensureDevice()` 用 `cudaMalloc/cudaMemcpy` 把 qweight/qzeros/scales 拷到 device。

因此 `.plan` 文件包含 AWQ INT4 权重数据，runtime 也会持有这些权重。相比 FP16 全权重，AWQ INT4 可以显著减小模型权重部分，但仍需要：

- packed qweight
- packed qzeros
- FP16 scales
- embedding、norm、lm_head 等相关常量
- TensorRT engine metadata 和 tactic 信息

所以最终 `.plan` 仍约 1.5GB。

## 8. RoPE/KV cache 优化对内存的影响

阶段 13 的 opt5 删除了 `RoPEKVCacheUpdatePlugin` 内部的 device-to-device memcpy workspace：

旧路径：

```text
q input -> workspace q_tmp -> q_rope output
k input -> workspace k_tmp -> k_cache
v input -> v_cache
```

新路径：

```text
q input -> q_rope output
k input -> k_rope output -> k_cache
v input -> v_cache
```

对应变化：

- `RoPEKVCacheUpdatePlugin::getWorkspaceSize()` 从 `q_bytes + k_bytes` 改为 `0`。
- `RoPEKVCacheUpdatePlugin` 现在正式输出 `q_rope/k_rope`，同时把 `k_rope` 和原始 `v` 写入外部 cache。
- TensorRT decode build log 中 scratch 从 `3584` bytes 降到 `3072` bytes。
- decode engine size 从 `1541.305408 MB` 小幅降到 `1541.305317 MB`。

这个优化主要减少 plugin 内部数据搬运和少量 workspace，不会显著改变几 GB 级的整体峰值；它对 decode token/s 的收益更明显。

## 9. 为什么 torch peak 和 tegrastats peak 差很多

最终结果：

```text
prefill torch peak: 0.58 MB
prefill tegrastats peak: 4315 MB

decode torch peak: 28.58 MB
decode tegrastats peak: 4139 MB
```

这是正常现象。原因是 PyTorch 只知道自己 allocator 分配的 tensor，不知道 TensorRT 和 plugin 在 C++/CUDA 侧分配了多少内存。

例如下面这些都不会完整计入 `torch_cuda_peak_allocated_mb`：

- TensorRT engine 反序列化后的权重和执行计划。
- TensorRT activation memory。
- TensorRT workspace/scratch。
- CUDA context。
- plugin 自己 `cudaMalloc` 的 AWQ device weights。
- TensorRT runtime 和 CUDA library 内部缓存。

因此分析整机峰值时，应以 `tegrastats peak RAM` 为准；分析 benchmark 显式 tensor 分配时，才看 `torch_cuda_peak_allocated_mb`。

## 10. Prefill 与 Decode 峰值拆解概览

下面是基于当前工程结构的定性拆解。

### Prefill 峰值

```text
4315 MB peak RAM
    = OS/Python/CUDA/TensorRT 固定成本
    + prefill plan/engine 权重
    + AWQ plugin host/device weights
    + seq_len=256 full attention activation
    + MLP/intermediate activation
    + TensorRT workspace/scratch
    + input/output tensor
```

特点：

- 没有外部 KV cache input。
- full attention activation 是主要路径相关开销。
- `torch_cuda_peak_allocated_mb` 很小，说明显式 benchmark tensor 不是主要来源。

### Decode 峰值

```text
4139 MB peak RAM
    = OS/Python/CUDA/TensorRT 固定成本
    + decode plan/engine 权重
    + AWQ plugin host/device weights
    + K/V cache input tensors, about 28 MiB
    + seq_len=1 decode activation
    + DecodeAttentionPlugin shared/scratch
    + input/output tensor
```

特点：

- 有 56 个 KV cache input binding。
- KV cache 约 28 MiB。
- activation 很小，因为只处理一个 token。
- decode peak 仍接近 prefill，因为 engine/runtime/权重固定成本占主导。

## 11. 后续降低峰值内存的方向

如果后续目标是降低峰值内存，而不仅是提高 token/s，可以考虑以下方向。

### 11.1 减少 engine 常量和重复权重

当前 prefill 和 decode 是两个独立 plan，各自序列化一份 AWQ 权重。单次运行只加载一个 plan 时问题不大；如果未来同一进程同时加载 prefill 和 decode engine，内存会接近双份 engine 权重。

可选方向：

- 分阶段只加载当前需要的 engine。
- prefill 完成后释放 prefill engine，再加载 decode engine。
- 探索权重外置或共享权重机制，但 TensorRT plugin serialization 会复杂很多。

### 11.2 降低 max_seq_len

decode KV cache 当前按 `max_seq_len=1024` 分配。若部署目标固定只支持 256 context，可以构建 `max_seq_len=256` 的 decode engine，使 KV cache 从约 28 MiB 降到约 7 MiB。

不过当前总峰值由 engine/runtime 固定成本主导，降低 KV cache 对总峰值影响有限，但对长上下文会越来越重要。

### 11.3 减少 prefill full attention activation

prefill 的路径相关内存主要来自 full attention。后续可以考虑：

- 更小的 prefill seq_len profile。
- 分块 prefill。
- 更高效的 attention plugin 或 flash attention 风格 kernel。
- 避免构造过多 FP32 attention 中间 tensor。

### 11.4 减少 plugin device weight 重复分配

当前每个 AWQLinearPlugin 实例会在 `ensureDevice()` 中把自己的 qweight/qzeros/scales 拷到 device。后续可以研究：

- plugin 权重 device buffer 的生命周期管理。
- 同一 engine 中权重 device allocation 的统计和复用可能性。
- 更细粒度地记录各 plugin 分配量。

### 11.5 更精确的内存 profiling

当前 `tegrastats` 只能给整机统一内存峰值。若要更精确拆分，可以增加：

- TensorRT verbose memory log 保存。
- build/runtime 前后 `cudaMemGetInfo()`。
- plugin 内部 `cudaMalloc` 统计。
- 每个阶段单独测量 engine deserialize、first enqueue、steady-state enqueue。

## 12. 结论

当前最终验收中：

- prefill peak RAM: `4315/7620 MB`
- decode peak RAM: `4139/7620 MB`
- decode KV cache tensor: about `28 MiB`
- prefill 比 decode 高约 `176 MB`

prefill 峰值更高的主要原因是 `seq_len=256` 的 full attention 和中间 activation；decode 虽然有显式 KV cache，但只处理 1 个 token，activation 小得多。

两者峰值都在 4GB 左右，是因为 TensorRT engine、AWQ 权重、CUDA/TensorRT runtime、plugin device weights 等固定成本占主导。优化 decode kernel 能显著提升 token/s，但不一定显著降低整机峰值内存；若要继续降低峰值，应优先关注 engine/权重加载方式、prefill attention activation、以及 max_seq_len 对 KV cache 的影响。
