# TensorRT Plugin 编程细节与接入流程

本文结合当前工程说明 TensorRT plugin 是如何编写、编译、注册、加入 network，并在 engine/runtime 中执行的。重点围绕当前项目已有的三个 plugin：

- `AWQLinearPlugin`
- `RoPEKVCacheUpdatePlugin`
- `DecodeAttentionPlugin`

当前实现使用的是 TensorRT 的 `IPluginV2DynamicExt` 接口。TensorRT 10 会对 V2 plugin 接口给出 deprecation warning，但本项目当前仍使用该接口，且已经在 Jetson 上完成构建、反序列化和 benchmark 验证。

## 1. 为什么这个项目需要 TensorRT Plugin

TensorRT 原生层可以表达很多算子，例如：

- `MatrixMultiply`
- `ElementWise`
- `Reduce`
- `Softmax`
- `Einsum`
- `Shuffle`
- `Constant`

但当前项目有三类逻辑不适合只用 TensorRT 原生层表达：

1. AWQ INT4 W4A16 Linear：需要读取 packed INT4 qweight/qzero/scales，并在 CUDA kernel 中解包、反量化、累加。
2. prefill/decode 阶段的 RoPE + KV cache 更新：prefill 需要把整段 prompt 的 RoPE 后 K 写入外部 K cache、把原始 V 写入外部 V cache；decode 需要追加当前 token 的 RoPE 后 K 和原始 V。
3. decode attention：需要从 K/V cache 中按 `past_len + 1` 读取历史 token 并计算单 token attention。

这些逻辑如果强行用 TensorRT 原生层搭，会非常复杂，且不容易控制内存访问与 decode-only kernel 优化。因此项目把它们写成 plugin。

### 1.1 三个 plugin 在整体推理链路中的位置

当前项目把 Qwen 推理拆成 prefill 和 decode 两类 engine。三个 plugin 的位置可以先用一条简化链路理解：

```text
输入 token
  -> embedding
  -> decoder layer 0
       -> RMSNorm
       -> Q/K/V Linear          = AWQLinearPlugin
       -> split heads
       -> RoPE + 写 KV cache     = RoPEKVCacheUpdatePlugin
       -> attention
            prefill: TensorRT 原生 full attention 子图
            decode:  DecodeAttentionPlugin 读取 KV cache 做单 token attention
       -> merge heads
       -> O Linear              = AWQLinearPlugin
       -> residual
       -> RMSNorm
       -> gate/up/down Linear   = AWQLinearPlugin
       -> residual
  -> decoder layer 1..N 重复上述结构
  -> final norm / logits
```

也就是说，这三个 plugin 不是额外独立的后处理模块，而是直接嵌在 transformer layer 内部：

- `AWQLinearPlugin` 替代大部分 Linear 投影，是权重量化路径的核心。
- `RoPEKVCacheUpdatePlugin` 连接 attention 前的 Q/K/V 和外部 KV cache，是 prefill/decode 共享 cache 的关键。
- `DecodeAttentionPlugin` 只在 decode 阶段使用，是单 token 增量 attention 的核心。

prefill 和 decode 的差异可以概括为：

| 阶段 | 输入特点 | attention 特点 | plugin 角色 |
|---|---|---|---|
| prefill | 一整段 prompt，例如 `[1, 256]` | 需要处理 prompt 内部完整 causal attention | `AWQLinearPlugin` 负责量化 Linear；`RoPEKVCacheUpdatePlugin` 负责 RoPE，并把整段 prompt 的 RoPE 后 K 写入 K cache、原始 V 写入 V cache；attention 主体仍走 TensorRT 原生 full attention 子图 |
| decode | 每次一个新 token，例如 `[1, 1]` | 需要读取历史 KV cache，对当前 token 做增量 attention | `AWQLinearPlugin` 负责单 token Linear/GEMV；`RoPEKVCacheUpdatePlugin` 追加当前 token 的 RoPE 后 K 和原始 V；`DecodeAttentionPlugin` 从 cache 读取历史 token 并计算当前 token attention |

### 1.2 为什么需要 AWQLinearPlugin

`AWQLinearPlugin` 解决的是“如何在 TensorRT engine 里直接消费 AWQ INT4 权重”的问题。

Qwen decoder 中 Linear 非常多，包括：

- attention 的 `q_proj`
- attention 的 `k_proj`
- attention 的 `v_proj`
- attention 的 `o_proj`
- MLP 的 `gate_proj`
- MLP 的 `up_proj`
- MLP 的 `down_proj`

如果不写 `AWQLinearPlugin`，常见替代方案有两种：

1. 构建 engine 前把 AWQ INT4 权重反量化成 FP16，然后用 TensorRT 原生 `MatrixMultiply`。
2. 尝试用 TensorRT 原生层表达 INT4 unpack、zero/scale dequant 和 matmul。

第一种方案实现简单，但会失去 INT4 权重压缩的主要意义。AWQ 权重原本以 packed INT4 保存，如果提前展开成 FP16，权重体积会明显变大，engine 文件和运行时权重内存都会上升。对 Jetson 这类显存和内存带宽都紧张的设备来说，这会直接影响可部署性。

第二种方案理论上可以搭，但工程上不合适。AWQ GEMM layout 中：

```text
qweight: [in_features, out_features / 8] int32
qzeros:  [num_groups, out_features / 8] int32
scales:  [num_groups, out_features]     FP16
```

每个 `int32` 打包 8 个 4-bit 值，计算时需要：

```text
packed_w = qweight[in_col, pack_col]
packed_z = qzeros[group, pack_col]
w = unpack_int4(packed_w, nibble)
z = unpack_int4(packed_z, nibble)
scale = scales[group, out_col]
dequant_w = (w - z) * scale
y[row, out_col] += x[row, in_col] * dequant_w
```

这些操作涉及 bit shift、nibble 重排、group-wise scale/zero 访问和 matmul 累加。如果用 TensorRT 原生层拆开表达，会产生非常复杂的子图，大量中间 tensor 也会增加 memory pressure。更重要的是，很难针对 decode 单 token 场景做 packed-8 GEMV 这种细粒度优化。

因此项目把它写成 `AWQLinearPlugin`。它的作用是：

- 在 TensorRT network 中表现为一个普通 Linear layer。
- 在 plugin 内部保存 qweight/qzeros/scales。
- build engine 时把这些权重序列化进 `.plan`。
- runtime 首次执行时把权重拷到 GPU。
- `enqueue()` 中调用 CUDA kernel 直接完成 INT4 unpack、dequant 和 FP16 输出。

写成 plugin 的好处是：

- 保留 AWQ INT4 packed 权重，不需要提前展开成 FP16。
- 让 `.plan` 直接携带每个 Linear 的量化权重，runtime 不必再读 safetensors。
- CUDA kernel 可以按真实 packed layout 优化访存。
- decode 阶段可以使用 `rows == 1` 的 GEMV 专用 kernel。
- TensorRT 仍然把它当成一个 layer 调度，前后可以继续接原生 TensorRT 层或其他 plugin。

### 1.3 为什么需要 RoPEKVCacheUpdatePlugin

`RoPEKVCacheUpdatePlugin` 解决的是“RoPE 计算和 KV cache 写入如何在 prefill/decode 中统一、低开销地完成”的问题。

在 transformer attention 中，Q/K 通常要先做 RoPE。与此同时，LLM 增量推理需要维护每一层的 K/V cache：

```text
prefill:
  输入整段 prompt
  计算每个 token 的 K/V
  对 K 做 RoPE
  把整段 prompt 的 RoPE 后 K 写入 K cache[0:prompt_len]
  把整段 prompt 的原始 V 写入 V cache[0:prompt_len]

decode:
  输入当前新 token
  计算当前 token 的 K/V
  对当前 token 的 K 做 RoPE
  把当前 token 的 RoPE 后 K 写入 K cache[past_len]
  把当前 token 的原始 V 写入 V cache[past_len]
```

这个逻辑如果只用 TensorRT 原生层表达，会遇到几个问题：

- RoPE 本身涉及位置相关的 sin/cos 或旋转矩阵，prefill 和 decode 的 position 处理不同。
- K/V cache 是外部 runtime binding，plugin 需要按 `past_len` 写入指定位置。
- decode 的 `past_len` 是运行时变化的输入，不是完全固定的 build-time 常量。
- 如果用多个原生层组合，可能需要额外 shuffle、slice、concat、copy，推理链路会变长。
- cache 写入本质上带 side effect，需要明确控制写入地址和 stream。

`RoPEKVCacheUpdatePlugin` 把这些逻辑融合在一个 CUDA kernel 里：

```text
输入:
  q
  k
  v
  k_cache
  v_cache
  optional runtime past_len

输出:
  q_rope
  k_rope

副作用:
  把 k_rope 写入 k_cache
  把原始 v 写入 v_cache
```

它在 prefill 和 decode 中的作用不同：

| 阶段 | `RoPEKVCacheUpdatePlugin` 做什么 |
|---|---|
| prefill | 对整段 prompt 的 Q/K 做 RoPE；输出 `q_rope/k_rope` 给后续 full attention；同时把 prompt 的 `k_rope` 写入外部 K cache，把原始 V 写入外部 V cache |
| decode | 对当前 token 的 Q/K 做 RoPE；输出当前 token 的 `q_rope/k_rope`；根据 runtime `past_len` 把当前 token 的 `k_rope` 追加到 K cache，把原始 V 追加到 V cache |

这里要特别区分 K cache 和 V cache 的内容：

```text
K cache 保存：RoPE 后的 K，也就是 k_rope。
V cache 保存：原始 V，不做 RoPE。
```

原因是 RoPE 只作用在 Q/K 上，用于影响 QK score 的位置相关相似度；V 是被 attention probability 加权求和的 value，不参与 QK 位置旋转，所以不需要也不应该做 RoPE。后续 `DecodeAttentionPlugin` 从 K cache 读取的是已经做过 RoPE 的历史 K，从 V cache 读取的是未旋转的历史 V。

写成 plugin 的好处是：

- RoPE 和 cache 写入可以在一次 kernel 中完成，减少中间 tensor 和额外 kernel launch。
- 可以直接写外部 K/V cache buffer，避免额外 device-to-device memcpy。
- prefill 和 decode 共用同一套 cache 写入逻辑，减少两条路径的实现差异。
- decode 阶段可以使用 runtime `past_len` 精确写入 `cache[past_len]`。
- TensorRT engine 不需要用复杂的原生层子图表达 cache update。

需要注意的是，`RoPEKVCacheUpdatePlugin` 的正式 TensorRT 输出是 `q_rope` 和 `k_rope`；写 K/V cache 是通过输入 binding 指针实现的 in-place side effect。这种设计让当前工程可以让 prefill engine 和 decode engine 共享外部 KV cache buffer，但也要求 runtime 传入的 cache binding 必须是可写 device memory。

### 1.4 为什么需要 DecodeAttentionPlugin

`DecodeAttentionPlugin` 解决的是“decode 阶段如何从 KV cache 中读取历史 token，并为当前单 token 计算 attention”的问题。

prefill 和 decode 的 attention 形态差别很大：

```text
prefill:
  Q shape 类似 [batch, heads, prompt_len, head_dim]
  K/V shape 类似 [batch, heads, prompt_len, head_dim]
  需要计算 prompt_len x prompt_len 的 causal attention

decode:
  Q shape 类似 [batch, heads, 1, head_dim]
  K/V 来自 cache，长度是 past_len + 1
  只需要计算当前 token 对历史 token 的 attention
```

prefill 适合用 TensorRT 原生层搭 full attention，因为它是标准的矩阵乘、mask、softmax、再乘 V 的结构。decode 不一样：每一步只处理一个 token，主要工作变成从 cache 中按 `past_len + 1` 读取 K/V，然后做小规模 attention。这个场景有几个特点：

- `past_len` 每步变化。
- K/V 不来自当前 network 内部连续 tensor，而来自外部 cache binding。
- 需要支持 GQA：Q heads 多于 KV heads，需要把 q_head 映射到对应 kv_head。
- 单 token attention 的 kernel launch、shared memory、访存模式与 prefill full attention 不同。
- 如果用 TensorRT 原生层表达，通常需要 slice/cache 读取/reshape/softmax 等多个操作，调度开销和中间 tensor 会偏重。

`DecodeAttentionPlugin` 把 decode attention 写成一个专用 CUDA kernel：

```text
输入:
  q_rope
  k_cache
  v_cache
  runtime past_len

输出:
  当前 token attention output
```

kernel 内部做：

```text
1. 每个 q_head 启动一个 block。
2. 根据 GQA 映射找到对应 kv_head。
3. 从 k_cache 读取 0..past_len 的历史 K。
4. 计算当前 Q 与历史 K 的 score。
5. 对 score 做 softmax。
6. 从 v_cache 读取历史 V。
7. 用 softmax probability 加权 V。
8. 输出当前 token 的 attention result。
```

写成 plugin 的好处是：

- 可以直接按 KV cache layout 读取历史 K/V，不需要构造大量中间 TensorRT tensor。
- 可以按实际 `past_len + 1` 分配 shared memory，而不是按 `max_seq_len` 固定浪费。
- 可以把 GQA 映射、score 计算、softmax、V 加权融合在一个 decode 专用 kernel 中。
- decode 每步都是小 shape，专用 kernel 更容易减少 launch 数量和访存浪费。
- 和 `RoPEKVCacheUpdatePlugin` 配合后，decode 路径变成“更新 cache -> 从 cache attention”，逻辑更清楚。

### 1.5 三个 plugin 为什么要一起存在

这三个 plugin 覆盖的是端侧 LLM 推理中最难用 TensorRT 原生层直接表达的三个点：

| Plugin | 解决的核心问题 | 为什么原生层不够合适 |
|---|---|---|
| `AWQLinearPlugin` | 直接使用 AWQ INT4 packed 权重完成 Linear | 原生 MatMul 不能直接消费 packed INT4 + qzeros + scales；拆成原生层会有复杂 unpack/dequant 子图和大量中间 tensor |
| `RoPEKVCacheUpdatePlugin` | RoPE 与 K/V cache 更新 | cache 写入带 runtime position 和 side effect；原生层表达会引入复杂 slice/copy/update |
| `DecodeAttentionPlugin` | 单 token decode attention | decode 需要读取外部 KV cache、处理 runtime `past_len` 和 GQA；原生 full attention 子图不适合单 token 增量路径 |

它们配合后，推理过程中的分工是：

```text
AWQLinearPlugin
  -> 降低 Linear 权重体积和访存压力
  -> 覆盖 decoder 中出现次数最多的投影层

RoPEKVCacheUpdatePlugin
  -> 保证 prefill 之后 cache 已经准备好
  -> 保证 decode 每步把新 token 的 RoPE 后 K 和原始 V 写入正确位置

DecodeAttentionPlugin
  -> 在 decode 阶段直接读取 cache
  -> 为当前 token 计算 attention output
```

因此，这三个 plugin 共同把工程从“能用 TensorRT 表达 transformer”推进到“能在 Jetson 上按 AWQ INT4、外部 KV cache、prefill/decode 分离的方式运行”。`AWQLinearPlugin` 主要服务于权重量化和 Linear 性能，`RoPEKVCacheUpdatePlugin` 主要服务于 cache 生命周期和 RoPE 数据路径，`DecodeAttentionPlugin` 主要服务于 decode 增量 attention。

### 1.6 为什么当前没有把 RMSNorm 写成正式 plugin

当前工程没有把 RMSNorm 作为正式 TensorRT plugin 接入。虽然 `plugins/rmsnorm_kernel.cu` 中保留了一个 CUDA kernel scaffold，并且 `qwen_plugin_kernels.h` 中也有 `qwen_rmsnorm_fp16(...)` 声明，但当前 engine builder 实际使用的是 `engine/qwen_layer_builder.py::rmsnorm()` 中的 TensorRT 原生层组合。

没有优先手写 RMSNorm plugin，主要原因是：

1. RMSNorm 可以用 TensorRT 原生层清楚表达。
2. 当前真正需要自定义 kernel 的瓶颈和表达难点集中在 AWQ INT4 Linear、KV cache update、decode attention。
3. RMSNorm 的数值稳定性比“少一个原生层子图”更重要，当前实现可以显式控制 FP32 reduction 路径。
4. 现有 `rmsnorm_kernel.cu` 是 correctness-first 的简单 block reduction，并不是已经深度优化的生产级 RMSNorm plugin。
5. 少接一个 plugin 可以减少序列化、版本兼容、调试和 runtime 加载复杂度。

RMSNorm 的数学形式是：

```text
rms = sqrt(mean(x^2) + eps)
y = (x / rms) * weight
```

当前工程在 TensorRT network 中把它拆成原生层：

```text
x
  -> cast FP32
  -> ElementWise PROD: x_fp32 * x_fp32
  -> Reduce AVG over hidden dimension
  -> ElementWise SUM: mean + eps
  -> Unary SQRT
  -> Unary RECIP
  -> ElementWise PROD: x_fp32 * inv_rms
  -> Constant RMSNorm weight, FP32
  -> ElementWise PROD: normed * weight
  -> cast FP16
```

对应代码在 `QwenLayerBuilder.rmsnorm()` 中：

```python
x_fp32 = self.cast(x, self.trt.float32, "rms_x_fp32")
square_layer = self.network.add_elementwise(x_fp32, x_fp32, self.trt.ElementWiseOperation.PROD)
reduce_layer = self.network.add_reduce(x2, self.trt.ReduceOperation.AVG, hidden_axis, True)
eps_layer = self.network.add_elementwise(mean, self.scalar(eps, (1, 1, 1), np.float32), self.trt.ElementWiseOperation.SUM)
sqrt_layer = self.network.add_unary(mean_eps, self.trt.UnaryOperation.SQRT)
recip_layer = self.network.add_unary(rms, self.trt.UnaryOperation.RECIP)
norm_layer = self.network.add_elementwise(x_fp32, inv, self.trt.ElementWiseOperation.PROD)
out_layer = self.network.add_elementwise(normed, self.constant(weight, "rms_weight"), self.trt.ElementWiseOperation.PROD)
return self.cast(out, self.trt.float16, "rms_out_fp16")
```

这里有一个重要细节：RMSNorm 内部不是简单地全程 FP16。代码会先把输入 cast 到 FP32，并且对关键层显式设置：

```python
layer.precision = self.trt.float32
layer.set_output_type(0, self.trt.float32)
```

这样做是为了避免 transformer residual stream 中偶发较大值时，`x * x` 或 reduce 如果走 FP16 导致溢出。当前工程曾经遇到过深层 residual outlier 使 RMSNorm square/reduce 溢出的问题，因此 RMSNorm 的 square、mean、eps、sqrt、reciprocal、multiply weight 路径都尽量保持 FP32，最后再 cast 回 FP16，匹配主干 activation 的 FP16 数据流。

RMSNorm 在当前 decoder 中出现三类位置：

| 位置 | 调用 | 当前实现 |
|---|---|---|
| attention 前 | `self.rmsnorm(x, "...input_layernorm.weight")` | TensorRT 原生层子图，内部 FP32，输出 FP16 |
| MLP 前 | `self.rmsnorm(x, "...post_attention_layernorm.weight")` | TensorRT 原生层子图，内部 FP32，输出 FP16 |
| final norm | `self.rmsnorm(x, "model.norm.weight")` | TensorRT 原生层子图，后续接 final logits |

因此，当前项目的策略是：

```text
RMSNorm:
  用 TensorRT 原生层表达
  内部关键计算保持 FP32
  输出回 FP16
  暂不作为正式 plugin 接入

AWQLinear / RoPEKVCacheUpdate / DecodeAttention:
  用 plugin 表达
  因为它们涉及 packed INT4、cache side effect、runtime past_len、decode-only kernel 等原生层不易表达或不易优化的逻辑
```

未来如果 profiling 证明 RMSNorm 成为明显瓶颈，可以再把 `rmsnorm_kernel.cu` 升级为正式 `RMSNormPlugin`，但那时需要重新处理 shape/type inference、serialization、FP32 accumulation、epsilon、权重传递和 TensorRT 版本兼容等问题。当前阶段先用原生层实现，是更稳妥的工程取舍。

## 2. 当前 plugin 文件结构

当前 plugin 相关文件位于 `plugins/`：

```text
plugins/
  CMakeLists.txt
  plugin_registry.cpp
  qwen_plugin_kernels.h

  awq_linear_plugin.cpp
  awq_linear_kernel.cu

  rope_kv_cache_plugin.cpp
  rope_kv_cache_kernel.cu

  decode_attention_plugin.cpp
  decode_attention_kernel.cu

  rmsnorm_kernel.cu
```

文件职责如下：

| 文件 | 作用 |
|---|---|
| `*_plugin.cpp` | TensorRT plugin C++ wrapper，负责接口、序列化、shape、format、enqueue |
| `*_kernel.cu` | 真正执行计算的 CUDA kernel |
| `qwen_plugin_kernels.h` | C++ plugin wrapper 与 CUDA kernel wrapper 之间的函数声明 |
| `plugin_registry.cpp` | 提供库加载时的 smoke 输出函数 |
| `CMakeLists.txt` | 编译 `libqwen_trt_plugins.so` |

最终生成的动态库是：

```text
build/plugins/libqwen_trt_plugins.so
```

这个 `.so` 同时包含：

- TensorRT plugin class。
- plugin creator。
- CUDA kernel wrapper。
- CUDA device kernel。
- `REGISTER_TENSORRT_PLUGIN(...)` 注册逻辑。

## 3. Plugin 的两层结构：Plugin class 与 PluginCreator

TensorRT V2 plugin 通常分为两类 C++ class：

1. plugin class：继承 `IPluginV2DynamicExt`，表示一个具体 layer 实例。
2. plugin creator：继承 `IPluginCreator`，负责根据 Python/C++ 传入的 `PluginFieldCollection` 创建 plugin 实例，或者从 engine 序列化数据反序列化 plugin。

以 `AWQLinearPlugin` 为例：

```cpp
class AWQLinearPlugin final : public IPluginV2DynamicExt {
  ...
};

class AWQLinearPluginCreator final : public IPluginCreator {
  ...
};

REGISTER_TENSORRT_PLUGIN(AWQLinearPluginCreator);
```

`REGISTER_TENSORRT_PLUGIN` 会把 creator 注册到 TensorRT plugin registry。Python 构建 network 时就可以通过名字找到它：

```python
creator = trt.get_plugin_registry().get_plugin_creator("AWQLinearPlugin", "1", "")
```

## 4. 一个 Plugin class 需要实现哪些核心方法

当前三个 plugin 都实现了类似的方法。下面按职责解释。

### 4.1 `getNbOutputs()`

告诉 TensorRT 这个 plugin 有几个输出。

当前 plugin 的输出数不同：

```cpp
AWQLinearPlugin::getNbOutputs() -> 1
RoPEKVCacheUpdatePlugin::getNbOutputs() -> 2
DecodeAttentionPlugin::getNbOutputs() -> 1
```

具体输出含义：

- `AWQLinearPlugin`: Linear 输出 FP16 activation。
- `RoPEKVCacheUpdatePlugin`: 旋转后的 Q/K，即 `q_rope` 和 `k_rope`。
- `DecodeAttentionPlugin`: 当前 token 的 attention output。

### 4.2 `getOutputDimensions()`

告诉 TensorRT 输出 tensor 的 shape。

例如 `AWQLinearPlugin`：

```cpp
DimsExprs out = inputs[0];
out.d[out.nbDims - 1] = exprBuilder.constant(out_features_);
return out;
```

含义是：

```text
input:  [batch, seq_len, in_features]
output: [batch, seq_len, out_features]
```

`RoPEKVCacheUpdatePlugin` 的 output 0 与输入 Q shape 一致，output 1 与输入 K shape 一致。`DecodeAttentionPlugin` 的输出 shape 与输入 Q shape 一致。

### 4.3 `supportsFormatCombination()`

告诉 TensorRT plugin 支持哪些 dtype 和 tensor format。

当前实现都限制为：

```cpp
TensorFormat::kLINEAR
DataType::kHALF
```

也就是说，plugin 输入输出必须是线性内存布局的 FP16 tensor。`AWQLinearPlugin` 的权重不是 TensorRT input tensor，而是 plugin field/serialized data，因此这里不需要声明 qweight 的 INT4 format。

### 4.4 `configurePlugin()`

TensorRT 会在 build 阶段调用这个方法，让 plugin 根据 input/output desc 做配置。

当前工程里该方法基本为空，因为必要参数已经通过 plugin field 固定传入，例如：

- `in_features`
- `out_features`
- `q_heads`
- `kv_heads`
- `head_dim`
- `max_seq_len`
- `past_len`

### 4.5 `getWorkspaceSize()`

告诉 TensorRT plugin 每次 enqueue 需要多少临时 workspace。

当前状态：

- `AWQLinearPlugin`: 返回 `0`。
- `DecodeAttentionPlugin`: 返回 `0`。
- `RoPEKVCacheUpdatePlugin`: opt5 后返回 `0`。

之前 `RoPEKVCacheUpdatePlugin` 会申请 q/k 临时 workspace，并通过 device-to-device memcpy 复制 Q/K。opt5 后改成直接读输入、直接写 `q_rope/k_rope` output 和 KV cache，因此 workspace 归零。

注意：`getWorkspaceSize()` 返回的是 TensorRT 给 plugin enqueue 的临时 workspace，不是 CUDA kernel 的 shared memory，也不是 plugin 自己持有的权重 device buffer。

### 4.6 `enqueue()`

这是 plugin 的运行核心。TensorRT engine 执行到 plugin layer 时，会调用 `enqueue()`。

`enqueue()` 会收到：

```cpp
PluginTensorDesc const* inputDesc
PluginTensorDesc const* outputDesc
void const* const* inputs
void* const* outputs
void* workspace
cudaStream_t stream
```

当前项目的 `enqueue()` 基本流程是：

```text
1. 读取输入 tensor 指针。
2. 读取输出 tensor 指针。
3. 根据 plugin 内部参数准备 CUDA kernel wrapper 参数。
4. 在 TensorRT 传入的 stream 上 launch CUDA kernel。
5. 返回 0 表示成功，非 0 表示失败。
```

例如 `AWQLinearPlugin::enqueue()`：

```cpp
auto status = qwen_awq_linear_w4a16_fp16(
    static_cast<const half*>(inputs[0]),
    static_cast<const std::int32_t*>(qweight_dev_),
    static_cast<const std::int32_t*>(qzeros_dev_),
    static_cast<const half*>(scales_dev_),
    static_cast<half*>(outputs[0]),
    rows,
    in_features_,
    out_features_,
    group_size_,
    stream);
```

非常重要的一点：plugin 必须使用 TensorRT 给的 `stream`，不能自己随意同步默认流。否则会破坏 TensorRT runtime 的异步执行和 benchmark 的 stream 计时。

### 4.7 `getOutputDataType()`

告诉 TensorRT 输出 dtype。

当前三个 plugin 都输出 FP16：

```cpp
return DataType::kHALF;
```

### 4.8 `clone()`

TensorRT 可能在 build/runtime 内部复制 plugin 实例。`clone()` 要创建一个语义等价的新 plugin，并保留 namespace。

例如：

```cpp
auto* p = new AWQLinearPlugin(name_, in_features_, out_features_, group_size_, qweight_host_, qzeros_host_, scales_host_);
p->namespace_ = namespace_;
return p;
```

### 4.9 `initialize()` 与 `terminate()`

plugin 生命周期钩子。当前实现中大多为空或返回成功。

`AWQLinearPlugin` 的 device weight 是 lazy allocation，即第一次 `enqueue()` 时通过 `ensureDevice()` 分配，而不是在 `initialize()` 中分配。

### 4.10 `serialize()` 与反序列化构造函数

这是 plugin 能进入 `.plan` engine 的关键。

构建 engine 时，TensorRT 会调用：

```cpp
getSerializationSize()
serialize(void* buffer)
```

把 plugin 状态写入 engine。

runtime 反序列化 engine 时，TensorRT 会通过 creator 调用：

```cpp
deserializePlugin(char const* name, void const* serialData, std::size_t serialLength)
```

再进入 plugin 的反序列化构造函数，从 `serialData` 恢复内部状态。

这就是为什么 `AWQLinearPlugin` 的 qweight/qzeros/scales 会被写进 `.plan` 文件。

### 4.11 `destroy()`、`getPluginType()`、`getPluginVersion()`、namespace

这些是 TensorRT plugin registry 和生命周期管理需要的方法：

- `destroy()`：释放 plugin 对象。
- `getPluginType()`：返回 plugin 名称，例如 `AWQLinearPlugin`。
- `getPluginVersion()`：返回版本，例如 `"1"`。
- `setPluginNamespace()` / `getPluginNamespace()`：namespace 管理。

当前 Python 侧查找 creator 时 namespace 使用空字符串：

```python
get_plugin_creator("AWQLinearPlugin", "1", "")
```

## 5. PluginCreator 如何接收 Python 传入的参数

Python 侧创建 plugin 时会构造 `PluginFieldCollection`。

例如 `AWQLinearPlugin`：

```python
plugin_fields = [
    trt.PluginField("qweight", fields["qweight"], trt.PluginFieldType.INT32),
    trt.PluginField("qzeros", fields["qzeros"], trt.PluginFieldType.INT32),
    trt.PluginField("scales", fields["scales_bits"], trt.PluginFieldType.INT16),
    trt.PluginField("in_features", np.array([fields["in_features"]], dtype=np.int32), trt.PluginFieldType.INT32),
    trt.PluginField("out_features", np.array([fields["out_features"]], dtype=np.int32), trt.PluginFieldType.INT32),
    trt.PluginField("group_size", np.array([fields["group_size"]], dtype=np.int32), trt.PluginFieldType.INT32),
]
plugin = creator.create_plugin(name, trt.PluginFieldCollection(plugin_fields))
```

C++ creator 的 `createPlugin()` 会遍历这些 field：

```cpp
for (int i = 0; fc != nullptr && i < fc->nbFields; ++i) {
  PluginField const& f = fc->fields[i];
  if (std::strcmp(f.name, "qweight") == 0) { ... }
  else if (std::strcmp(f.name, "qzeros") == 0) { ... }
  else if (std::strcmp(f.name, "scales") == 0) { ... }
  ...
}
```

对于 `AWQLinearPlugin`，这些 field 包含真实权重数据。对于 KV cache 相关 plugin，field 主要是 shape 和超参数，例如 head 数、head_dim、max_seq_len、static fallback `past_len`、rope_theta。decode 当前还会额外传入 runtime `past_len` tensor binding。

## 6. Plugin 如何加入 TensorRT Network

Python 侧通过 `network.add_plugin_v2()` 把 plugin 作为一个 layer 加入 network。

### 6.1 AWQLinearPlugin 加入 network

在 `QwenLayerBuilder.awq_linear_plugin()` 中：

```python
creator = trt.get_plugin_registry().get_plugin_creator("AWQLinearPlugin", "1", "")
plugin = creator.create_plugin(f"{name}_awq_linear", trt.PluginFieldCollection(plugin_fields))
layer = network.add_plugin_v2([x], plugin)
layer.precision = trt.float16
layer.set_output_type(0, trt.float16)
return layer.get_output(0)
```

这个 plugin layer 的输入是 FP16 activation `x`，输出是 FP16 Linear 结果。

在 decoder layer 中，下面这些投影都会调用 `self.linear()`，因此在 `awq_plugin` 模式下都会成为 `AWQLinearPlugin`：

- `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`
- `gate_proj`
- `up_proj`
- `down_proj`
- `lm_head`

### 6.2 RoPEKVCacheUpdatePlugin 加入 network

在 prefill 和 decode 模式下，Q/K/V 先经过 Linear 和 split heads，然后进入：

```python
q_rope, k_rope = self.rope_kv_cache_update_plugin(q, k, v, k_cache, v_cache, name, past_len=past_len)
```

该函数创建 plugin：

```python
inputs = [q, k, v, k_cache, v_cache]
if past_len is not None:
    inputs.append(past_len)
layer = network.add_plugin_v2(inputs, plugin)
```

输入：

- 当前 token 的 Q
- 当前 token 的 K
- 当前 token 的 V
- 对应层的 K cache binding
- 对应层的 V cache binding
- decode 阶段可选的 runtime `past_len` int32 binding

输出：

- RoPE 后的 Q，即 `q_rope`
- RoPE 后的 K，即 `k_rope`

副作用：

- prefill 阶段，plugin 的 CUDA kernel 会把整段 prompt 的 RoPE 后 K 写入 K cache，把原始 V 写入 V cache。
- decode 阶段，plugin 的 CUDA kernel 会把当前 token 的 RoPE 后 K 和原始 V 写入 `past_len` 位置。

因此，cache 中保存的不是“RoPE 前 K/V”二元组，而是：

```text
k_cache[pos] = RoPE(K[pos])
v_cache[pos] = V[pos]
```

后续 decode attention 直接从 `k_cache` 读取已经旋转好的历史 K，从 `v_cache` 读取未旋转的历史 V。

### 6.3 DecodeAttentionPlugin 加入 network

`RoPEKVCacheUpdatePlugin` 输出 `q_rope` 后，decode attention plugin 接着执行：

```python
layer = network.add_plugin_v2([q_rope, k_cache, v_cache, past_len], plugin)
```

输入：

- `q_rope`
- K cache
- V cache
- runtime `past_len`

输出：

- 当前 token attention output，随后 merge heads 并进入 `o_proj`。

## 7. Plugin 从源码到动态库

`plugins/CMakeLists.txt` 中定义：

```cmake
add_library(qwen_trt_plugins SHARED
  rmsnorm_kernel.cu
  awq_linear_kernel.cu
  rope_kv_cache_kernel.cu
  decode_attention_kernel.cu
  plugin_registry.cpp
)
```

如果找到 TensorRT 头文件和 `libnvinfer`，会额外编译三个 plugin wrapper：

```cmake
target_sources(qwen_trt_plugins PRIVATE
  awq_linear_plugin.cpp
  rope_kv_cache_plugin.cpp
  decode_attention_plugin.cpp
)
```

并链接：

```cmake
target_link_libraries(qwen_trt_plugins PUBLIC ${TENSORRT_INFER_LIB})
target_link_libraries(qwen_trt_plugins PUBLIC CUDA::cudart)
```

当前 Jetson 编译目标：

```cmake
CUDA_ARCHITECTURES "87"
```

也就是 Orin Nano 对应的 `sm_87`。

最终输出：

```text
build/plugins/libqwen_trt_plugins.so
```

### 7.1 C++ plugin wrapper 如何关联到对应的 `.cu`

这里最容易误解的一点是：`awq_linear_plugin.cpp` 和 `awq_linear_kernel.cu` 并不是因为文件名前缀相同就被 CMake 或 TensorRT 自动绑定。真正的关联来自三个层面：

1. 公共头文件声明。
2. `.cu` 文件提供同名函数定义。
3. CMake 把 `.cpp` 和 `.cu` 编译、链接进同一个 shared library。

以 `AWQLinearPlugin` 为例，`awq_linear_plugin.cpp` 顶部包含：

```cpp
#include "qwen_plugin_kernels.h"
```

`qwen_plugin_kernels.h` 中声明了 C wrapper：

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
    cudaStream_t stream);
```

然后 `awq_linear_plugin.cpp` 的 `enqueue()` 直接调用这个函数：

```cpp
auto status = qwen_awq_linear_w4a16_fp16(
    static_cast<const half*>(inputs[0]),
    static_cast<const std::int32_t*>(qweight_dev_),
    static_cast<const std::int32_t*>(qzeros_dev_),
    static_cast<const half*>(scales_dev_),
    static_cast<half*>(outputs[0]),
    rows,
    in_features_,
    out_features_,
    group_size_,
    stream);
```

这个函数的真实定义在 `awq_linear_kernel.cu` 中：

```cpp
extern "C" cudaError_t qwen_awq_linear_w4a16_fp16(...) {
  if (rows == 1) {
    awq_linear_w4a16_gemv_pack8_kernel<<<...>>>(...);
  } else {
    awq_linear_w4a16_kernel<<<...>>>(...);
  }
  return cudaGetLastError();
}
```

也就是说，`.cpp` 只认识一个普通的 host 函数符号 `qwen_awq_linear_w4a16_fp16()`；`.cu` 负责实现这个 host wrapper，并在 wrapper 内部 launch `__global__` CUDA kernel。`extern "C"` 的作用是让这个符号按 C ABI 导出，避免 C++ name mangling 导致 `.cpp` 和 `.cu` 看到的符号名不一致。

最后，`plugins/CMakeLists.txt` 把两边放进同一个 target：

```cmake
add_library(qwen_trt_plugins SHARED
  rmsnorm_kernel.cu
  awq_linear_kernel.cu
  rope_kv_cache_kernel.cu
  decode_attention_kernel.cu
  plugin_registry.cpp
)

target_sources(qwen_trt_plugins PRIVATE
  awq_linear_plugin.cpp
  rope_kv_cache_plugin.cpp
  decode_attention_plugin.cpp
)
```

编译时大致发生的是：

```text
awq_linear_plugin.cpp  -> C++ compiler -> awq_linear_plugin.cpp.o
awq_linear_kernel.cu   -> nvcc         -> awq_linear_kernel.cu.o
link both objects      -> libqwen_trt_plugins.so
```

链接阶段会把 `awq_linear_plugin.cpp.o` 里未解析的 `qwen_awq_linear_w4a16_fp16` 符号，解析到 `awq_linear_kernel.cu.o` 里提供的定义。运行阶段 TensorRT 调用的是 `.cpp` 里的 `AWQLinearPlugin::enqueue()`；`enqueue()` 再调用 `.cu` 暴露的 wrapper；wrapper 最后把真正的 device kernel 提交到 TensorRT 传入的 CUDA stream。

因此，cpp/cu 的对应关系可以总结为：

```text
*_plugin.cpp
  include qwen_plugin_kernels.h
  call qwen_xxx_fp16(..., stream)

qwen_plugin_kernels.h
  declare extern "C" qwen_xxx_fp16(...)

*_kernel.cu
  define extern "C" qwen_xxx_fp16(...)
  launch __global__ kernel<<<grid, block, shared, stream>>>(...)

CMakeLists.txt
  compile cpp + cu into the same libqwen_trt_plugins.so
```

这也解释了几个常见错误：

- 如果 `.cpp` 调用了一个 header 里声明但 `.cu` 没有定义的函数，链接时会出现 undefined reference。
- 如果 `.cu` 文件没有加入 `qwen_trt_plugins` target，即使代码存在也不会被链接进 `.so`。
- 如果声明和定义的参数类型、`extern "C"`、命名不一致，可能会链接失败，或者更糟糕的是运行时按错误 ABI 传参。
- 文件名相似只是工程约定，不是机制本身；一个 `.cpp` 可以调用多个 `.cu` wrapper，一个 `.cu` 也可以提供多个 wrapper。

## 8. 构建 engine 时如何使用 plugin

构建 prefill/decode engine 时，脚本会先加载 plugin library：

```python
plugin_library = Path(args.plugin_library)
if args.weight_source == "awq_plugin":
    load_plugin_library(plugin_library)
```

`load_plugin_library()` 内部使用：

```python
ctypes.CDLL(str(resolved))
```

加载 `.so` 后，`REGISTER_TENSORRT_PLUGIN(...)` 注册过的 creator 才会出现在 TensorRT plugin registry 中。

然后 `build_network()` 调 `QwenLayerBuilder` 创建 network，遇到 plugin 算子时：

```text
get_plugin_creator -> create_plugin -> network.add_plugin_v2
```

最后：

```python
serialized = builder.build_serialized_network(network, config)
output.write_bytes(bytes(serialized))
```

TensorRT 会把 network 编译成 `.plan`，其中包含 plugin layer 的序列化数据。

## 9. Runtime 中如何使用 plugin

benchmark/runtime 运行 `.plan` 前也要加载同一个 plugin 动态库：

```python
plugin_library = root / "build/plugins/libqwen_trt_plugins.so"
load_plugin_library(plugin_library)
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
```

这里有一个关键点：

```text
构建 engine 时需要 plugin library。
反序列化 engine 时也需要 plugin library。
```

原因是 `.plan` 中保存了 plugin name/version/serialized data，但没有保存 C++/CUDA 执行代码。反序列化时 TensorRT 必须在 registry 中找到同名同版本 creator，才能重建 plugin object。

如果 runtime 没有加载 `.so`，典型结果是 engine 反序列化失败，或找不到 plugin creator。

## 10. `.plan` 里到底保存了 plugin 的什么

以 `AWQLinearPlugin` 为例，`.plan` 中保存：

- plugin type: `AWQLinearPlugin`
- plugin version: `1`
- namespace
- input/output tensor 信息
- plugin 序列化数据：
  - `in_features`
  - `out_features`
  - `group_size`
  - qweight 数量与内容
  - qzeros 数量与内容
  - scales 数量与内容

`.plan` 不保存：

- `awq_linear_plugin.cpp` 的机器码。
- `awq_linear_kernel.cu` 的 kernel 代码。
- `libqwen_trt_plugins.so` 本身。

这些执行代码来自运行时加载的 `.so`。

所以可以理解为：

```text
.plan 保存 plugin layer 和数据。
.so 提供 plugin class 和 CUDA kernel 实现。
```

## 11. AWQLinearPlugin 编程细节

`AWQLinearPlugin` 是当前最复杂的 plugin，因为它带权重，并且权重会序列化进 engine。

### 11.1 权重字段

Python 侧传入：

- `qweight`: packed INT4 weight，类型 int32。
- `qzeros`: packed INT4 zero，类型 int32。
- `scales`: FP16 scale 的 bit 表示，类型 int16。
- `in_features`
- `out_features`
- `group_size`

C++ 侧保存为：

```cpp
std::vector<std::int32_t> qweight_host_;
std::vector<std::int32_t> qzeros_host_;
std::vector<half> scales_host_;
```

### 11.2 序列化

`getSerializationSize()` 计算所有标量和 vector 的字节数。

`serialize()` 写入：

```text
in_features
out_features
group_size
qweight_count
qzeros_count
scales_count
qweight data
qzeros data
scales data
```

反序列化构造函数按同样顺序读回。

### 11.3 Device weight lazy allocation

plugin 反序列化后，权重首先在 host vector 中。第一次执行 `enqueue()` 时调用：

```cpp
ensureDevice()
```

内部执行：

```cpp
cudaMalloc(&qweight_dev_, qweight_bytes)
cudaMalloc(&qzeros_dev_, qzeros_bytes)
cudaMalloc(&scales_dev_, scales_bytes)
cudaMemcpy(qweight_dev_, qweight_host_.data(), ...)
cudaMemcpy(qzeros_dev_, qzeros_host_.data(), ...)
cudaMemcpy(scales_dev_, scales_host_.data(), ...)
```

这样 CUDA kernel 可以直接从 device weight 读取。

### 11.4 rows 计算与 prefill/decode 分支

`enqueue()` 中根据 input tensor shape 计算：

```cpp
int rows = 1;
for (int i = 0; i + 1 < inputDesc[0].dims.nbDims; ++i) {
  rows *= inputDesc[0].dims.d[i];
}
```

对于当前 engine：

- prefill: input `[1, 256, hidden]`，`rows=256`。
- decode: input `[1, 1, hidden]`，`rows=1`。

CUDA wrapper 中：

```cpp
if (rows == 1) {
  awq_linear_w4a16_gemv_pack8_kernel<<<...>>>(...);
} else {
  awq_linear_w4a16_kernel<<<...>>>(...);
}
```

因此 decode 使用阶段 13 优化后的 packed-8 GEMV kernel，prefill 继续使用 general kernel。

## 12. RoPEKVCacheUpdatePlugin 编程细节

该 plugin 在 prefill engine 和 decode engine 中都会使用。

输入：

```text
q
k
v
k_cache
v_cache
past_len    # decode 阶段可选；prefill 不传，使用 static fallback 0
```

输出：

```text
q_rope
k_rope
```

内部参数：

- `q_heads`
- `kv_heads`
- `head_dim`
- `max_seq_len`
- `past_len`
- `rope_theta`

主要职责：

1. 对 Q 做 RoPE，输出 `q_rope`。
2. 对 K 做 RoPE，输出 `k_rope`。
3. 把 `k_rope` 写入 `k_cache[past_len + token]`。
4. 把原始 V 写入 `v_cache[past_len + token]`。

在 prefill 中，`seq_len=prompt_len`，`past_len=0`，所以一次写入整段 prompt 的 RoPE 后 K 和原始 V。
在 decode 中，`seq_len=1`，`past_len` 来自 runtime input binding，所以每次追加一个新 token。

更准确地说，写入 cache 的内容是：

```text
prefill:
  k_cache[token] = RoPE(K[token])
  v_cache[token] = V[token]

decode:
  k_cache[past_len] = RoPE(K_current)
  v_cache[past_len] = V_current
```

K cache 保存 RoPE 后的 K，是因为后续 attention score 计算使用的是 `Q_rope dot K_rope`。V cache 保存原始 V，是因为 V 只参与 softmax probability 之后的加权求和，不做位置旋转。

阶段 13 opt5 之后，该 plugin 不再申请 workspace，也不再做 device-to-device memcpy：

```cpp
std::size_t getWorkspaceSize(...) const noexcept override {
  return 0;
}
```

`enqueue()` 直接调用：

```cpp
qwen_rope_kv_cache_update_fp16(
    q,
    k,
    v,
    q_out,
    k_out,
    k_cache,
    v_cache,
    past_len_ptr,
    ...
    stream);
```

注意：TensorRT plugin 的正式输出是 `q_rope` 和 `k_rope`。写 K/V cache 是通过输入 binding 指针实现的 in-place side effect，其中 K cache 写入的是 RoPE 后 K，V cache 写入的是原始 V。这是 prefill/decode 共享同一套外部 KV cache 的关键设计。

## 13. DecodeAttentionPlugin 编程细节

该 plugin 也只在 decode engine 中使用。

输入：

```text
q_rope
k_cache
v_cache
past_len    # decode 当前实现会传入
```

输出：

```text
attention output
```

内部参数：

- `q_heads`
- `kv_heads`
- `head_dim`
- `max_seq_len`
- `past_len` static fallback；当前 decode 也支持 runtime `past_len` binding

CUDA kernel 逻辑：

1. 每个 `q_head` 一个 block。
2. 根据 GQA 映射找到对应 `kv_head`。
3. 对 `pos=0..past_len` 计算 QK score。
4. 做 softmax。
5. 用 softmax probability 加权 V cache。
6. 输出当前 token 的 attention result。

shared memory 中主要保存：

- attention score
- q_shared
- reduce buffer

launcher 中 shared memory 按实际 `total_len = past_len + 1` 申请，而不是固定按 `max_seq_len` 申请。

## 14. Plugin 在 prefill engine 与 decode engine 中的分布

| Plugin | Prefill Engine | Decode Engine | 作用 |
|---|---|---|---|
| `AWQLinearPlugin` | 有 | 有 | AWQ INT4 W4A16 Linear |
| `RoPEKVCacheUpdatePlugin` | 有 | 有 | prefill 写 prompt 的 RoPE 后 K cache 和原始 V cache；decode 追加当前 token 的 RoPE 后 K 和原始 V；输出 `q_rope/k_rope` |
| `DecodeAttentionPlugin` | 无 | 有 | 使用 KV cache 做单 token attention |

prefill 仍然使用 full attention 子图处理完整 prompt，但现在会先通过 `RoPEKVCacheUpdatePlugin` 得到 `q_rope/k_rope`，同时把 prompt 的 RoPE 后 K 和原始 V 写入外部 cache。prefill 不需要 `DecodeAttentionPlugin`，因为 prompt 内部 attention 仍由 TensorRT 原生 full attention 子图完成。

decode 需要它们，因为 decode engine 的输入包含 28 层 K/V cache binding，必须在每一步更新 cache 并从 cache 中读历史 token。

## 15. Plugin 与 engine/runtime 的完整链路

可以把 plugin 接入 TensorRT 的生命周期分为 6 步。

### 第 1 步：写 CUDA kernel

例如：

```text
plugins/awq_linear_kernel.cu
```

提供 C wrapper：

```cpp
extern "C" cudaError_t qwen_awq_linear_w4a16_fp16(...);
```

### 第 2 步：写 plugin wrapper

例如：

```text
plugins/awq_linear_plugin.cpp
```

实现：

- `IPluginV2DynamicExt`
- `IPluginCreator`
- `REGISTER_TENSORRT_PLUGIN`

### 第 3 步：编译成 `.so`

通过 CMake 构建：

```text
build/plugins/libqwen_trt_plugins.so
```

### 第 4 步：构建 network 前加载 `.so`

```python
load_plugin_library("build/plugins/libqwen_trt_plugins.so")
```

这样 TensorRT plugin registry 中才能找到 creator。

### 第 5 步：把 plugin layer 加入 network

```python
creator = trt.get_plugin_registry().get_plugin_creator("AWQLinearPlugin", "1", "")
plugin = creator.create_plugin(name, fields)
layer = network.add_plugin_v2([x], plugin)
```

### 第 6 步：build engine 并在 runtime 加载执行

构建：

```python
serialized = builder.build_serialized_network(network, config)
output.write_bytes(bytes(serialized))
```

运行：

```python
load_plugin_library("build/plugins/libqwen_trt_plugins.so")
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(plan_bytes)
context = engine.create_execution_context()
context.execute_async_v3(stream)
```

执行到 plugin layer 时，TensorRT 调用对应 plugin 的 `enqueue()`，再 launch CUDA kernel。

## 16. Debug 与验证细节

`AWQLinearPlugin` 中保留了 `QWEN_PLUGIN_DEBUG` 环境变量控制的调试输出。

启用后会打印：

- 反序列化后的 in/out/group。
- qweight/qzero/scales 的首元素。
- enqueue 时输入 shape。
- rows 计算结果。
- 输入输出前几个元素。
- CUDA error。

这类调试逻辑不能常开，因为其中包含 `cudaMemcpy` 和 `cudaStreamSynchronize`，会影响性能测量。

## 17. 编程注意事项

### 17.1 plugin 版本和名称要稳定

Python 查找 creator 使用：

```python
get_plugin_creator("AWQLinearPlugin", "1", "")
```

C++ 中必须匹配：

```cpp
constexpr char kPluginName[] = "AWQLinearPlugin";
constexpr char kPluginVersion[] = "1";
```

如果改名或改版本，旧 `.plan` 可能无法反序列化。

### 17.2 serialize 和 deserialize 顺序必须一致

写入顺序和读取顺序必须完全一致。尤其是带 vector 的 `AWQLinearPlugin`，必须同时记录 count 和 data。

### 17.3 supportsFormatCombination 要和 network tensor dtype 对齐

当前 plugin 都要求 FP16 linear tensor。如果 Python builder 给了 FP32 tensor，TensorRT build 可能失败。

### 17.4 enqueue 必须使用 TensorRT 传入的 stream

所有 CUDA kernel launch 都应该使用 `enqueue()` 参数中的 `cudaStream_t stream`。不要在正常路径中强制同步。

### 17.5 plugin 内部 side effect 要非常谨慎

`RoPEKVCacheUpdatePlugin` 会写入 K/V cache input binding 指向的 memory。这是当前 prefill/decode cache 更新设计的一部分，但它依赖 runtime 传入可写的 cache buffer。

如果未来把 cache tensor 变成真正的只读输入，或者 TensorRT 对 alias/side effect 做更严格假设，这里需要重新设计成显式 output binding。

### 17.6 device memory 生命周期要明确

`AWQLinearPlugin` 使用 lazy allocation 保存 device weights，并在析构/terminate 路径释放。新增 plugin 时需要明确：

- 哪些数据序列化进 engine。
- 哪些数据运行时 cudaMalloc。
- 什么时候释放。
- clone 后是否共享或复制状态。

## 18. 当前实现与 TensorRT 10 新插件接口的关系

当前工程使用：

```cpp
IPluginV2DynamicExt
IPluginCreator
REGISTER_TENSORRT_PLUGIN
```

在 TensorRT 10 上编译时会看到 deprecation warning，这是因为 TensorRT 10 推荐新的 plugin 接口。但当前实现已经在 Jetson 上成功：

- 编译 `libqwen_trt_plugins.so`
- build prefill/decode `.plan`
- runtime 反序列化 engine
- benchmark 执行 plugin layer

后续如果迁移到 TensorRT 10 新 plugin 接口，需要重点迁移：

- plugin creator 注册方式。
- shape/type inference 接口。
- serialization/deserialization 接口。
- enqueue/runtime resource 管理。

但迁移接口不应改变当前 CUDA kernel 的核心计算逻辑，尤其是 `AWQLinearPlugin` 的 packed-8 decode GEMV kernel。

## 19. 小结

在当前项目中，plugin 的作用可以概括为：

```text
TensorRT 原生层负责搭常规 transformer 子图。
Plugin 负责 TensorRT 原生层难以表达或需要深度优化的自定义算子。
```

当前三个核心 plugin 分工是：

- `AWQLinearPlugin`: 把 AWQ INT4 W4A16 Linear 作为 TensorRT layer 放入 prefill/decode engine。
- `RoPEKVCacheUpdatePlugin`: prefill/decode 共用，完成 RoPE、输出 `q_rope/k_rope`，并向外部 cache 写入 RoPE 后 K 和原始 V。
- `DecodeAttentionPlugin`: decode-only，从 KV cache 读取历史 token 并计算 attention。

plugin 进入 engine 的关键链路是：

```text
PluginField -> createPlugin -> network.add_plugin_v2 -> serialize into .plan
```

runtime 使用 plugin 的关键链路是：

```text
load .so -> deserialize engine -> TensorRT finds plugin creator -> enqueue -> CUDA kernel
```

因此，`.plan` 中有 plugin layer 和序列化数据，`.so` 中有 plugin 执行代码。两者必须同时匹配，engine 才能正常运行。
