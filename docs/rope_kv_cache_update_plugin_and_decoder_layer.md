# RoPEKVCacheUpdatePlugin 与 decoder_layer 代码说明

更新时间：2026-07-03

本文说明 `engine/qwen_layer_builder.py` 中的 `rope_kv_cache_update_plugin()` 与 `plugins/` 目录下 `RoPEKVCacheUpdatePlugin` 的联系和区别，并详细分析当前 `decoder_layer()` 如何在 prefill 阶段写入 KV Cache。

## 1. 先给结论

当前工程里有三个层次：

| 层次 | 文件 | 作用 |
|---|---|---|
| Python Network 包装层 | `engine/qwen_layer_builder.py::rope_kv_cache_update_plugin()` | 在 TensorRT Network 里创建一个 plugin layer，把 Q/K/V/cache/past_len 这些 `ITensor` 接到图中 |
| TensorRT Plugin C++ 包装层 | `plugins/rope_kv_cache_plugin.cpp` | 实现 `IPluginV2DynamicExt`，告诉 TensorRT 这个 plugin 的输入、输出、dtype、shape、序列化和 `enqueue()` 行为 |
| CUDA Kernel 计算层 | `plugins/rope_kv_cache_kernel.cu` | 真正执行 RoPE，写 `q_rope/k_rope` 输出，并把 K/V 写入外部 KV Cache |

一句话概括：

```text
qwen_layer_builder.py 负责“把 plugin 放进 TensorRT 图里”
rope_kv_cache_plugin.cpp 负责“让 TensorRT 认识并调用这个 plugin”
rope_kv_cache_kernel.cu 负责“GPU 上实际算 RoPE 和写 KV Cache”
```

## 2. Python 包装函数和 C++ plugin 的关系

`QwenLayerBuilder.rope_kv_cache_update_plugin()` 是构建期函数。它不会自己计算 RoPE，也不会直接写显存；它做的是 TensorRT Network API 构图。

核心代码位置：`engine/qwen_layer_builder.py:418`

```python
creator = self.trt.get_plugin_registry().get_plugin_creator("RoPEKVCacheUpdatePlugin", "1", "")
```

这行代码从 TensorRT plugin registry 里找到 C++ 侧注册的 `RoPEKVCacheUpdatePluginCreator`。这个 creator 来自：

```cpp
REGISTER_TENSORRT_PLUGIN(RoPEKVCacheUpdatePluginCreator);
```

也就是说，Python 侧能创建 plugin 的前提是构建脚本已经加载了：

```text
build/plugins/libqwen_trt_plugins.so
```

如果没有加载这个动态库，`get_plugin_creator(...)` 会返回 `None`，Python 侧会报：

```text
RoPEKVCacheUpdatePlugin creator is not registered
```

## 3. Python 包装函数做了什么

`rope_kv_cache_update_plugin()` 的输入是 TensorRT `ITensor`，不是实际的 GPU 指针：

```python
def rope_kv_cache_update_plugin(
    self,
    q,
    k,
    v,
    k_cache,
    v_cache,
    name,
    past_len=None,
) -> tuple[Any, Any]:
```

它主要做四件事。

### 3.1 传 plugin field

Python 侧用 `PluginField` 把静态参数传给 C++ plugin：

```python
fields = [
    PluginField("q_heads", ...),
    PluginField("kv_heads", ...),
    PluginField("head_dim", ...),
    PluginField("max_seq_len", ...),
    PluginField("past_len", ...),
    PluginField("rope_theta", ...),
]
```

这些字段不是普通 runtime input，而是 plugin 的构建期属性，会进入 plugin 对象，并在 build engine 时序列化进 `.plan`。

其中：

- `q_heads`：Q head 数，Qwen2.5-1.5B 当前是 12。
- `kv_heads`：K/V head 数，当前是 2。
- `head_dim`：每个 head 的维度，当前是 128。
- `max_seq_len`：KV Cache 最大长度，当前是 1024。
- `past_len`：静态 fallback。prefill 通常是 0；decode 当前还会额外传 runtime `past_len` binding。
- `rope_theta`：Qwen RoPE 的 theta。

### 3.2 创建 C++ plugin 实例

```python
plugin = creator.create_plugin(
    f"{name}_rope_kv_cache_update",
    self.trt.PluginFieldCollection(fields),
)
```

这会进入 `plugins/rope_kv_cache_plugin.cpp` 的：

```cpp
RoPEKVCacheUpdatePluginCreator::createPlugin(...)
```

C++ creator 解析 field 后创建：

```cpp
new RoPEKVCacheUpdatePlugin(name, q_heads, kv_heads, head_dim, max_seq_len, past_len, rope_theta)
```

### 3.3 把 plugin layer 加入 TensorRT Network

```python
inputs = [q, k, v, k_cache, v_cache]
if past_len is not None:
    inputs.append(past_len)
layer = self.network.add_plugin_v2(inputs, plugin)
```

这里形成了 TensorRT 图中的一个 plugin layer。

输入含义：

```text
inputs[0] = q       shape [B, q_heads, S, head_dim]
inputs[1] = k       shape [B, kv_heads, S, head_dim]
inputs[2] = v       shape [B, kv_heads, S, head_dim]
inputs[3] = k_cache shape [kv_heads, max_seq_len, head_dim]
inputs[4] = v_cache shape [kv_heads, max_seq_len, head_dim]
inputs[5] = past_len shape [1]，decode 阶段才传
```

prefill 阶段没有 `past_len` input，plugin 使用静态 `past_len=0`。decode 阶段传入 runtime `past_len`，表示当前 token 要追加写到 cache 的哪个位置。

### 3.4 声明两个输出

```python
layer.set_output_type(0, self.trt.float16)
layer.set_output_type(1, self.trt.float16)
return layer.get_output(0), layer.get_output(1)
```

两个输出分别是：

```text
outputs[0] = q_rope
outputs[1] = k_rope
```

注意，`k_cache/v_cache` 的写入不是 TensorRT 显式 output，而是 plugin 对 input binding 指向的显存做 side effect 写入。

## 4. C++ plugin 做了什么

`plugins/rope_kv_cache_plugin.cpp` 是 TensorRT 真正认识的 plugin 类型。它不是 Python wrapper，而是会被序列化进 engine、运行时反序列化、并在 TensorRT 执行到该 layer 时被调用的 C++ 对象。

### 4.1 输出个数和 shape

当前 plugin 有两个输出：

```cpp
int32_t getNbOutputs() const noexcept override { return 2; }
```

输出 shape 由 `getOutputDimensions()` 决定：

```cpp
return outputIndex == 0 ? inputs[0] : inputs[1];
```

所以：

```text
output 0 shape = q shape = [B, q_heads, S, head_dim]
output 1 shape = k shape = [B, kv_heads, S, head_dim]
```

这正好服务 prefill full attention：prefill 仍需要 `q_rope/k_rope` 参与 `QK^T`。

### 4.2 dtype 和 format

`supportsFormatCombination()` 限定：

- Q/K/V/cache/output 都是 `FP16 + LINEAR`。
- 如果有第 6 个 input，即 runtime `past_len`，它是 `INT32 + LINEAR`。

因此这个 plugin 不是通用 dtype plugin，而是当前 Qwen AWQ W4A16 路径专用的 FP16 activation plugin。

### 4.3 workspace

当前：

```cpp
getWorkspaceSize(...) { return 0; }
```

旧设计会用 workspace 临时复制 Q/K，再做 RoPE 和 cache 写入；现在直接从输入读，直接写 `q_rope/k_rope` 输出和 KV Cache，减少了 device-to-device copy。

### 4.4 enqueue

TensorRT 执行 engine 时，走到这个 plugin layer，会调用：

```cpp
RoPEKVCacheUpdatePlugin::enqueue(...)
```

`enqueue()` 负责把 TensorRT 的 `inputs/outputs` 指针转成 CUDA kernel wrapper 参数：

```cpp
qwen_rope_kv_cache_update_fp16(
    inputs[0],    // q
    inputs[1],    // k
    inputs[2],    // v
    outputs[0],   // q_rope
    outputs[1],   // k_rope
    inputs[3],    // k_cache
    inputs[4],    // v_cache
    past_len_ptr,
    q_heads_,
    kv_heads_,
    seq_len,
    head_dim_,
    max_seq_len_,
    past_len_,
    rope_theta_,
    stream);
```

这里有两个关键点：

1. `seq_len` 来自 Q tensor 的 shape：`inputDesc[0].dims.d[2]`。prefill 时是 256，decode 时是 1。
2. `past_len_ptr` 在 prefill 时为 `nullptr`，在 decode 且 `seq_len == 1` 时来自第 6 个 input binding。

当前实现隐含一个工程约束：prefill 是多 token，所以不传 runtime `past_len`；decode 是单 token，所以必须由 network_builder 传入 `past_len` binding。当前工程正是这么构图的。

## 5. CUDA kernel 做了什么

真正计算在 `plugins/rope_kv_cache_kernel.cu`。

### 5.1 Qwen RoPE 的 half-pair 旋转

函数：

```cpp
apply_rope_half_pair(first, second, position, pair_idx, head_dim, rope_theta)
```

它按 Qwen2 的 `rotate_half` 语义做 first-half/second-half 配对，而不是相邻偶奇维配对：

```text
first  = x0 * cos - x1 * sin
second = x0 * sin + x1 * cos
```

位置 `position` 等于：

```text
past_len + token
```

所以：

- prefill：`past_len=0`，token 位置就是 prompt 内部位置 `0..S-1`。
- decode：`past_len=current_len`，当前 token 位置就是全局序列位置。

### 5.2 写 q_rope

Q 的总元素数：

```cpp
q_total = q_heads * seq_len * head_dim;
```

kernel 对 Q 的每个 head、token、dim 做 RoPE，并写到：

```cpp
q_out[base] = first;
q_out[base + half_dim] = second;
```

### 5.3 写 k_rope 和 k_cache

K 的总元素数：

```cpp
kv_total = kv_heads * seq_len * head_dim;
```

cache offset 计算：

```cpp
cache_offset = ((head * max_seq_len + (past_len + token)) * head_dim + dim);
```

这个 layout 对应每层 cache binding：

```text
[kv_heads, max_seq_len, head_dim]
```

RoPE 后的 K 会同时写到：

```cpp
k_out[base] = first;
k_out[base + half_dim] = second;
k_cache[cache_offset] = first;
k_cache[cache_offset + half_dim] = second;
```

也就是说，`k_out` 用于当前 engine 内部继续计算 attention，`k_cache` 用于后续 decode 读取历史。

### 5.4 写 v_cache

V 不需要 RoPE，直接写入：

```cpp
v_cache[cache_offset] = v[idx];
```

因此 prefill 阶段一次写入整段 prompt 的 V，decode 阶段每步追加写入当前 token 的 V。

## 6. prefill 如何实现存储 KV Cache

prefill 写 KV Cache 不是在 runtime 里逐层手写 CUDA kernel，而是在 prefill engine 内部通过每层的 `RoPEKVCacheUpdatePlugin` 完成。

### 6.1 network_builder 创建 cache binding

`engine/network_builder.py` 在 `mode in {"prefill", "decode"}` 时，为每一层创建：

```python
k_cache = network.add_input(
    f"layer{layer_idx}_k_cache",
    trt.float16,
    (num_key_value_heads, max_seq_len, head_dim),
)
v_cache = network.add_input(
    f"layer{layer_idx}_v_cache",
    trt.float16,
    (num_key_value_heads, max_seq_len, head_dim),
)
```

所以 prefill engine 的输入不只是 `input_ids`，还包括 28 层 K/V cache bindings。

### 6.2 network_builder 把每层 cache 传给 decoder_layer

prefill 构图时：

```python
elif mode == "prefill":
    k_cache, v_cache = cache_inputs[layer_idx]
    x = layers.decoder_layer(
        x,
        layer_idx,
        mode,
        debug_stage=stage,
        k_cache=k_cache,
        v_cache=v_cache,
    )
```

也就是说，第 `layer_idx` 层的 plugin 只拿该层自己的 cache binding。

### 6.3 decoder_layer 在 prefill 分支调用 plugin

`decoder_layer()` 中：

```python
elif mode == "prefill" and k_cache is not None and v_cache is not None:
    q, k = self.rope_kv_cache_update_plugin(q, k, v, k_cache, v_cache, f"layer{layer_idx}")
    attn = self.attention(q, k, v, mode, debug_stage=attn_debug)
```

这里发生了两件事：

1. `rope_kv_cache_update_plugin()` 输出 `q_rope/k_rope`，赋值回 `q, k`。
2. 同一个 plugin 在执行时把 `k_rope/v` 写入外部 cache。

随后 `self.attention(q, k, v, mode)` 对 prefill 仍然调用 `full_attention()`：

```python
if mode in {"fp16", "prefill"}:
    return self.full_attention(q, k, v, ...)
```

这很重要：prefill 并不是用 decode attention；它仍然在当前 prompt 内部做完整 causal attention。plugin 只是把 RoPE 和 KV cache 写入合并到一起。

### 6.4 runtime 绑定真实 GPU cache 指针

engine 构图阶段只有 tensor 名字。真正运行时，C++ runtime 分配 KV Cache 后，会把每层 binding 指向 `KVCacheManager` 的对应层 slice：

```cpp
bind_cache(prefill, cache, cfg.layers)
```

prefill 执行：

```cpp
prefill.execute(stream)
```

之后 runtime 做：

```cpp
cache.set_current_len(prefill_seq_len)
```

这表示 prompt 的 `0..prefill_seq_len-1` 位置已经有有效 K/V。后续 decode step 会把 `cache.current_len()` 作为 runtime `past_len` 输入。

## 7. decoder_layer 详细分析

`decoder_layer()` 是当前 Qwen block 的核心拼装函数。它把下面这个结构变成 TensorRT network：

```text
x
 |
 |-- RMSNorm
 |-- q_proj / k_proj / v_proj
 |-- attention
 |-- o_proj
 |-- residual add
 |-- RMSNorm
 |-- gate_proj / up_proj
 |-- SiLU * up
 |-- down_proj
 |-- residual add
 v
next x
```

### 7.1 函数参数

```python
def decoder_layer(
    self,
    x,
    layer_idx,
    mode,
    debug_stage=None,
    k_cache=None,
    v_cache=None,
    past_len=None,
)
```

参数含义：

- `x`：当前层输入 hidden state，shape 通常是 `[B, S, hidden]`。
- `layer_idx`：第几层 decoder，用于拼权重 key，例如 `model.layers.0.self_attn.q_proj`。
- `mode`：`fp16`、`prefill` 或 `decode`。
- `debug_stage`：构建 debug engine 时提前返回某个中间 tensor。
- `k_cache/v_cache`：当前层的外部 KV cache binding；prefill/decode 会传，fp16 baseline 不传。
- `past_len`：decode 的 runtime `past_len` input binding；prefill 不传。

### 7.2 attention 前 RMSNorm

```python
residual = x
norm = self.rmsnorm(x, f"{prefix}.input_layernorm.weight")
```

这里保存 residual，然后对 `x` 做 attention 前 RMSNorm。`rmsnorm()` 内部使用 TensorRT 原生层搭出平方、reduce mean、sqrt、reciprocal、乘权重，并在 reduction 路径上使用 FP32，降低 FP16 溢出风险。

如果 `debug_stage == "input_norm"`，函数直接返回 norm，用于中间层验证。

### 7.3 Q/K/V 投影

```python
q = self.linear(norm, "...q_proj", ...)
k = self.linear(norm, "...k_proj", ...)
v = self.linear(norm, "...v_proj", ...)
```

`self.linear()` 根据权重来源走不同路径：

- `weight_source="fp16"`：TensorRT `MatrixMultiply`。
- `weight_source="awq_plugin"`：`AWQLinearPlugin`。

在当前 AWQ prefill/decode engine 中，Q/K/V 投影都是 AWQ INT4 W4A16 plugin layer。

### 7.4 split_heads

```python
q = self.split_heads(q, num_attention_heads, ...)
k = self.split_heads(k, num_key_value_heads, ...)
v = self.split_heads(v, num_key_value_heads, ...)
```

从 Linear 输出的 `[B, S, hidden]` 变为 attention 使用的：

```text
q: [B, q_heads, S, head_dim]
k: [B, kv_heads, S, head_dim]
v: [B, kv_heads, S, head_dim]
```

Qwen2.5-1.5B 是 GQA，`q_heads > kv_heads`。当前配置中 Q head 是 12，KV head 是 2。

### 7.5 decode 分支

```python
if mode == "decode":
    attn = self.kv_cache_attention(q, k, v, k_cache, v_cache, ..., past_len=past_len)
```

decode 必须有 `k_cache/v_cache`，否则直接报错。

`kv_cache_attention()` 内部先调用 `rope_kv_cache_update_plugin()`：

```python
q_rope, _ = self.rope_kv_cache_update_plugin(...)
```

这里忽略 `k_rope` 输出，因为 decode attention 不需要当前 step 的 K tensor 作为普通 TensorRT tensor 继续参与 full attention；它会从 cache 中读取 `0..past_len` 的 K/V。随后创建 `DecodeAttentionPlugin`：

```python
inputs = [q_rope, k_cache, v_cache]
if past_len is not None:
    inputs.append(past_len)
```

因此 decode 路径是：

```text
Q/K/V -> RoPEKVCacheUpdatePlugin 写 cache[past_len]
q_rope + cache -> DecodeAttentionPlugin
```

### 7.6 prefill 分支

```python
elif mode == "prefill" and k_cache is not None and v_cache is not None:
    q, k = self.rope_kv_cache_update_plugin(q, k, v, k_cache, v_cache, ...)
    attn = self.attention(q, k, v, mode, ...)
```

这是当前 prompt KV Cache 写入的关键代码。

prefill 和 decode 的不同点：

- prefill 的 `seq_len=256`，一次处理整段 prompt。
- prefill 不传 runtime `past_len`，plugin 使用静态 `past_len=0`。
- plugin 输出的 `q_rope/k_rope` 会继续进入 `full_attention()`。
- plugin 同时把每层 prompt K/V 写进外部 cache。

所以 prefill 路径是：

```text
Q/K/V -> RoPEKVCacheUpdatePlugin
        |-- 输出 q_rope/k_rope -> full_attention(q_rope, k_rope, v)
        |-- side effect 写 k_cache/v_cache
```

这样避免了“prefill 只算 logits，不保存 prompt 记忆”的问题。

### 7.7 fp16 baseline / fallback 分支

```python
else:
    q = self.apply_rope(q, ...)
    k = self.apply_rope(k, ...)
    attn = self.attention(q, k, v, mode, ...)
```

这个分支用于：

- `mode="fp16"` 的 PC baseline。
- 没有传入 cache binding 的 prefill fallback。

它用 TensorRT 原生层实现 RoPE：预先构造 rotary matrix，然后 `MatrixMultiply`。这个路径不会写 KV Cache。

### 7.8 attention 后 debug 返回

```python
if debug_stage == "q_rope": return q
if debug_stage == "k_rope": return k
if debug_stage == "v_heads": return v
if debug_stage in {"attention", ...}: return attn
```

这些分支用于构建中间输出 engine，验证 RoPE、attention score、attention probs、attention context 等中间结果。

### 7.9 o_proj 与第一个 residual

```python
attn = self.linear(attn, "...o_proj", ...)
x = self.elementwise(residual, attn, SUM, ...)
x = self.cast(x, self.trt.float16, ...)
```

attention 输出经过 `o_proj`，再和进入 attention block 前保存的 `residual` 相加，得到 attention block 输出。

当前 AWQ engine 中，`o_proj` 也是 `AWQLinearPlugin`。

### 7.10 MLP block

```python
residual = x
norm = self.rmsnorm(x, post_attention_layernorm)
gate = self.linear(norm, gate_proj)
up = self.linear(norm, up_proj)
gate_act = self.silu(gate)
hidden = gate_act * up
down = self.linear(hidden, down_proj)
x = residual + down
```

这对应 Qwen 的 SwiGLU MLP：

```text
MLP(x) = down_proj(SiLU(gate_proj(norm(x))) * up_proj(norm(x)))
```

最后再做第二个 residual add，并 cast 回 FP16，作为下一层 decoder 的输入。

## 8. prefill 和 decode 在同一个 plugin 上的差异

| 项目 | Prefill | Decode |
|---|---|---|
| `seq_len` | 256 | 1 |
| `past_len` 来源 | 静态 field，通常 0 | runtime input binding |
| plugin 输出 | `q_rope/k_rope` 都继续用于 full attention | 只用 `q_rope` 进入 DecodeAttentionPlugin |
| cache 写入 | 写入 prompt 的所有 token K/V | 追加当前 token K/V |
| attention 算法 | TensorRT full causal attention | DecodeAttentionPlugin 读取 cache |

这就是为什么同一个 `RoPEKVCacheUpdatePlugin` 可以同时服务 prefill 和 decode：它只负责 RoPE 和 cache 写入；真正的 attention 算法由后面的路径决定。

## 9. 需要特别注意的实现约束

1. prefill 必须传入 `k_cache/v_cache`，否则会落回 `apply_rope()` 分支，不会写 prompt KV Cache。
2. decode 必须传入 `past_len`，当前 runtime 每步把 `cache.current_len()` 拷入这个 binding。
3. `k_cache/v_cache` 在 TensorRT 语义上是 input tensor，但 plugin 会把它当成可写 buffer。runtime 必须绑定可写 GPU memory。
4. 当前 C++ plugin 的 `enqueue()` 对单 token 且无 runtime `past_len` 的情况没有作为主要路径设计；当前工程 decode 总是传 `past_len`，prefill 当前是多 token。
5. `RoPEKVCacheUpdatePlugin` 不负责采样、不负责 logits、不负责 tokenizer；它只是 decoder layer attention 前的一段 RoPE + cache 写入算子。

## 10. 一句话串起来

当前工程中，prefill 存储 KV Cache 的关键链路是：

```text
network_builder.py
  创建每层 layer*_k_cache/layer*_v_cache input
  |
  v
qwen_layer_builder.decoder_layer(mode="prefill")
  q/k/v projection + split heads
  |
  v
qwen_layer_builder.rope_kv_cache_update_plugin()
  在 TensorRT network 中加入 RoPEKVCacheUpdatePlugin layer
  |
  v
plugins/rope_kv_cache_plugin.cpp
  TensorRT runtime 调用 enqueue()
  |
  v
plugins/rope_kv_cache_kernel.cu
  计算 q_rope/k_rope，并写 k_cache/v_cache
  |
  v
prefill full_attention(q_rope, k_rope, v)
  输出 logits_last，同时 prompt KV Cache 已经保存在 runtime 绑定的 cache buffer 中
```
