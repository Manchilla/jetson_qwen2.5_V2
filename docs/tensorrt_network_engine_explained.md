# TensorRT Network、Plugin 与 Engine 构建说明

本文结合当前工程说明 Qwen TensorRT engine 是如何构建出来的，以及 `network_builder.py`、`qwen_layer_builder.py`、plugin、engine 之间怎样配合。重点回答几个容易混淆的问题：

- TensorRT Network 是什么？它由哪些层组成？
- `network_builder.py` 和 `qwen_layer_builder.py` 各自负责什么？
- plugin 和 engine 是什么关系？
- `AWQLinearPlugin` 这类算子是在 engine 里吗？
- prefill engine 和 decode engine 里面分别有什么？
- AWQ INT4 权重是否被写进 engine？

## 1. 总体构建流程

当前工程不是把整个 Hugging Face 模型直接交给 TensorRT 自动转换，而是用 TensorRT Python API 手动搭建 network，然后调用 TensorRT builder 序列化成 `.plan` engine。

整体流程如下：

```text
configs/model_config.json
configs/build_config.json
models/awq_qwen2.5_1.5b
        |
        v
engine/build_prefill_engine.py 或 engine/build_decode_engine.py
        |
        v
engine/network_builder.py
        |
        v
engine/qwen_layer_builder.py
        |
        v
TensorRT INetworkDefinition
        |
        v
builder.build_serialized_network(network, config)
        |
        v
plans/qwen2_5_1_5b_awq_prefill.plan
plans/qwen2_5_1_5b_awq_decode.plan
```

构建时会先加载 plugin 动态库：

```text
build/plugins/libqwen_trt_plugins.so
```

这个动态库注册了当前工程的自定义 TensorRT plugin，例如：

- `AWQLinearPlugin`
- `RoPEKVCacheUpdatePlugin`
- `DecodeAttentionPlugin`

如果 `weight_source="awq_plugin"`，构建脚本必须先调用 `load_plugin_library()`，否则 TensorRT plugin registry 找不到 `AWQLinearPlugin` 的 creator，network 就无法创建对应 plugin layer。

## 2. TensorRT Network 是什么

TensorRT Network 可以理解为“尚未编译的计算图”。它由输入 tensor、常量权重、TensorRT 原生层和 plugin 层组成。

在本项目中，`network` 是这样创建的：

```python
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
config = builder.create_builder_config()
```

随后 `build_network()` 不断调用类似下面的 TensorRT API 往 network 里加层：

- `network.add_input`
- `network.add_constant`
- `network.add_gather`
- `network.add_shuffle`
- `network.add_elementwise`
- `network.add_reduce`
- `network.add_unary`
- `network.add_matrix_multiply`
- `network.add_einsum`
- `network.add_softmax`
- `network.add_concatenation`
- `network.add_plugin_v2`
- `network.mark_output`

构建完成后，network 还不是可直接运行的 engine。TensorRT builder 会对这个 network 做 tactic 选择、层融合、内存规划、plugin 序列化、权重打包，然后生成 `.plan`。

## 3. `network_builder.py` 负责什么

`engine/network_builder.py` 是最高层的 network 组织器。它决定：

- 构建模式是 `fp16`、`prefill` 还是 `decode`
- 使用哪种权重来源：`fp16`、`awq_dequant`、`awq_plugin`
- batch、seq_len、hidden_size、head 数、层数等模型维度
- network 的输入有哪些
- 每一层 decoder 如何串起来
- 最终输出是 hidden state 还是 `logits_last`
- TensorRT builder config 使用哪些 flag 和 workspace limit
- 生成 `.plan.json` metadata

当前 AWQ prefill engine 的 metadata 是：

```json
{
  "mode": "prefill",
  "engine_kind": "qwen_prefill_awq_plugin",
  "weight_source": "awq_plugin",
  "weight_quantization": "awq_int4_w4a16_plugin",
  "activation_dtype": "fp16",
  "prefill_cache_strategy": "rope_kv_cache_update_plugin_writes_prompt_kv_cache",
  "uses_kv_cache_bindings": true,
  "seq_len": 256,
  "batch_size": 1,
  "num_layers": 28,
  "inputs": ["input_ids", "layer0_k_cache", "layer0_v_cache", "..."],
  "outputs": ["logits_last"]
}
```

当前 AWQ decode engine 的 metadata 是：

```json
{
  "mode": "decode",
  "engine_kind": "qwen_decode_awq_plugin",
  "weight_source": "awq_plugin",
  "weight_quantization": "awq_int4_w4a16_plugin",
  "activation_dtype": "fp16",
  "decode_strategy": "runtime_past_len_rope_kv_cache_update_plugin_plus_decode_attention_plugin",
  "decode_past_len": 255,
  "uses_runtime_past_len": true,
  "uses_kv_cache_bindings": true,
  "seq_len": 1,
  "context_tokens": 256,
  "batch_size": 1,
  "num_layers": 28,
  "inputs": ["input_ids", "past_len", "layer0_k_cache", "layer0_v_cache", "..."],
  "outputs": ["logits_last"]
}
```

注意：`.plan.json` 只是工程自己写出的说明文件，方便 benchmark 和验收读取配置。真正的 TensorRT engine 是 `.plan` 文件。

## 4. `qwen_layer_builder.py` 负责什么

`engine/qwen_layer_builder.py` 是逐层搭建 Qwen decoder 的组件库。`network_builder.py` 负责“搭整体”，`qwen_layer_builder.py` 负责“每个模块怎么拼”。

它提供了这些基础封装：

- `constant()`：把 numpy 权重变成 TensorRT constant layer。
- `shuffle()`：reshape 或转置 tensor。
- `permute()`：添加 transpose。
- `elementwise()`：残差加法、乘法等。
- `unary()`：sqrt、reciprocal 等。
- `cast()`：FP32/FP16 转换。
- `rmsnorm()`：搭 RMSNorm 子图。
- `linear()`：根据权重模式选择 FP16 matmul 或 AWQ plugin。
- `split_heads()` / `merge_heads()`：attention head 拆分与合并。
- `apply_rope()`：FP16 baseline 或无 cache binding 路径里的 RoPE。
- `rope_kv_cache_update_plugin()`：prefill/decode 共用的 RoPE + KV cache 写入 plugin 封装，返回 `q_rope/k_rope`。
- `full_attention()`：prefill 路径的 causal attention。
- `kv_cache_attention()`：decode 路径的 KV cache attention。
- `decoder_layer()`：拼出完整 Qwen decoder layer。
- `final_logits()`：输出最终 logits。

## 5. 一个 decoder layer 由哪些层组成

每一层 decoder 的主干结构大致是：

```text
x
 |
 |-- RMSNorm
 |
 |-- q_proj / k_proj / v_proj
 |
 |-- attention
 |
 |-- o_proj
 |
 |-- residual add
 |
 |-- RMSNorm
 |
 |-- gate_proj / up_proj
 |
 |-- SiLU + elementwise multiply
 |
 |-- down_proj
 |
 |-- residual add
 v
next x
```

### 5.1 decoder layer 结构到工程代码的逐项映射

这张结构图在工程里主要由 `engine/qwen_layer_builder.py` 的 `QwenLayerBuilder.decoder_layer()` 拼出来，外层由 `engine/network_builder.py` 的 `build_network()` 循环调用：

```python
for layer_idx in range(build_layers):
    x = layers.decoder_layer(...)
```

也就是说，每一层的 `next x` 会回到 `network_builder.py` 的循环变量 `x`，作为下一层 decoder 的输入。全部 decoder 层结束后，再进入 `QwenLayerBuilder.final_logits()`，做最终 RMSNorm、取最后一个 token hidden state，并用 tied embedding 计算 `logits_last`。

| 结构节点 | 工程中的主要位置 | TensorRT 层或 plugin | 说明 |
| --- | --- | --- | --- |
| `x` | `engine/network_builder.py::build_network()` | `network.add_gather` + `Shuffle` | `input_ids` 先从 embedding constant 中 gather 出 `[B, S, H]`，再 reshape/命名为 `embedding_out`，作为第 0 层 decoder 的 `x`。后续每层返回的 `x` 会继续传给下一层。 |
| 第一处 `RMSNorm` | `engine/qwen_layer_builder.py::decoder_layer()` 调用 `self.rmsnorm(x, "...input_layernorm.weight")` | Cast、ElementWise、Reduce、Unary、Constant | `rmsnorm()` 内部把残差流提升到 FP32 做平方、均值、加 eps、sqrt、reciprocal，再乘 RMSNorm 权重，最后 cast 回 FP16。这里对应 attention 前的 `input_layernorm`。 |
| `q_proj / k_proj / v_proj` | `decoder_layer()` 调用 `self.linear(norm, "...q_proj/k_proj/v_proj", ...)` | `AWQLinearPlugin` 或 TensorRT `MatrixMultiply` | 当 `weight_source="awq_plugin"` 时，`linear()` 会进入 `awq_linear_plugin()`，通过 `network.add_plugin_v2([x], plugin)` 把 Q/K/V 投影作为 AWQ INT4 权重、FP16 activation 的插件层放进 network。非 plugin 路径则是 FP16/dequant 权重 constant 加 `MatrixMultiply`。 |
| head 拆分 | `decoder_layer()` 调用 `split_heads()` | `Shuffle` + `Transpose` | Q 被 reshape 为 `[B, num_attention_heads, S, head_dim]`，K/V 被 reshape 为 `[B, num_key_value_heads, S, head_dim]`。Qwen2.5 是 GQA，Q head 数通常大于 KV head 数。 |
| `attention` prefill 路径 | `decoder_layer()` 的 prefill 分支：`rope_kv_cache_update_plugin(q/k/v/cache)` 后调用 `attention()` -> `full_attention()` | `RoPEKVCacheUpdatePlugin` + `Einsum`、causal mask、`Softmax`、`Einsum` | prefill engine 一次处理完整 prompt，`seq_len=256`。`RoPEKVCacheUpdatePlugin` 输出 `q_rope/k_rope`，同时把 prompt K/V 写入外部 KV cache；full attention 继续用 TensorRT 原生层计算 prompt 内部 causal attention。 |
| `attention` decode 路径 | `decoder_layer()` 的 decode 分支调用 `kv_cache_attention()` | `RoPEKVCacheUpdatePlugin` + `DecodeAttentionPlugin` | decode engine 固定 `seq_len=1`。`RoPEKVCacheUpdatePlugin` 根据 runtime `past_len` 对当前 token Q/K 做 RoPE，并把 K/V 追加写入外部 KV cache；`DecodeAttentionPlugin` 读取 `k_cache/v_cache`，完成单 token query 对历史上下文的 attention。 |
| `o_proj` | `decoder_layer()` 调用 `self.linear(attn, "...o_proj", ...)` | `AWQLinearPlugin` 或 `MatrixMultiply` | attention 输出先 `merge_heads()` 回 `[B, S, H]`，再经过 `self_attn.o_proj`。AWQ plugin 模式下，`o_proj` 也在 engine 中是一个 `AWQLinearPlugin` 层。 |
| 第一处 `residual add` | `decoder_layer()` 中 `self.elementwise(residual, attn, SUM, ...)` | TensorRT `ElementWise SUM` + Cast | 对应 attention block 的残差连接：`x = residual + o_proj(attention)`，随后 cast 到 FP16，作为 MLP 前的输入。 |
| 第二处 `RMSNorm` | `decoder_layer()` 调用 `self.rmsnorm(x, "...post_attention_layernorm.weight")` | Cast、ElementWise、Reduce、Unary、Constant | 对应 MLP 前的 `post_attention_layernorm`，实现方式与第一处 RMSNorm 相同，只是权重 key 不同。 |
| `gate_proj / up_proj` | `decoder_layer()` 调用 `self.linear(norm, "...gate_proj/up_proj", ...)` | `AWQLinearPlugin` 或 `MatrixMultiply` | Qwen MLP 使用 SwiGLU 结构，`gate_proj` 和 `up_proj` 是两条并行 Linear。AWQ plugin 模式下，这两条投影都会作为 `AWQLinearPlugin` 层进入 engine。 |
| `SiLU + elementwise multiply` | `decoder_layer()` 调用 `self.silu(gate)`，再 `self.elementwise(gate_act, up, PROD, ...)` | `Activation SIGMOID` + `ElementWise PROD` | `silu()` 按 `x * sigmoid(x)` 搭子图：先对 gate 做 sigmoid，再与 gate 原值相乘得到 SiLU；随后再与 `up_proj` 输出逐元素相乘，形成 SwiGLU hidden。 |
| `down_proj` | `decoder_layer()` 调用 `self.linear(hidden, "...down_proj", ...)` | `AWQLinearPlugin` 或 `MatrixMultiply` | MLP hidden 被投回 hidden size。AWQ plugin 模式下，`down_proj` 也是 engine 中的 `AWQLinearPlugin` 层。 |
| 第二处 `residual add` | `decoder_layer()` 中 `self.elementwise(residual, down, SUM, ...)` | TensorRT `ElementWise SUM` + Cast | 对应 MLP block 的残差连接：`x = residual + down_proj(...)`，返回值就是结构图里的 `next x`。 |

把 `decoder_layer()` 简化成伪代码就是：

```python
residual = x
norm = rmsnorm(x, input_layernorm)
q, k, v = linear(norm, q_proj), linear(norm, k_proj), linear(norm, v_proj)
q, k, v = split_heads(q), split_heads(k), split_heads(v)
if mode == "prefill":
    q, k = rope_kv_cache_update_plugin(q, k, v, k_cache, v_cache)
    attn = full_attention(q, k, v)
elif mode == "decode":
    attn = decode_kv_cache_attention(q, k, v, k_cache, v_cache, past_len)
else:
    attn = prefill_full_attention(apply_rope(q), apply_rope(k), v)
attn = linear(attn, o_proj)
x = residual + attn

residual = x
norm = rmsnorm(x, post_attention_layernorm)
gate = linear(norm, gate_proj)
up = linear(norm, up_proj)
hidden = silu(gate) * up
down = linear(hidden, down_proj)
x = residual + down
return x
```

需要特别区分的是，`AWQLinearPlugin` 出现在所有 Linear 投影位置，包括 Q/K/V/O 和 MLP 的 gate/up/down；`RoPEKVCacheUpdatePlugin` 同时出现在 prefill 和 decode engine 中；`DecodeAttentionPlugin` 只出现在 decode engine 的 attention 路径中。prefill engine 的 attention 主体仍主要由 TensorRT 原生层组成，但 RoPE 与 prompt KV cache 写入由 plugin 完成。

其中 Linear 投影包括：

- `self_attn.q_proj`
- `self_attn.k_proj`
- `self_attn.v_proj`
- `self_attn.o_proj`
- `mlp.gate_proj`
- `mlp.up_proj`
- `mlp.down_proj`

在 `weight_source="awq_plugin"` 时，这些 Linear 都会通过 `AWQLinearPlugin` 放进 TensorRT network。

## 6. prefill engine 里的 network 结构

prefill engine 用于一次处理完整 prompt。本项目验收里固定为：

```text
batch_size = 1
seq_len = 256
context_tokens = 256
```

prefill engine 的输入包括：

```text
input_ids: int32 [1, 256]
layer0_k_cache: fp16 [num_kv_heads, max_seq_len, head_dim]
layer0_v_cache: fp16 [num_kv_heads, max_seq_len, head_dim]
...
layer27_k_cache
layer27_v_cache
```

输出是：

```text
logits_last
```

prefill attention 走 `full_attention()`，主要由 TensorRT 原生层组成：

- Q/K/V Linear：AWQLinearPlugin
- split heads：Shuffle/Transpose
- RoPE + prompt KV cache 写入：RoPEKVCacheUpdatePlugin
- repeat_kv：Slice + Concatenation
- QK score：Einsum
- causal mask：Constant + ElementWise SUM
- softmax：Softmax
- context：Einsum
- output projection：AWQLinearPlugin

所以 prefill engine 中包含：

- `AWQLinearPlugin`
- `RoPEKVCacheUpdatePlugin`

但没有 decode 专用的：

- `DecodeAttentionPlugin`

prefill engine 需要外部 KV cache binding，因为 runtime 希望 prefill 处理 prompt 的同时，把每层 prompt K/V 写入后续 decode 会读取的同一套 cache。它仍然一次性处理完整上下文，attention 主体仍在 engine 内部用 full attention 计算。

## 7. decode engine 里的 network 结构

decode engine 用于每次生成 1 个 token。本项目验收里固定为：

```text
batch_size = 1
seq_len = 1
decode_past_len = 255
context_tokens = 256
```

decode engine 的输入包括：

```text
input_ids: int32 [1, 1]
past_len: int32 [1]
layer0_k_cache: fp16 [num_kv_heads, max_seq_len, head_dim]
layer0_v_cache: fp16 [num_kv_heads, max_seq_len, head_dim]
...
layer27_k_cache
layer27_v_cache
```

也就是说，decode engine 有 58 个输入：

- 1 个 `input_ids`
- 1 个 `past_len`
- 28 层 K cache
- 28 层 V cache

输出仍然是：

```text
logits_last
```

decode attention 不再用 full causal attention，而是走 KV cache 插件路径：

```text
q_proj/k_proj/v_proj
    |
    v
split_heads
    |
    v
RoPEKVCacheUpdatePlugin
    |
    v
DecodeAttentionPlugin
    |
    v
merge_heads
    |
    v
o_proj
```

其中：

- `RoPEKVCacheUpdatePlugin` 对当前 token 的 Q/K 做 RoPE，把当前 token 的 K/V 写入对应 layer 的 cache binding，并输出旋转后的 Q。
- `DecodeAttentionPlugin` 从 Q、K cache、V cache 和 runtime `past_len` 中计算单 token attention output。
- 之后再 merge heads 并进入 `o_proj`。

所以 decode engine 中同时包含：

- `AWQLinearPlugin`
- `RoPEKVCacheUpdatePlugin`
- `DecodeAttentionPlugin`

## 8. Plugin 和 TensorRT Engine 是什么关系

TensorRT plugin 分两部分理解：

1. 构建期的 plugin object。
2. 运行期的 plugin implementation。

构建期：

- Python 代码通过 TensorRT plugin registry 找到 plugin creator。
- 通过 `PluginFieldCollection` 把参数和权重传给 creator。
- 调用 `network.add_plugin_v2([...], plugin)` 把 plugin layer 插进 network。

例如 `AWQLinearPlugin`：

```python
creator = trt.get_plugin_registry().get_plugin_creator("AWQLinearPlugin", "1", "")
plugin = creator.create_plugin(name, trt.PluginFieldCollection(plugin_fields))
layer = network.add_plugin_v2([x], plugin)
```

运行期：

- TensorRT engine 反序列化 `.plan` 时，需要能找到同名同版本 plugin。
- 因此 benchmark/runtime 前也要加载 `build/plugins/libqwen_trt_plugins.so`。
- TensorRT 执行到 plugin layer 时，会调用 plugin 的 `enqueue()`。
- `enqueue()` 再调用项目里的 CUDA kernel。

所以可以这样理解：

```text
.plan engine 里保存了 plugin layer 的位置、类型、版本、序列化参数和权重数据。
真正的 C++/CUDA 执行代码在 libqwen_trt_plugins.so 里。
```

如果没有加载 plugin 动态库，TensorRT 不知道如何反序列化和执行 `AWQLinearPlugin`、`RoPEKVCacheUpdatePlugin`、`DecodeAttentionPlugin`。

## 9. AWQLinearPlugin 算子是在 engine 里吗

答案要分层说：

是的，`AWQLinearPlugin` 作为 TensorRT plugin layer 存在于 engine 的计算图里。`.plan` 中会保存：

- 这个 layer 在 network 中的位置。
- plugin name：`AWQLinearPlugin`
- plugin version：`1`
- plugin namespace。
- 序列化后的 plugin 字段。
- plugin 的输入输出 tensor 信息。

但 `.plan` 里不包含 C++/CUDA 函数机器码本身。真正的 kernel 和 plugin class 实现在：

```text
build/plugins/libqwen_trt_plugins.so
```

因此 runtime 需要：

```text
load_plugin_library(build/plugins/libqwen_trt_plugins.so)
```

之后 TensorRT 才能把 `.plan` 中的 plugin layer 绑定到当前进程里的 C++ plugin implementation。

## 10. AWQLinearPlugin 在 prefill engine 还是 decode engine

当前 `weight_source="awq_plugin"` 时，prefill engine 和 decode engine 都有 `AWQLinearPlugin`。

原因是两种 engine 都要执行 Qwen decoder layer，decoder layer 里大量 Linear 都由 AWQ INT4 权重实现：

- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj
- lm_head

不同点在于：

- prefill engine 的 AWQLinearPlugin 输入通常是 `[1, 256, hidden]`，plugin `enqueue()` 中算出的 `rows=256`。
- decode engine 的 AWQLinearPlugin 输入通常是 `[1, 1, hidden]`，plugin `enqueue()` 中算出的 `rows=1`。

这就是阶段 13 中 `rows == 1` decode GEMV 优化只影响 decode 路径的原因。prefill 仍走 general AWQ kernel。

## 11. RoPEKVCacheUpdatePlugin 和 DecodeAttentionPlugin 在哪个 engine

`RoPEKVCacheUpdatePlugin` 同时出现在 prefill engine 和 decode engine 中；`DecodeAttentionPlugin` 只在 decode engine 中出现。

prefill engine 需要 KV cache 输入，但不使用 decode attention。它在 `[seq_len, seq_len]` 范围内做 full causal attention，同时用 `RoPEKVCacheUpdatePlugin` 把 prompt K/V 写入外部 cache。

decode engine 则必须使用已有 KV cache：

- 当前 token 的 K/V 要写进 cache。
- 当前 token 的 Q 要和历史 K cache 做 attention。
- attention output 要从 V cache 加权求和。

因此 decode engine 使用：

```text
RoPEKVCacheUpdatePlugin
DecodeAttentionPlugin
```

prefill metadata 中对应：

```json
"prefill_cache_strategy": "rope_kv_cache_update_plugin_writes_prompt_kv_cache"
```

decode metadata 中对应：

```json
"decode_strategy": "runtime_past_len_rope_kv_cache_update_plugin_plus_decode_attention_plugin"
```

## 12. AWQ INT4 权重是在 engine 里吗

当前 `weight_source="awq_plugin"` 的答案是：是的，AWQ INT4 权重会被序列化进 `.plan` engine 的 plugin 数据中。

具体过程是：

1. `AWQPluginWeightLoader` 从 AWQ 模型目录读取 qweight、qzeros、scales。
2. `QwenLayerBuilder.awq_linear_plugin()` 把这些数组放进 `PluginField`。
3. `AWQLinearPluginCreator::createPlugin()` 在 C++ 侧接收这些 field。
4. `AWQLinearPlugin` 将 qweight/qzeros/scales 保存到 host vector。
5. TensorRT build engine 时调用 plugin `serialize()`。
6. `.plan` 中保存这些序列化后的权重数据。
7. runtime 反序列化 engine 时，plugin 从 `.plan` 中恢复 qweight/qzeros/scales。
8. plugin 第一次执行时 `ensureDevice()` 把 host weight 拷到 GPU device memory。

所以 `.plan` 文件会包含 AWQ INT4 权重数据。这也是 decode plan 和 prefill plan 都在 1.5GB 左右的主要原因之一。

但要注意：

- `.plan` 中保存的是权重数据和 plugin 序列化状态。
- `.plan` 不保存 plugin 的 C++/CUDA 执行代码。
- 执行代码仍来自 `libqwen_trt_plugins.so`。

## 13. engine 里面到底有什么

TensorRT `.plan` 是一个序列化 engine，通常可以理解为包含：

- network 计算图经过 TensorRT 优化后的执行计划。
- 每个 tensor 的 shape、dtype、format、binding 信息。
- 常量权重，例如 embedding、RMSNorm weight、RoPE matrix、mask、FP16/FP32 constants。
- plugin layer 的类型、版本和序列化数据。
- AWQLinearPlugin 序列化进去的 qweight/qzeros/scales。
- TensorRT 选择的 tactic 和内存规划信息。
- engine 运行所需的 persistent memory 和 scratch/workspace 规划。

在当前工程中，prefill engine 和 decode engine 都是独立 `.plan` 文件：

```text
plans/qwen2_5_1_5b_awq_prefill.plan
plans/qwen2_5_1_5b_awq_decode.plan
```

它们不是同一个 engine 的两个 profile，而是两个独立构建的 engine：

- prefill engine 固定 `seq_len=256`。
- decode engine 固定 `seq_len=1`，并通过 runtime `past_len` binding 表示当前历史长度。

## 14. prefill engine 与 decode engine 的主要差异

| 项目 | Prefill Engine | Decode Engine |
|---|---|---|
| mode | `prefill` | `decode` |
| input_ids shape | `[1, 256]` | `[1, 1]` |
| runtime past_len input | 无 | `past_len: [1]` |
| KV cache input | 28 层 K/V cache，共 56 个 cache binding | 28 层 K/V cache，共 56 个 cache binding |
| attention | full causal attention | KV cache decode attention |
| AWQLinearPlugin | 有 | 有 |
| RoPEKVCacheUpdatePlugin | 有，用于 RoPE 和写 prompt KV cache | 有，用于 RoPE 和追加当前 token KV cache |
| DecodeAttentionPlugin | 无 | 有 |
| context_tokens | 256 | 255 past + 1 current = 256 |
| 输出 | `logits_last` | `logits_last` |

## 15. qwen_layer_builder、plugin、engine 的协作关系

可以用下面的链路理解：

```text
qwen_layer_builder.py
    |
    | 选择要加 TensorRT 原生层还是 plugin layer
    v
TensorRT Network
    |
    | builder 编译、优化、序列化
    v
.plan Engine
    |
    | runtime 反序列化，需要加载 plugin .so
    v
ExecutionContext
    |
    | execute_async_v3
    v
TensorRT 原生 kernel + plugin enqueue()
    |
    v
项目自定义 CUDA kernel
```

更具体地说：

- `qwen_layer_builder.py` 决定“这一段模型结构怎么表示成 TensorRT layer”。
- `plugin/*.cpp` 决定“TensorRT 如何识别、序列化、反序列化和调用自定义层”。
- `plugin/*.cu` 决定“自定义层在 GPU 上具体怎么算”。
- `build_prefill_engine.py` 和 `build_decode_engine.py` 决定“构建哪个 engine，固定什么 shape，输出到哪个 plan”。
- `.plan` 是编译后的 engine，benchmark/runtime 只加载 `.plan` 和 plugin `.so` 执行。

## 16. 一次 decode runtime 的执行视角

runtime 中 decode 运行大致如下：

```text
1. 加载 libqwen_trt_plugins.so
2. 反序列化 qwen2_5_1_5b_awq_decode.plan
3. 创建 execution context
4. 分配 input_ids、past_len、56 个 KV cache tensor、output tensor
5. set_tensor_address 绑定所有 input/output
6. execute_async_v3(stream)
7. TensorRT 顺序执行 engine 中的原生层和 plugin 层
8. 输出 logits_last
```

其中 plugin 层执行时：

- `AWQLinearPlugin::enqueue()` 调用 AWQ INT4 W4A16 CUDA kernel。
- `RoPEKVCacheUpdatePlugin::enqueue()` 调用 RoPE + KV cache update CUDA kernel。
- `DecodeAttentionPlugin::enqueue()` 调用 decode attention CUDA kernel。

## 17. 常见误区

### 误区 1：plugin 算子代码被打包进 `.plan`

不准确。`.plan` 保存 plugin layer 和 plugin 序列化数据，但真正执行代码在 `.so` 中。runtime 必须加载 plugin 动态库。

### 误区 2：AWQ INT4 权重还在外部模型目录中运行时读取

当前 engine 运行时不再从 AWQ 模型目录读取每层 qweight。构建 engine 时 qweight/qzeros/scales 已经通过 plugin serialization 写进 `.plan`。runtime 反序列化 `.plan` 后恢复这些权重。

### 误区 3：prefill engine 和 decode engine 是同一个 engine

不是。当前项目构建了两个独立 plan：

- `qwen2_5_1_5b_awq_prefill.plan`
- `qwen2_5_1_5b_awq_decode.plan`

二者输入、attention 路径和 plugin 组成都不同。

### 误区 4：AWQLinearPlugin 只在 decode engine 中

不是。只要 `weight_source="awq_plugin"`，prefill 和 decode 都会使用 AWQLinearPlugin。区别是 decode 的 `rows=1` 会走阶段 13 优化后的 packed-8 GEMV 路径。

### 误区 5：KV cache 是 engine 内部自动保存的状态

当前 prefill/decode engine 都把 KV cache 设计成显式 input binding。也就是说，K/V cache tensor 由 benchmark/runtime 分配并绑定给 engine。plugin 会在这些 binding 指向的 GPU memory 上更新 cache。engine 自身不拥有跨 enqueue 的 KV cache 状态。

## 18. 和阶段 13 优化的关系

阶段 13 的核心优化发生在 plugin CUDA kernel 和 benchmark runtime 上，而不是大幅改变 TensorRT network 拓扑：

- opt2 优化 `AWQLinearPlugin` 的 decode `rows == 1` kernel，改变 plugin 内部 CUDA block 映射。
- opt5 优化 `RoPEKVCacheUpdatePlugin` 的数据路径，删除 device-to-device memcpy。
- opt6 优化 benchmark runtime 的 stream 和同步方式。
- opt7/opt8 验证 buffer 复用和固定 decode shape。

因此，从 TensorRT engine 的角度看，主要结构仍是：

```text
input_ids/KV cache inputs
    -> embedding
    -> 28 层 decoder
    -> logits_last
```

但 plugin 内部 kernel 的执行方式已经针对 Jetson decode-only 场景做了优化，最终 decode 达到：

```text
15.186235201764037 tokens/s
```
