# KV Cache 原理与当前工程处理流程

本文说明 KV Cache 在自回归 LLM 推理中的作用，并结合当前工程解释：

- 为什么“一个 token 存一个 KV Cache”仍然会表现为“每一层都有 KV Cache”。
- 当前 prefill engine 和 decode engine 分别如何处理 K/V。
- 路线 2 现在如何落地：在 prefill 路径里用 plugin 直接写外部 KV Cache。
- 路线 1：让 prefill engine 输出每层 prompt K/V cache 是否可行，以及工程代价在哪里。

## 0. 当前工程状态摘要

截至当前工程状态，路线 2 已经落地为可运行实现：

- `engine/network_builder.py` 在 `mode in {"prefill", "decode"}` 时都会为每层创建 `layer*_k_cache/layer*_v_cache` input binding。
- `engine/qwen_layer_builder.py` 在 prefill 分支中调用 `RoPEKVCacheUpdatePlugin`，一次处理整段 prompt，把每层 prompt K/V 写入 runtime 拥有的外部 KV cache。
- `RoPEKVCacheUpdatePlugin` 现在有两个输出：`q_rope` 和 `k_rope`。prefill full attention 直接使用这两个输出，避免 K RoPE 重复计算。
- `RoPEKVCacheUpdatePlugin` 的 CUDA kernel 通过 `seq_len` 支持 prefill 多 token 写入，也支持 decode 单 token 追加写入。
- decode engine 新增 `past_len` runtime input binding；decode 阶段不再只依赖 build-time 固定 `past_len`。
- C++ runtime 已经能加载 plugin library、反序列化 prefill/decode plan、绑定每层 KV cache pointer、执行 prefill、执行 decode loop，并输出 token id。

因此，本文后面关于“路线 1/路线 2”的讨论可以理解为设计背景；当前实现选择的是路线 2。

## 1. KV Cache 解决什么问题

自回归生成时，模型每次只新增一个 token，但这个新 token 需要关注前面所有 token。

如果没有 KV Cache，第 `n` 次 decode 为了生成第 `n+1` 个 token，需要把完整序列重新跑一遍：

```text
prompt + token1 + token2 + ... + tokenN
```

这样每一步都重复计算历史 token 的 K/V，代价很高。

KV Cache 的思想是：历史 token 的 Key/Value 一旦算出来，就保存下来；后续 decode 只计算当前新 token 的 Q/K/V，然后当前 Q 去和历史 K Cache 做 attention，再用历史 V Cache 聚合上下文。

一个标准流程是：

```text
prefill:
  输入完整 prompt
  计算每层、每个 prompt token 的 K/V
  写入 KV Cache
  输出最后一个 token 的 logits，采样第一个新 token

decode step 1:
  输入第一个新 token
  计算当前 token 的 K/V
  追加写入 KV Cache
  当前 Q 读取 prompt KV + 当前 token KV
  输出下一个 logits

decode step 2:
  输入第二个新 token
  继续追加 KV Cache
  当前 Q 读取 prompt KV + 已生成 token KV
```

所以 KV Cache 保存的是“历史 token 在每一层 attention 中的 K/V 表示”，不是保存原始 token id，也不是只保存最后一层 hidden state。

## 2. 为什么每层都有 KV Cache

“一个 token 存一个 KV Cache”这句话容易让人误解。更准确地说是：

```text
每个 token，在每个 decoder layer，都会产生一份 K 和一份 V。
```

原因是每一层的 attention 都有自己的 `q_proj/k_proj/v_proj` 权重，而且每一层的输入 hidden state 也不同。

以第 `l` 层为例：

```text
x_l
 |
 |-- RMSNorm
 |
 |-- q_proj_l / k_proj_l / v_proj_l
 |
 |-- attention_l 读取第 l 层自己的 K/V cache
 |
 v
x_{l+1}
```

第 0 层的 K/V 是从 embedding 后的 hidden state 算出来的；第 1 层的 K/V 是从第 0 层输出后的 hidden state 算出来的；第 27 层也一样。它们不是同一个空间里的向量，不能互相替代。

所以对于 Qwen2.5-1.5B，本工程配置是：

```text
num_hidden_layers = 28
batch_size = 1
num_key_value_heads = 2
max_seq_len = 1024
head_dim = 128
dtype = FP16
```

单个 K cache 的逻辑形状可以理解为：

```text
[layers, batch, kv_heads, max_seq_len, head_dim]
= [28, 1, 2, 1024, 128]
```

V cache 同样一份。一个 token 在一层的 K 大小是：

```text
kv_heads * head_dim * sizeof(fp16)
= 2 * 128 * 2 bytes
= 512 bytes
```

一个 token 在所有 28 层的 K+V 大小是：

```text
28 * 2(K/V) * 2 * 128 * 2 bytes
= 28672 bytes
= 28 KiB
```

如果 `max_seq_len=1024`，完整 K+V cache 约为：

```text
28 KiB/token * 1024 tokens
= 28 MiB
```

这也对应当前 runtime 的分配方式：`KVCacheManager::bytes_per_cache()` 只计算单个 K 或单个 V 的大小，K/V 各 `cudaMalloc` 一份。

代码位置：

- `runtime/kv_cache_manager.cpp::bytes_per_cache()`
- `runtime/kv_cache_manager.cpp::allocate()`

## 3. 当前工程中的 prefill 路径

当前 prefill engine 的目标是一次处理完整 prompt，例如：

```text
input_ids: [1, 256]
output: logits_last
side effect: 写入每层 prompt K/V cache
```

对应代码在 `engine/network_builder.py::build_network()`：

```python
input_ids = network.add_input("input_ids", trt.int32, (batch_size, seq_len))
...
x = layers.shuffle(gathered, (batch_size, seq_len, hidden_size), "embedding_out")
...
x = layers.decoder_layer(x, layer_idx, mode, debug_stage=stage)
...
logits = layers.final_logits(x, lm_head_fp32=lm_head_fp32)
network.mark_output(logits)
```

在 `engine/qwen_layer_builder.py::decoder_layer()` 里，prefill 现在会在传入 `k_cache/v_cache` 时走 KV cache 写入分支：

```python
q = self.linear(norm, "...q_proj", ...)
k = self.linear(norm, "...k_proj", ...)
v = self.linear(norm, "...v_proj", ...)
q = self.split_heads(q, ...)
k = self.split_heads(k, ...)
v = self.split_heads(v, ...)

q, k = self.rope_kv_cache_update_plugin(q, k, v, k_cache, v_cache, ...)
attn = self.attention(q, k, v, mode, ...)
```

`attention()` 对 `mode in {"fp16", "prefill"}` 调用 `full_attention()`：

```python
if mode in {"fp16", "prefill"}:
    return self.full_attention(q, k, v, debug_stage=debug_stage)
```

`full_attention()` 里 K/V 被用于当前 prefill 的完整 causal attention：

```text
QK^T -> causal mask -> softmax -> softmax(QK^T) * V
```

同时，`RoPEKVCacheUpdatePlugin` 对 prefill 的每个 token 做：

```text
q_rope[token] = rope(q[token])
k_rope[token] = rope(k[token])
k_cache[layer, token] = k_rope[token]
v_cache[layer, token] = v[token]
```

所以当前 prefill engine 不再只是输出 `logits_last`，它还会把 prompt 阶段的每层 K/V 写入 runtime 绑定进来的外部 cache。prefill 完成后，C++ runtime 会执行：

```cpp
cache.set_current_len(prefill_seq_len);
```

这样后续 decode step 的 `past_len` 就从 prompt 长度开始。

## 4. 当前工程中的 decode 路径

decode engine 固定 `seq_len=1`。在 `engine/network_builder.py::build_network()` 中，`mode in {"prefill", "decode"}` 都会为每层创建 KV cache input binding；decode 额外创建 runtime `past_len` input binding：

```python
if mode == "decode":
    past_len_input = network.add_input("past_len", trt.int32, (1,))

for layer_idx in range(build_layers):
    k_name = f"layer{layer_idx}_k_cache"
    v_name = f"layer{layer_idx}_v_cache"
    k_cache = network.add_input(k_name, trt.float16, (dims.num_key_value_heads, max_seq_len, dims.head_dim))
    v_cache = network.add_input(v_name, trt.float16, (dims.num_key_value_heads, max_seq_len, dims.head_dim))
    cache_inputs.append((k_cache, v_cache))
```

然后每层 decode 调用：

```python
x = layers.decoder_layer(
    x,
    layer_idx,
    "decode",
    k_cache=k_cache,
    v_cache=v_cache,
)
```

`decoder_layer()` 的 decode 分支进入：

```python
attn = self.kv_cache_attention(q, k, v, k_cache, v_cache, f"layer{layer_idx}")
```

`kv_cache_attention()` 里做两件事：

1. 调用 `RoPEKVCacheUpdatePlugin`：对当前 token 的 Q/K 做 RoPE，并把当前 token 的 K/V 写进外部 cache 的 `past_len` 位置。
2. 调用 `DecodeAttentionPlugin`：当前 token 的 Q 读取 `k_cache/v_cache` 中的 `0..past_len`，完成 decode-only attention。

Python 构图位置：

```python
q_rope, _ = self.rope_kv_cache_update_plugin(q, k, v, k_cache, v_cache, name, past_len=past_len)
layer = self.network.add_plugin_v2([q_rope, k_cache, v_cache, past_len], decode_attention_plugin)
```

CUDA 写 cache 的位置在 `plugins/rope_kv_cache_kernel.cu`：

```cpp
int cache_offset = ((head * max_seq_len + (past_len + token)) * head_dim + dim);
k_cache[cache_offset] = first;
v_cache[cache_offset] = v[idx];
```

Decode attention 读取 cache 的位置在 `plugins/decode_attention_kernel.cu`：

```cpp
int total_len = past_len + 1;
for (int pos = 0; pos < total_len; ++pos) {
  int k_offset = (kv_head * max_seq_len + pos) * head_dim + dim;
  float kv = __half2float(k_cache[k_offset]);
}
...
int v_offset = (kv_head * max_seq_len + pos) * head_dim + dim;
acc += prob * __half2float(v_cache[v_offset]);
```

所以 decode engine 的语义是：它认为 `0 .. past_len-1` 这些 cache 位置已经有历史 token 的 K/V，然后它把当前 token 写到 `past_len`，再读取 `0 .. past_len` 做 attention。

当前 C++ runtime 在 prefill 后把 `current_len` 设置为 prompt 长度；每个 decode step 前把 `current_len` 拷到 `past_len` device binding；decode 执行成功后 `cache.advance(1)`。因此当前 runtime 已经具备 prompt KV Cache -> decode 读取 -> decode 追加新 token KV Cache 的基本闭环。

## 5. 路线 1：让 prefill engine 输出每层 K/V cache

路线 1 是可行的，而且很多推理系统会采用类似思想：prefill 计算 prompt 时，把每层 prompt K/V 暴露出来，让 runtime 把它们放入 KV Cache。

如果按当前工程改路线 1，需要在 prefill network 中做这些事情：

1. 在每个 decoder layer 的 K/V 投影、split heads、RoPE 之后，保留 `k_rope` 和 `v`。
2. 把每层的 K/V 作为 TensorRT engine output：

```text
layer0_k_prompt
layer0_v_prompt
...
layer27_k_prompt
layer27_v_prompt
```

3. runtime 执行 prefill engine 后，拿到 56 个输出 binding。
4. runtime 把这些输出拷贝或绑定到统一的 `KVCacheManager` 管理的 cache 中。
5. decode engine 后续把每层 cache slice 作为 `layer*_k_cache/layer*_v_cache` 输入 binding。

路线 1 的优点：

- 语义直观：prefill engine 明确输出 prompt K/V。
- prefill engine 和 cache 写入动作分离，调试时可以直接 dump 每层 K/V。
- 不需要 prefill plugin 在 TensorRT 内部对外部 cache 做 side effect 写入。

路线 1 的代价：

- 输出 binding 很多。Qwen2.5-1.5B 有 28 层，每层 K/V 两个输出，就是 56 个额外输出。
- 每个输出形状大约是 `[kv_heads, seq_len, head_dim]`。当 `seq_len=256` 时，每层单个 K 或 V 大小是 `2 * 256 * 128 * 2 = 128 KiB`，28 层 K+V 总共约 7 MiB。数据量本身不离谱，但 binding 管理和地址管理变复杂。
- 如果输出先落到 TensorRT output buffer，再由 runtime copy 到统一 cache，会多一次 device-to-device copy。
- 如果想避免 copy，需要把 TensorRT output binding 地址直接设置到 cache 对应 offset；当前 `KVCacheManager` 已经有 `layer_k_cache(layer_idx)` / `layer_v_cache(layer_idx)` helper，但路线 1 仍要额外维护 56 个 output binding 的协议。
- 当前实现选择路线 2，prefill metadata 保持 `outputs=["logits_last"]`，通过 cache input binding 做 side effect 写入；若切换路线 1，需要重新设计 engine output 协议、benchmark 和 runtime binding 逻辑。

因此，路线 1 不是“不行”，而是会把工程复杂度集中到 engine output binding 和 runtime buffer 编排上。

## 6. 路线 2：prefill 直接写外部 KV Cache

路线 2 已经成为当前实现。`RoPEKVCacheUpdatePlugin` 不再只在 decode 阶段使用；prefill 阶段也会调用它，用于把整段 prompt 的 K/V 写进 runtime 管理的外部 KV Cache。

当前调用链是：

```text
decoder_layer(mode="prefill", k_cache, v_cache)
  -> rope_kv_cache_update_plugin()
     -> RoPEKVCacheUpdatePlugin
     -> full_attention(q_rope, k_rope, v)

decoder_layer(mode="decode", k_cache, v_cache, past_len)
  -> kv_cache_attention()
     -> rope_kv_cache_update_plugin()
     -> DecodeAttentionPlugin
```

对应代码在 `engine/qwen_layer_builder.py`：

```python
if mode == "decode":
    attn = self.kv_cache_attention(q, k, v, k_cache, v_cache, f"layer{layer_idx}")
else:
    q = self.apply_rope(q, f"layer{layer_idx}_q")
    k = self.apply_rope(k, f"layer{layer_idx}_k")
    attn = self.attention(q, k, v, mode, debug_stage=attn_debug)
```

这意味着 prefill 和 decode 现在复用同一个 RoPE/KV 写入 plugin，只是形状和 `past_len` 来源不同：prefill 的 `seq_len=prompt_len` 且 `past_len=0`；decode 的 `seq_len=1` 且 `past_len` 来自 runtime binding。

为什么这个方向可行？因为现有实现里有两层：

1. TensorRT plugin 包装层：`plugins/rope_kv_cache_plugin.cpp`
2. 底层 CUDA kernel：`plugins/rope_kv_cache_kernel.cu`

plugin 包装层在 `enqueue()` 里从输入 Q 的 shape 读取 `seq_len`，不再把 `seq_len` 固定成 `1`：

```cpp
qwen_rope_kv_cache_update_fp16(
    ...,
    inputDesc[0].dims.d[2],
    head_dim_,
    max_seq_len_,
    past_len_,
    rope_theta_,
    stream);
```

底层 CUDA kernel 的函数签名也包含 `seq_len`：

```cpp
cudaError_t qwen_rope_kv_cache_update_fp16(
    const half* q,
    const half* k,
    const half* v,
    half* q_out,
    half* k_cache,
    half* v_cache,
    int q_heads,
    int kv_heads,
    int seq_len,
    int head_dim,
    int max_seq_len,
    int past_len,
    float rope_theta,
    cudaStream_t stream);
```

kernel 内部也按 `token` 计算 cache 写入位置：

```cpp
int token = (idx / head_dim) % seq_len;
int cache_offset = ((head * max_seq_len + (past_len + token)) * head_dim + dim);
k_cache[cache_offset] = rope(k[token, head, dim]);
v_cache[cache_offset] = v[token, head, dim];
```

这意味着同一个 kernel 可以一次写入整段 prompt K/V，也可以在 decode 阶段追加写入单个新 token K/V。

因此当前路线 2 的含义更准确地说是：

```text
复用 RoPEKVCacheUpdatePlugin 的设计和底层 kernel，
让它既能服务 decode 的单 token 写入，
也能服务 prefill 的整段 prompt 写入。
```

概念上，prefill 每层会从当前这样：

```text
q_proj/k_proj/v_proj
split_heads
apply_rope(q)
apply_rope(k)
full_attention(q_rope, k_rope, v)
```

变成类似这样：

```text
q_proj/k_proj/v_proj
split_heads
RoPEKVCacheUpdatePlugin(seq_len=prompt_len, past_len=0, k_cache, v_cache)
full_attention(...)
```

其中 plugin 对 prompt 中每个 token 做：

```text
for token in prompt_len:
  q_rope[token] = rope(q[token])
  k_cache[layer, token] = rope(k[token])
  v_cache[layer, token] = v[token]
```

注意，prefill full attention 本身仍然需要当前层的 `q_rope/k_rope/v` 来计算 prompt 内部的 causal attention。因此真正改代码时有两种接法：

### 6.1 当前接法：plugin 同时输出 `q_rope` 和 `k_rope`

当前实现采用更优接法：`RoPEKVCacheUpdatePlugin` 有两个输出：

```text
outputs[0] = q_rope
outputs[1] = k_rope
side effect: k_cache[...] = k_rope
side effect: v_cache[...] = v
```

prefill attention 就可以直接使用：

```text
attn = full_attention(q_rope, k_rope, v)
```

这个方案性能更好，但要改更多内容：

- `RoPEKVCacheUpdatePlugin::getNbOutputs()` 返回 2。
- `getOutputDimensions()` 对 output 0 返回 Q shape，对 output 1 返回 K shape。
- CUDA kernel 写 `q_out`、`k_out`，同时把 `k_out` 和原始 `v` 写进 cache。
- `qwen_layer_builder.py` 在 prefill 分支拿到 `q, k = rope_kv_cache_update_plugin(...)`，再进入 `full_attention(q, k, v)`。

所以当前 prefill 路径既能填 KV Cache，又能继续用完整 causal attention 计算 `logits_last`。

### 6.2 prefill engine 的 cache binding

当前 `network_builder.py` 在 `mode in {"prefill", "decode"}` 时创建 cache input：

```python
if mode in {"prefill", "decode"}:
    for layer_idx in range(build_layers):
        k_cache = network.add_input(...)
        v_cache = network.add_input(...)
```

因此 prefill engine 接收每层 cache binding：

```text
prefill inputs:
  input_ids
  layer0_k_cache
  layer0_v_cache
  ...
  layer27_k_cache
  layer27_v_cache
```

这和路线 1 的区别在于：

- 路线 1：prefill 把 K/V 作为 engine output 交给 runtime。
- 路线 2：runtime 先把 cache buffer 作为 engine input binding 传给 prefill，prefill 内部 plugin 直接写入这些 buffer。

虽然 TensorRT 语义上这些 cache 是 input tensor，但 plugin 通过 raw pointer 对它们做原地写入。当前 decode 插件已经采用了这个模式：`RoPEKVCacheUpdatePlugin` 接收 `k_cache/v_cache` 作为 inputs，然后在 CUDA kernel 中写它们。

路线 2 的优点：

- 和当前 decode 路径的设计一致：cache 由 runtime 分配和拥有，TensorRT plugin 只接收 raw pointer。
- 不需要给 prefill engine 增加 56 个 K/V output binding。
- 不需要 prefill 后再做一次显式 device-to-device copy。
- 当前 CUDA kernel `qwen_rope_kv_cache_update_fp16()` 已经有 `seq_len` 参数，理论上可以支持一次写多个 token。
- 当前 cache layout 已经和 decode attention 的读取方式一致：`[kv_heads, max_seq_len, head_dim]`。

当前还要继续完善的是 tokenizer、文本 decode、采样策略和更稳定的端到端正确性验证；KV Cache 写入路径本身已经打通。

## 7. 为什么我更倾向路线 2

我倾向路线 2，并不是因为路线 1 不正确，而是因为它更贴合当前工程已有结构。

当前工程已经形成了一个方向：

```text
runtime owns KV Cache
        |
        v
TensorRT engine receives k_cache/v_cache as bindings
        |
        v
plugin reads/writes raw cache pointers
```

证据是：

- `KVCacheManager` 在 runtime 中 `cudaMalloc` K/V 两块显存。
- decode engine 在 `network_builder.py` 中为每层创建 `layer*_k_cache/layer*_v_cache` 输入。
- `RoPEKVCacheUpdatePlugin` 已经通过 TensorRT input binding 接收 `k_cache/v_cache` 指针，并在 CUDA kernel 中写入。
- `DecodeAttentionPlugin` 已经按相同 layout 读取 `k_cache/v_cache`。

在这个架构下，prefill 最自然的补齐方式就是：让 prefill 也接收同一组 cache binding，并在 engine 内部直接写 cache。这样 prefill 和 decode 对 cache 的所有权、layout、生命周期理解一致。

路线 1 也可以做，但它会把 prefill K/V 当成 engine output，再由 runtime 接管。这会引入两种 cache 表示：

```text
prefill engine outputs: layer*_k_prompt/layer*_v_prompt
runtime cache:         layer*_k_cache/layer*_v_cache
```

除非把 output binding 地址直接设置到 runtime cache 的精确 offset，否则就会多一次搬运。直接绑定 offset 可以消除 copy，但实现后本质上又变成“prefill engine 写外部 cache buffer”，只是通过 output binding 写，而不是通过 plugin side effect 写。

所以路线 2 的优势是：少输出、少搬运、少一套协议，更接近当前 decode 插件已经走通的方向。

## 8. 当前工程还缺什么，才能成为完整文本生成程序

当前工程已经具备完整的：

```text
prefill 填 prompt KV Cache -> decode 读取 prompt KV Cache -> decode 追加新 token KV Cache
```

仍需补齐的是更靠近产品化文本推理的部分：

1. C++ runtime 尚未接入 tokenizer；当前只能输入 token ids、输出 token ids。
2. 当前 prefill engine 是固定 shape，要求输入正好 256 个 token ids。
3. sampler 当前只有 greedy，需要扩展 temperature/top-k/top-p。
4. 需要做端到端 correctness：同一 prompt 下对比 HF `use_cache=True` 的逐 token 输出。
5. 需要重新做稳定 benchmark，区分 Python benchmark harness、C++ token-id runtime、自然语言端到端 runtime 的性能。

## 9. 小结

回答两个核心问题：

1. 路线 1 可不可以？

可以。让 prefill engine 输出每层 prompt K/V cache 是正确路线之一，语义清楚，便于调试。代价是输出 binding 多、runtime buffer 编排复杂，若不做 output-to-cache 直接绑定，还会多一次 device copy。

2. 为什么一个 token 的 KV Cache 会变成每层都有？

因为每个 decoder layer 都有自己的 K/V 投影权重和自己的 layer input。一个 token 在第 0 层、第 1 层、...、第 27 层产生的 K/V 都不同；decode 第 `l` 层 attention 只能读取第 `l` 层的历史 K/V，不能读取其他层的 K/V。

当前工程已经采用路线 2：`RoPEKVCacheUpdatePlugin` 在 prefill 写 prompt KV Cache，在 decode 追加当前 token KV Cache；`DecodeAttentionPlugin` 在 decode 中读取同一套 cache。这个选择沿用了 runtime 拥有 cache、engine 接收 cache binding、plugin 读写 raw pointer 的统一模型。
