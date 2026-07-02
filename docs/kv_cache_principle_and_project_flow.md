# KV Cache 原理与当前工程处理流程

本文说明 KV Cache 在自回归 LLM 推理中的作用，并结合当前工程解释：

- 为什么“一个 token 存一个 KV Cache”仍然会表现为“每一层都有 KV Cache”。
- 当前 prefill engine 和 decode engine 分别如何处理 K/V。
- 为什么我更倾向路线 2：在 prefill 路径里用 plugin 直接写外部 KV Cache。
- 路线 1：让 prefill engine 输出每层 prompt K/V cache 是否可行，以及工程代价在哪里。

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

在 `engine/qwen_layer_builder.py::decoder_layer()` 里，prefill 走的是非 decode 分支：

```python
q = self.linear(norm, "...q_proj", ...)
k = self.linear(norm, "...k_proj", ...)
v = self.linear(norm, "...v_proj", ...)
q = self.split_heads(q, ...)
k = self.split_heads(k, ...)
v = self.split_heads(v, ...)

q = self.apply_rope(q, ...)
k = self.apply_rope(k, ...)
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

但是当前 prefill engine 没有：

- 给每层 K/V 增加 output binding。
- 给 prefill 增加外部 `k_cache/v_cache` input binding。
- 在 prefill 插件里把整段 prompt K/V 写进 runtime 分配的 cache。

因此，当前 prefill engine 可以基于完整 prompt 算出 `logits_last`，也就是可以得到第一个新 token 的 logits；但它不会为后续 decode 准备 prompt 的 KV Cache。

## 4. 当前工程中的 decode 路径

decode engine 固定 `seq_len=1`。在 `engine/network_builder.py::build_network()` 中，只有 `mode == "decode"` 才会为每层创建 KV cache input binding：

```python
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

1. 调用 `RoPEKVCacheUpdatePlugin`：对当前 token 的 Q/K 做 RoPE，并把当前 token 的 K/V 写进外部 cache。
2. 调用 `DecodeAttentionPlugin`：当前 token 的 Q 读取 `k_cache/v_cache`，完成 decode-only attention。

Python 构图位置：

```python
q_rope = self.rope_kv_cache_update_plugin(q, k, v, k_cache, v_cache, name)
layer = self.network.add_plugin_v2([q_rope, k_cache, v_cache], decode_attention_plugin)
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

如果 prefill 没有提前写入 prompt K/V，decode 读取的历史 cache 就不是 prompt 记忆，而是空数据、未初始化数据，或者 benchmark 手工填充的数据。这种情况下 decode benchmark 可以测插件速度，但不能代表正确的端到端文本生成。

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
- 如果想避免 copy，需要把 TensorRT output binding 地址直接设置到 cache 对应 offset；这要求 runtime 精确管理每层 K/V 的指针偏移，并确保 prefill 输出 layout 和 decode 输入 layout 完全一致。
- 当前 `KVCacheManager` 只有整块 `k_cache()` / `v_cache()` 指针，还没有 `layer_k_cache(layer_idx)` 这样的 offset helper。
- 当前 `network_builder.py` 的 prefill metadata 只有 `outputs=["logits_last"]`，需要改 engine 输出协议、benchmark、runtime binding 逻辑和文档。

因此，路线 1 不是“不行”，而是会把工程复杂度集中到 engine output binding 和 runtime buffer 编排上。

## 6. 路线 2：prefill 直接写外部 KV Cache

路线 2 是把现有的 `RoPEKVCacheUpdatePlugin` 扩展到 prefill 路径：prefill engine 接收每层外部 `k_cache/v_cache` binding，在每层算出 K/V 后，直接把整段 prompt K/V 写到 runtime 管理的 cache 中。

概念上，prefill 每层会变成：

```text
q_proj/k_proj/v_proj
split_heads
RoPEKVCacheUpdatePlugin(seq_len=prompt_len, past_len=0)
full_attention
```

其中 plugin 做：

```text
for token in prompt_len:
  k_cache[layer, token] = rope(k[token])
  v_cache[layer, token] = v[token]
```

路线 2 的优点：

- 和当前 decode 路径的设计一致：cache 由 runtime 分配和拥有，TensorRT plugin 只接收 raw pointer。
- 不需要给 prefill engine 增加 56 个 K/V output binding。
- 不需要 prefill 后再做一次显式 device-to-device copy。
- 当前 CUDA kernel `qwen_rope_kv_cache_update_fp16()` 已经有 `seq_len` 参数，理论上可以支持一次写多个 token。
- 当前 cache layout 已经和 decode attention 的读取方式一致：`[kv_heads, max_seq_len, head_dim]`。

路线 2 当前还需要补的点：

- `RoPEKVCacheUpdatePlugin::enqueue()` 目前把 `seq_len` 硬编码成 `1`：

```cpp
qwen_rope_kv_cache_update_fp16(..., 1, head_dim_, max_seq_len_, past_len_, ...)
```

prefill 要支持 prompt 写入，需要让 plugin 从 input shape 或 plugin field 获得实际 `seq_len`。

- `qwen_layer_builder.py` 目前只在 decode 分支调用 `kv_cache_attention()`，prefill 分支没有把 cache binding 传进去。
- `network_builder.py` 目前只在 `mode == "decode"` 创建 cache input binding，prefill 没有创建。
- runtime 当前只是分配 cache，还没有真正执行 TensorRT prefill/decode，也没有把每层 binding 指向对应的 cache slice。

所以路线 2 更像是在当前 decode plugin 体系上补齐 prefill cache 写入；路线 1 则需要新增一套 prefill output 协议。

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

## 8. 当前工程还缺什么，才能正确端到端生成

当前工程还缺完整的：

```text
prefill 填 prompt KV Cache -> decode 读取 prompt KV Cache -> decode 追加新 token KV Cache
```

具体缺口如下：

1. prefill engine 需要写 prompt KV Cache。可以走路线 1 或路线 2。
2. runtime 需要真正执行 prefill engine，而不只是 scaffold。
3. runtime 需要维护 `current_len` / `past_len`，prefill 后把 `current_len` 设为 prompt 长度。
4. decode engine 构建或执行需要使用正确的 `past_len`。当前 `past_len` 是 build-time plugin field，这适合固定 benchmark，不适合每步生成时动态变化；后续可能需要多 engine、多 profile，或把 past_len 做成 runtime input。
5. `KVCacheManager` 需要提供按层偏移的 helper，例如：

```cpp
void* layer_k_cache(int layer_idx);
void* layer_v_cache(int layer_idx);
```

因为 decode engine 的 binding 是每层一个 `[kv_heads, max_seq_len, head_dim]`，而 runtime 当前分配的是包含所有层的连续大 buffer。

## 9. 小结

回答两个核心问题：

1. 路线 1 可不可以？

可以。让 prefill engine 输出每层 prompt K/V cache 是正确路线之一，语义清楚，便于调试。代价是输出 binding 多、runtime buffer 编排复杂，若不做 output-to-cache 直接绑定，还会多一次 device copy。

2. 为什么一个 token 的 KV Cache 会变成每层都有？

因为每个 decoder layer 都有自己的 K/V 投影权重和自己的 layer input。一个 token 在第 0 层、第 1 层、...、第 27 层产生的 K/V 都不同；decode 第 `l` 层 attention 只能读取第 `l` 层的历史 K/V，不能读取其他层的 K/V。

结合当前工程，我更建议路线 2：扩展现有 `RoPEKVCacheUpdatePlugin`，让 prefill 直接写 runtime 拥有的 KV Cache。这样能沿用当前 decode engine 的 cache binding、plugin 写入和 decode attention 读取逻辑，工程改动更集中，也更符合后续减少 `cudaMemcpy`、减少 CPU-GPU 同步、复用 buffer 的优化方向。
