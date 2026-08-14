# V2 Summary: 一次完整推理流程

本文基于当前 checkout 与 Jetson 板端部署目录复核：

- 本地源码目录：`/home/manchill/my_proj/jeston_qwen_1_5b_V2`
- Jetson 部署目录：`/home/ubuntu/deploy/jetson_qwen25_trt_awq`
- Git HEAD：`abc649711b1650a47346103c63d8ba21863289b4`，`docs: update kv cache runtime design`
- 当前模型参数：`hidden_size=1536`，`num_hidden_layers=28`，`num_attention_heads=12`，`num_key_value_heads=2`，`head_dim=128`，`vocab_size=151936`，`max_seq_len=1024`
- Jetson 实测命令：`python3 tools/qwen_text_cli.py --root . --question "你好" --max-new-tokens 2`
- Jetson 实测结果：`prompt_tokens=30`，C++ runtime 输出 `generated token ids: 108386 6313`，tokenizer 解码为“你好！”

注意：仓库当前有未提交修改，本文以当前源码和 Jetson 上已部署的 plan metadata 为准。PowerShell/WSL 终端对中文有 mojibake，不影响 token id、返回码和源码链路判断。

## 1. 工程脉络

这个工程分为五层：

1. `tools/qwen_text_cli.py`：文本入口。它用 Hugging Face tokenizer 把用户问题套 chat template，得到 `input_ids`，再调用 C++ 可执行文件 `build/app/qwen_trt_cli`。
2. `app/main.cpp`：C++ token 入口。它解析 `--runtime-config`、`--input-ids`、`--max-new-tokens`，把逗号分隔 token id 转成 `RuntimeOptions.input_ids`，然后调用 `LLMRuntime::generate()`。
3. `runtime/`：真正的推理调度层。它加载 plugin 动态库、反序列化 prefill/decode 两个 TensorRT plan、分配 KV cache、绑定 TensorRT tensor 地址、执行 prefill 和循环 decode、复制 logits 回 host、做 greedy sampling。
4. `engine/`：TensorRT engine 构建层。`build_prefill_engine.py` 和 `build_decode_engine.py` 都调用 `network_builder.build_network()`，只是 mode 和输入形状不同。
5. `plugins/`：TensorRT 自定义算子层。主要有 `AWQLinearPlugin`、`RoPEKVCacheUpdatePlugin`、`DecodeAttentionPlugin`，分别解决 INT4 AWQ Linear、RoPE+KV cache 写入、decode 阶段基于 cache 的 attention。

一句话概括：Python 负责把文本变 token，C++ runtime 负责 token 级生成循环，TensorRT plan 负责每一步模型前向，CUDA plugin 负责 TensorRT 原生层不方便表达或性能/布局关键的部分。

## 2. 文本如何变成 input_ids

完整文本入口在 `tools/qwen_text_cli.py`。

1. 读取 `configs/runtime_config.json`，找到 `tokenizer_dir`，当前是 `model/Qwen2___5-1___5B-Instruct`。
2. `AutoTokenizer.from_pretrained(..., local_files_only=True)` 加载本地 tokenizer。
3. 把用户问题包装成 `messages = [{"role": "user", "content": question}]`。
4. `tokenizer.apply_chat_template(..., add_generation_prompt=True)` 生成 Qwen instruct 格式 prompt。
5. `tokenizer(prompt_text, add_special_tokens=False)["input_ids"]` 得到整数 token 序列。
6. 把 token ids 拼成逗号字符串，传给：

运行环境需要单独核对 tokenizer 路径。WSL 开发目录中存在 `model/Qwen2___5-1___5B-Instruct`，它是完整模型目录；Jetson 部署目录 `/home/ubuntu/deploy/jetson_qwen25_trt_awq` 中没有这个 `model/` 目录，只有 `models/tokenizer`。因此 Jetson 上配置中的优先路径不存在，`qwen_text_cli.py` 会触发 fallback，实际加载 `models/tokenizer`。部署到 Jetson 时建议配置为：

```json
"tokenizer_dir": "models/tokenizer"
```

```bash
build/app/qwen_trt_cli \
  --runtime-config configs/runtime_config.json \
  --input-ids "id0,id1,id2,..." \
  --max-new-tokens N
```

C++ runtime 目前没有真正链接 tokenizer。`app/main.cpp` 虽然有 `--prompt` 参数，但 `runtime/llm_runtime.cpp` 明确要求 `options.input_ids` 非空，否则返回错误并提示“tokenizer is not linked in this C++ runtime yet”。所以工程里的“完整文本推理”是：`tools/qwen_text_cli.py` 做 tokenizer，`qwen_trt_cli` 做 token 级推理。

### 2.1 为什么没有 C++ tokenizer 也能跑完完整推理

这里的“完整推理”指的是从用户文本到最终文本答案的端到端流程已经跑通，但它不是由单个 C++ 可执行文件独立完成，而是由两个进程/两层逻辑串起来完成：

1. Python 层 `tools/qwen_text_cli.py` 负责文本侧工作：
   - 把用户输入的问题套 Qwen chat template；
   - 用本地 tokenizer 把 prompt text 编成 `input_ids`；
   - 把 `input_ids` 拼成逗号分隔字符串；
   - 启动 `build/app/qwen_trt_cli`；
   - 从 C++ 输出里解析 `generated token ids`；
   - 再用同一个 tokenizer 把生成 token ids decode 成文字。
2. C++ 层 `build/app/qwen_trt_cli` 负责模型侧工作：
   - 接收已经准备好的 `--input-ids`；
   - 执行 prefill engine；
   - 执行 decode engine 循环；
   - 输出生成 token ids。

所以当前跑通的完整流程是：

```text
用户文本
  -> Python tokenizer 编码
  -> input_ids
  -> C++ TensorRT runtime
  -> generated token ids
  -> Python tokenizer 解码
  -> 最终文本答案
```

如果直接运行 C++：

```bash
build/app/qwen_trt_cli --prompt "你好"
```

当前不会真的把 `"你好"` 编成 token，因为 `--prompt` 只是被 `app/main.cpp` 解析到了 `RuntimeOptions.prompt`，后面的 `LLMRuntime::generate()` 并没有使用它做 tokenizer。真正会跑的是：

```bash
build/app/qwen_trt_cli --input-ids "151644,872,198,..."
```

这就是为什么文档说 C++ runtime 是“token 级推理”：它的输入边界不是自然语言字符串，而是 token id 序列。

### 2.2 C++ 链接 tokenizer 与 Python 包装 tokenizer 的区别

两种方案的核心差别在于 tokenizer 所在的位置。

当前方案：`tools/qwen_text_cli.py` 做 tokenizer，`qwen_trt_cli` 做 token 级推理。

- 优点：实现快，直接复用 Hugging Face tokenizer，chat template、特殊 token、decode 行为和模型目录保持一致。
- 优点：C++ runtime 很轻，只需要关心 TensorRT、KV cache、采样和 token ids。
- 缺点：端到端文本推理依赖 Python/Transformers；部署时必须保留 Python tokenizer 环境。
- 缺点：`qwen_trt_cli --prompt "..."` 不是一个真正可用的纯 C++ 文本入口。
- 缺点：如果要做纯 C++ 服务、嵌入式独立部署或减少 Python 依赖，还需要再集成 tokenizer。

另一种方案：C++ runtime 链接 tokenizer。

- 做法：在 C++ 中集成 tokenizer 库或 tokenizer 实现，例如 sentencepiece、tokenizers C/C++ binding，或者手写/移植 Qwen tokenizer 所需的 BPE 逻辑和 chat template。
- 运行形态：`qwen_trt_cli --prompt "你好"` 直接在 C++ 内部完成 text -> input_ids -> TensorRT -> generated ids -> text。
- 优点：单个 C++ binary 或 C++ 服务就能完成完整文本推理，部署链路更干净。
- 优点：更适合 C++ server、Jetson 纯 runtime、无 Python 环境的产品化场景。
- 缺点：需要保证 C++ tokenizer 与 Hugging Face tokenizer 输出完全一致，包括 chat template、special tokens、BPE 规则、中文/空格处理、EOS/PAD token 等。
- 缺点：实现和验证成本更高，一旦 tokenizer 行为不一致，后面的 TensorRT engine 即使完全正确，生成结果也会偏掉。

因此当前工程的边界可以这样理解：

- “模型推理 runtime”已经在 C++/TensorRT 中跑通；
- “文本前后处理”暂时放在 Python；
- “完整文本推理”是工程级端到端跑通，不是单 C++ runtime 独立跑通。

## 3. 两个 engine 是如何构建出来的

### 3.1 prefill engine

入口：`engine/build_prefill_engine.py`

关键设置：

- `mode="prefill"`
- `seq_len` 默认来自 `configs/build_config.json` 的 `prefill_profile.opt_s`，当前是 `256`
- `weight_source="awq_plugin"`
- `lm_head_fp32=False`
- 输出 plan：`plans/qwen2_5_1_5b_awq_prefill.plan`

Jetson 上的 prefill plan metadata 显示：

- `engine_kind = qwen_prefill_awq_plugin`
- `seq_len = 256`
- `num_layers = 28`
- 输入包含 `input_ids`、`last_token_index`、以及每层 `layer{i}_k_cache/layer{i}_v_cache`
- 输出是 `logits_last`
- `prefill_cache_strategy = rope_kv_cache_update_plugin_writes_prompt_kv_cache`

### 3.2 decode engine

入口：`engine/build_decode_engine.py`

关键设置：

- `mode="decode"`
- `seq_len=1`
- `weight_source="awq_plugin"`
- `decode_past_len=args.past_len`，默认 metadata 中保留为 `255`
- 输出 plan：`plans/qwen2_5_1_5b_awq_decode.plan`

Jetson 上的 decode plan metadata 显示：

- `engine_kind = qwen_decode_awq_plugin`
- `seq_len = 1`
- `num_layers = 28`
- 输入包含 `input_ids`、`past_len`、以及每层 `layer{i}_k_cache/layer{i}_v_cache`
- 输出是 `logits_last`
- `uses_runtime_past_len = true`
- `decode_strategy = runtime_past_len_rope_kv_cache_update_plugin_plus_decode_attention_plugin`

所以当前 V2 运行时不是把 `past_len=255` 写死使用，而是在 decode engine 里提供 runtime `past_len` 输入，C++ 每步把当前 cache 长度传进去。

## 4. TensorRT 网络图里的主干

共同入口：`engine/network_builder.py::build_network()`

### 4.1 input_ids 到 embedding

`network_builder.py` 先创建：

- `input_ids`: `int32`，shape 为 `[batch_size, seq_len]`
- prefill 额外有 `last_token_index`: `int32[1]`
- decode 额外有 `past_len`: `int32[1]`
- prefill/decode 都有每层 KV cache 输入：`layer{i}_k_cache`、`layer{i}_v_cache`

embedding 不是插件，而是 TensorRT 原生 gather：

```python
embed = layers.constant(weights.embedding(), "embed_tokens")
gathered = network.add_gather(embed, input_ids, 0).get_output(0)
x = layers.shuffle(gathered, (batch_size, seq_len, hidden_size), "embedding_out")
```

含义是：`input_ids` 里的每个 token id 就是词表行号；TensorRT 从 embedding 权重矩阵 `[vocab_size, hidden_size]` 取行，得到 `[B, S, H]` 的 hidden states。

### 4.2 decoder layer

每一层都由 `engine/qwen_layer_builder.py::decoder_layer()` 构建，顺序是：

1. 保存 `residual = x`
2. `input_layernorm`：调用 `rmsnorm()`，用 TensorRT 原生层做 FP32 reduce，再 cast 回 FP16
3. `q_proj/k_proj/v_proj`：调用 `linear()`，当前 AWQ 路线会进入 `AWQLinearPlugin`
4. `split_heads()`：把 Q 变成 `[B, q_heads, S, head_dim]`，K/V 变成 `[B, kv_heads, S, head_dim]`
5. attention：
   - prefill：`RoPEKVCacheUpdatePlugin` 先对 Q/K 做 RoPE，并把整段 prompt 的 K/V 写入 cache，然后用 `full_attention()` 对当前 prompt 做完整 causal attention
   - decode：`RoPEKVCacheUpdatePlugin` 对当前 token 的 Q/K 做 RoPE，并把当前 token 的 K/V 写入 cache，再用 `DecodeAttentionPlugin` 读取 cache 做单 token attention
6. `o_proj`
7. attention residual add
8. `post_attention_layernorm`
9. MLP：`gate_proj`、`up_proj`、`SiLU(gate)`、逐元素乘、`down_proj`
10. MLP residual add，输出进入下一层

### 4.3 final norm 到 logits

最后由 `engine/qwen_layer_builder.py::final_logits()` 输出 logits：

1. 对最后一层 hidden 做 `model.norm`
2. prefill 通过 `last_token_index` gather 真正 prompt 最后一个 token 的 hidden，避免 padding token 位置污染 logits
3. decode 因为 `seq_len=1`，直接 slice 最后一个位置
4. 用 embedding 权重转置作为 tied lm_head：

```python
embed = self.weights.embedding().astype(embed_dtype)
logits_w = self.constant(embed.T.copy(), "lm_head_tied_weight_t")
logits = self.network.add_matrix_multiply(last, ..., logits_w, ...)
```

输出统一命名为 `logits_last`，shape 约为 `[1, vocab_size]`。

## 5. prefill engine 的一次执行

prefill 的职责：吃掉 prompt 的所有 token，算出第一个 next token 的 logits，同时把 prompt 的每层 KV 写入 runtime 管理的 KV cache。

运行时代码在 `runtime/llm_runtime.cpp::LLMRuntime::generate()`。

步骤如下：

1. `load_config()` 读取 `configs/runtime_config.json`，解析 plugin、prefill plan、decode plan、`max_seq_len`、`max_new_tokens` 等路径和参数。
2. `dlopen(cfg.plugin_library, RTLD_NOW | RTLD_GLOBAL)` 加载 `build/plugins/libqwen_trt_plugins.so`，让 TensorRT 能找到 plugin creator。
3. 创建 `TensorRTEngineRunner prefill(...)` 和 `TensorRTEngineRunner decode(...)`，分别反序列化两个 plan。
4. 检查 prefill engine 的 `input_ids` shape，Jetson 当前是固定 `seq_len=256`；decode 必须是 `seq_len=1`。
5. 按 prefill seq_len 创建 `padded_input`，真实 prompt token 放前面，后面补 `pad_token_id=151643`。
6. `last_token_index_host = prompt_len - 1`，告诉 prefill engine 最后一个真实 token 在哪里。
7. `KVCacheManager` 一次性分配两大块 GPU 内存：
   - K cache：`layers * batch * kv_heads * max_seq_len * head_dim * sizeof(half)`
   - V cache：同样大小
8. `bind_cache(prefill, cache, cfg.layers)` 把每层 `layer{i}_k_cache/layer{i}_v_cache` 绑定到同一组 runtime cache 指针。
9. 绑定 `input_ids`、`last_token_index`、`logits_last` 输出 buffer。
10. `prefill.execute(stream)` 调用 `TensorRTEngineRunner::execute()`，实际是 `IExecutionContext::enqueueV3(stream)`。
11. prefill 完成后，`cache.set_current_len(prompt_len)`。
12. 把 `logits_last` 从 GPU 拷回 host，调用 `Sampler::greedy()` 取最大 logits 的下标，得到第一个生成 token。

prefill engine 内部每层的 cache 写入发生在 `RoPEKVCacheUpdatePlugin`：

- 输入：当前层的 `q/k/v`、runtime 提供的 `k_cache/v_cache`
- prefill 的 `seq_len > 1`，plugin wrapper 不使用 runtime `past_len` 指针，静态 past len 为 0
- CUDA kernel 对 Q/K 做 RoPE：位置是 `past_len + token`
- 写入：
  - `k_cache[head, token, dim] = RoPE(K[head, token, dim])`
  - `v_cache[head, token, dim] = V[head, token, dim]`

因此 cache 里不是“原始 K/V”都直接写入；准确说是：

- K cache：RoPE 后的 K
- V cache：原始 V

## 6. decode engine 的循环

decode 的职责：每次只吃上一步采样出的一个 token，读写同一块 KV cache，输出下一个 token 的 logits。

runtime 在 prefill 采样出第一个 token 后，准备 decode：

1. 分配 `decode_input`，只放一个 `int32 token`
2. 分配 `past_len_input`，只放一个 `int32 past_len`
3. 绑定 decode engine 的 `input_ids`、`past_len`、`logits_last`
4. 再次 `bind_cache(decode, cache, cfg.layers)`，decode engine 使用的就是 prefill 写过的同一块 GPU cache

循环代码结构：

```cpp
for (int generated = 1; generated < max_new_tokens; ++generated) {
  token_i32 = next_token;
  past_i32 = cache.current_len();
  cudaMemcpy(decode_input.ptr, &token_i32, ...);
  cudaMemcpy(past_len_input.ptr, &past_i32, ...);
  decode.execute(stream);
  cudaStreamSynchronize(stream);
  cache.advance(1);
  logits = copy_logits_to_host(...);
  next_token = sampler.greedy(logits);
  streamer.write(" " + std::to_string(next_token));
}
```

也就是说：

- 第一次 decode 的 `input_ids` 是 prefill logits 采样出的 token
- 第一次 decode 的 `past_len` 是 prompt_len
- decode engine 在每一层把当前 token 的 K/V 写到 cache 的 `past_len` 位置
- attention 读取 cache 的 `[0, past_len]`，即 prompt token 加当前 token
- decode 完成后 runtime 才 `cache.advance(1)`
- 下一轮 decode 的 `past_len` 就会增加 1

decode engine 内部每层调用 `kv_cache_attention()`：

1. `RoPEKVCacheUpdatePlugin`：
   - 对当前 token 的 Q/K 使用 `past_len` 做 RoPE 位置编码
   - 写 `K cache[past_len] = RoPE(K_current)`
   - 写 `V cache[past_len] = V_current`
   - 返回 RoPE 后的 Q
2. `DecodeAttentionPlugin`：
   - 根据 `q_head / (q_heads / kv_heads)` 做 GQA 映射，当前是 12 个 Q head 对 2 个 KV head，所以 6 个 Q head 共用一个 KV head
   - `total_len = past_len + 1`
   - 对 `pos=0..total_len-1` 读取 K cache 算 `QK^T / sqrt(head_dim)`
   - 做 softmax
   - 对 V cache 加权求和，输出当前 token 的 attention context
3. 后续仍然走 `o_proj`、残差、MLP、final norm、lm_head，最后输出 `logits_last`

## 7. 三个 plugin 在推理中的位置

### 7.1 AWQLinearPlugin

构建位置：`engine/qwen_layer_builder.py::awq_linear_plugin()`

运行位置：

- TensorRT wrapper：`plugins/awq_linear_plugin.cpp::enqueue()`
- CUDA kernel：`plugins/awq_linear_kernel.cu::qwen_awq_linear_w4a16_fp16()`

作用：把 packed INT4 AWQ 权重、zero、scale 和 FP16 activation 做 W4A16 linear。

它在每层的 Q/K/V/O projection、MLP gate/up/down projection 中反复出现。kernel 内部有两条路径：

- `rows > 1`：prefill 常见，多 token GEMM-like 路线
- `rows == 1`：decode 常见，单 token GEMV pack8 路线

### 7.2 RoPEKVCacheUpdatePlugin

构建位置：`engine/qwen_layer_builder.py::rope_kv_cache_update_plugin()`

运行位置：

- TensorRT wrapper：`plugins/rope_kv_cache_plugin.cpp::enqueue()`
- CUDA kernel：`plugins/rope_kv_cache_kernel.cu::qwen_rope_kv_cache_update_fp16()`

作用：

- 对 Q/K 应用 RoPE
- 把 RoPE 后的 K 写入 K cache
- 把原始 V 写入 V cache
- prefill 写一段 prompt；decode 写当前 token

### 7.3 DecodeAttentionPlugin

构建位置：`engine/qwen_layer_builder.py::kv_cache_attention()`

运行位置：

- TensorRT wrapper：`plugins/decode_attention_plugin.cpp::enqueue()`
- CUDA kernel：`plugins/decode_attention_kernel.cu::qwen_decode_attention_fp16()`

作用：decode 阶段避免重算整个 prompt attention，直接读取已经缓存的 RoPE-K 和原始 V，完成单 token attention。

## 8. token_idx、last_token_index、past_len 的关系

这里容易混淆，工程里实际有三种“索引”：

1. `input_ids`：token id，本质是 embedding 表的行号。例如某个 token id 为 `108386`，就从 embedding 的第 `108386` 行取 hidden。
2. `last_token_index`：prefill 阶段真实 prompt 最后一个 token 的位置。因为 prefill engine 固定 `seq_len=256`，短 prompt 会 padding，所以 final logits 必须 gather `prompt_len - 1`，不能直接取位置 255。
3. `past_len`：decode 阶段当前 KV cache 已有多少 token。它同时决定当前 token 的 RoPE position 和写 cache 的位置。

一次生成中它们的变化是：

- tokenizer 得到 `input_ids = [t0, t1, ..., tN-1]`
- prefill 输入固定长度 256：`[t0, ..., tN-1, pad, pad, ...]`
- prefill 的 `last_token_index = N - 1`
- prefill 写 cache 位置 `0..N-1`，runtime 设置 `current_len=N`
- prefill logits 采样出 `g0`
- decode 第 1 轮输入 `input_ids=[g0]`，`past_len=N`，写 cache 位置 `N`，采样出 `g1`
- decode 第 2 轮输入 `input_ids=[g1]`，`past_len=N+1`，写 cache 位置 `N+1`

## 9. logits 与采样

无论 prefill 还是 decode，TensorRT engine 的最终输出都是 `logits_last`。

runtime 的处理在 `runtime/llm_runtime.cpp`：

1. `copy_logits_to_host()` 根据 TensorRT 输出 dtype，把 GPU buffer 拷到 `std::vector<float>`。
2. 如果输出是 FP16，逐元素 `__half2float()` 转成 float。
3. `Sampler::greedy()` 对整个 vocab logits 做 `std::max_element()`。
4. 最大值所在下标就是 next token id。
5. `Streamer` 只打印 token id；若走 `tools/qwen_text_cli.py`，Python 再把这些 token ids decode 成文本。

当前 `configs/runtime_config.json` 虽然有 `sampling` 字段，但 C++ runtime 当前只实现 greedy sampling，没有实现 temperature/top-k/top-p。

## 10. 一次推理的端到端顺序

下面按真实执行顺序串起来：

1. 用户输入文本：“你好”
2. `tools/qwen_text_cli.py` 加载 tokenizer，应用 Qwen chat template，得到 30 个 prompt token
3. Python 调用 `build/app/qwen_trt_cli --input-ids "...30 ids..." --max-new-tokens 2`
4. `app/main.cpp` 解析参数，调用 `LLMRuntime::generate()`
5. runtime 读取 `configs/runtime_config.json`
6. runtime `dlopen()` plugin 动态库
7. runtime 反序列化 prefill/decode 两个 TensorRT plan
8. runtime 分配 K/V cache，并把每层 cache 指针绑定给 prefill engine
9. runtime padding prompt 到 prefill engine 固定长度，设置 `last_token_index=prompt_len-1`
10. prefill engine 执行：
    - embedding gather
    - 28 层 decoder
    - 每层 AWQ linear 做 Q/K/V/O/MLP projection
    - 每层 RoPEKVCacheUpdatePlugin 写 prompt K/V cache
    - 每层 full causal attention 算 prompt 内 attention
    - final norm + tied lm_head 输出最后真实 token 的 logits
11. runtime 拷回 prefill logits，greedy 采样出第一个生成 token
12. runtime 绑定 decode engine 的 `input_ids`、`past_len`、同一组 K/V cache
13. 每轮 decode：
    - 把上一轮 token 写入 `decode_input`
    - 把 `cache.current_len()` 写入 `past_len`
    - decode engine 执行单 token forward
    - RoPEKVCacheUpdatePlugin 把当前 token K/V 追加到 cache
    - DecodeAttentionPlugin 读取从 0 到 `past_len` 的 cache 做 attention
    - final norm + tied lm_head 输出 logits
    - runtime greedy 采样下一个 token
    - `cache.advance(1)`
14. 遇到 EOS 或达到 `max_new_tokens` 停止
15. C++ 输出 token ids；Python 包装器解析 token ids，并用 tokenizer decode 成最终文本

## 11. 代码阅读路线

建议按下面顺序读：

1. `tools/qwen_text_cli.py`：文本如何变成 token ids，token ids 如何交给 C++。
2. `app/main.cpp`：C++ CLI 参数如何进入 `RuntimeOptions`。
3. `runtime/llm_runtime.cpp`：一次推理的主循环，重点看 config 加载、engine 加载、KV cache 分配、prefill、decode、sampling。
4. `runtime/trt_engine_runner.cpp`：TensorRT plan 如何反序列化、绑定 tensor、`enqueueV3()`。
5. `runtime/kv_cache_manager.cpp/.h`：KV cache 的内存生命周期和 `current_len`。
6. `runtime/sampler.cpp`：当前采样策略。
7. `engine/build_prefill_engine.py` 和 `engine/build_decode_engine.py`：两个 plan 构建入口。
8. `engine/network_builder.py`：TensorRT graph 的总入口，重点看 input、embedding、KV cache inputs、decoder layer loop、final logits。
9. `engine/qwen_layer_builder.py`：每层 transformer 结构、RMSNorm、AWQ linear、prefill/decode attention 分支、lm_head。
10. `plugins/*_plugin.cpp`：TensorRT plugin wrapper 如何把 TensorRT inputs 转成 CUDA kernel 参数。
11. `plugins/*_kernel.cu`：真正的 CUDA 计算。

## 12. 当前实现边界

- C++ runtime 不直接做 tokenizer；文本入口依赖 `tools/qwen_text_cli.py`。
- C++ runtime 当前采样是 greedy，`runtime_config.json` 中 temperature/top-k/top-p 还没有接入。
- prefill engine 是固定 shape，短 prompt 通过 padding 加 `last_token_index` 解决最后 logits 位置问题。
- KV cache 由 runtime 分配和持有，plugin 只读写指针，不负责申请/释放。
- K cache 存 RoPE 后的 K，V cache 存原始 V。decode attention 读取的就是这个约定。
- RMSNorm 当前是 TensorRT 原生层组合，不是正式 plugin；`plugins/rmsnorm_kernel.cu` 不能当作活跃路径证据。
