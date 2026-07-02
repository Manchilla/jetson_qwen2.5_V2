# Runtime 设计记录

本文根据当前工程状态说明 runtime 的作用、已经实现的代码、运行推理时每个模块发挥的作用，以及仍然缺失的 tokenizer/text decode 能力。

需要先明确一个边界：当前仓库里有两套“运行”相关代码。

- Python benchmark runner：`benchmark/run_trt_benchmark.py`，当前真正执行 TensorRT `execute_async_v3` 的脚本，用于 prefill/decode plan 的性能测试。
- C++ runtime/CLI：`runtime/` 和 `app/`，当前已经能执行 token id 级真实推理：加载 plugin、反序列化 prefill/decode engine、绑定 KV cache、执行 prefill、执行 decode loop，并输出生成的 token ids。

当前仍未完成的是 tokenizer 与文本 decode，所以它还不是完整的自然语言聊天程序。

## 1. runtime 在整个系统中的作用

engine 构建阶段会生成 TensorRT plan：

```text
engine/build_prefill_engine.py -> plans/qwen2_5_1_5b_awq_prefill.plan
engine/build_decode_engine.py  -> plans/qwen2_5_1_5b_awq_decode.plan
```

runtime 的职责不是重新构图，也不是重新量化权重，而是在推理时把这些 plan 和输入输出 buffer 组织起来：

```text
用户 prompt
  |
  v
tokenizer 编码 input_ids
  |
  v
KVCacheManager 分配并维护 K/V Cache
  |
  v
Prefill TensorRT engine 处理完整 prompt
  |
  v
Sampler 选择第一个新 token
  |
  v
Decode TensorRT engine 循环处理每个新 token
  |
  v
Streamer 流式输出文本
```

换句话说，runtime 是“推理调度器”。它要负责以下事情：

- 读取 runtime 配置，例如 engine 路径、plugin 路径、tokenizer 路径、采样参数、停止条件。
- 加载 TensorRT plugin 动态库，保证自定义 plugin 可以反序列化。
- 反序列化 prefill/decode plan，创建 execution context。
- 分配 input/output/KV cache GPU buffer。
- 绑定 TensorRT input/output tensor 地址。
- 执行 prefill，把 prompt 信息转换为 logits，并通过 `RoPEKVCacheUpdatePlugin` 写入 prompt KV Cache。
- 执行 decode loop，维护 `current_len/past_len`。
- 调用 sampler 选择 token。
- 调用 tokenizer 解码 token，并用 streamer 输出。

## 2. 当前代码状态

当前 C++ runtime 已经不是 scaffold，而是 token id 级真实推理 runtime。

已完成：

- `qwen_trt_cli` 命令行入口。
- `RuntimeOptions` 传入 `runtime_config`、`input_ids` 和 `max_new_tokens`。
- `KVCacheManager` 分配 K/V cache 显存。
- `Streamer` 将字符串刷到 stdout。
- `Sampler` 提供 greedy top-1 的基础函数。
- `TensorRTEngineRunner` 能读取 `.plan`、创建 TensorRT runtime、反序列化 engine、创建 execution context、设置 tensor address，并调用 `enqueueV3()`。
- `LLMRuntime` 能解析 `configs/runtime_config.json` 中的核心字段，加载 `build/plugins/libqwen_trt_plugins.so`。
- prefill engine 能接收每层 KV cache binding，并通过 `RoPEKVCacheUpdatePlugin` 写入 prompt K/V。
- decode engine 能接收 runtime `past_len` binding，并读取/追加同一套 KV cache。
- C++ CLI 可以用 `--input-ids` 手动输入 256 个 token ids，完成 prefill + decode 并输出 token ids。
- `benchmark/run_trt_benchmark.py` 能执行 TensorRT prefill/decode plan 做性能 benchmark。

尚未完成：

- C++ runtime 尚未接入 tokenizer。
- `--prompt` 参数当前不会被编码成 token ids；需要传 `--input-ids`。
- 输出端只打印 token ids，还不会 decode 成文本。
- 当前 prefill engine 是固定 shape，要求输入 token id 数量正好等于 engine 的 `seq_len`，当前为 256。
- sampler 只有 greedy，还没有实现 temperature/top-k/top-p。

因此，当前真实推理入口是 C++ CLI，真实性能测试入口仍主要是 Python benchmark runner。两者都执行 TensorRT engine，但用途不同：CLI 验证端到端 token-id 推理，benchmark runner 用固定输入和迭代次数测 latency/tokens/s。

## 3. 运行时模块与作用

### 3.1 `app/main.cpp`

位置：`app/main.cpp`

当前作用：

- 解析命令行参数：
  - `--runtime-config`
  - `--prompt`
  - `--input-ids`
  - `--max-new-tokens`
- 构造 `RuntimeOptions`。
- 调用 `LLMRuntime::generate(options)`。

当前代码：

```cpp
RuntimeOptions options;
options.runtime_config = arg_value(argc, argv, "--runtime-config", "configs/runtime_config.json");
options.prompt = arg_value(argc, argv, "--prompt", "简单介绍一下 Jetson Orin Nano。");
options.input_ids = parse_input_ids(arg_value(argc, argv, "--input-ids", ""));
options.max_new_tokens = std::stoi(arg_value(argc, argv, "--max-new-tokens", ""));

LLMRuntime runtime;
return runtime.generate(options);
```

在真实推理中，它仍然应该保持很薄，只负责 CLI 参数进入 runtime，不直接操作 TensorRT、KV Cache 或 tokenizer。

### 3.2 `configs/runtime_config.json`

位置：`configs/runtime_config.json`

当前作用：

- 记录 max sequence、max new tokens、prefill/decode engine 路径、plugin library、tokenizer 路径、sampling 和 stop 配置。
- 当前 C++ `LLMRuntime` 已读取其中的核心路径和尺寸字段：`max_seq_len`、`max_new_tokens`、`batch_size`、`plugin_library`、`prefill_engine_path`、`decode_engine_path`。
- `tokenizer_dir`、完整 sampling 和 stop 配置后续还需要接入更完整的 JSON 解析。

关键字段：

```json
{
  "max_seq_len": 1024,
  "max_new_tokens": 128,
  "batch_size": 1,
  "prefill_engine_path": "plans/qwen2_5_1_5b_awq_prefill.plan",
  "decode_engine_path": "plans/qwen2_5_1_5b_awq_decode.plan",
  "plugin_library": "build/plugins/libqwen_trt_plugins.so",
  "sampling": {
    "mode": "greedy"
  },
  "stop": {
    "eos_token_ids": [151645, 151643]
  }
}
```

### 3.3 `LLMRuntime`

位置：

- `runtime/llm_runtime.h`
- `runtime/llm_runtime.cpp`

当前作用：

- 读取 `RuntimeOptions`。
- 从 `runtime_config` 中解析 engine/plugin 路径。
- 使用 `dlopen(..., RTLD_NOW | RTLD_GLOBAL)` 加载 plugin 动态库。
- 创建并加载 `TensorRTEngineRunner prefill/decode`。
- 检查 engine shape：prefill 固定 `[1, 256]`，decode 固定 `[1, 1]`。
- 创建 `KVCacheManager`：

```cpp
KVCacheManager cache(/*layers=*/28, /*batch=*/1, /*kv_heads=*/2, /*max_seq_len=*/1024, /*head_dim=*/128);
```

- 调用 `cache.allocate()` 分配 K/V cache。
- 把 `input_ids` 拷贝到 GPU。
- 绑定 prefill 的 `input_ids`、`logits_last` 和每层 cache binding。
- 执行 prefill `enqueueV3()`。
- `cache.set_current_len(prefill_seq_len)`，把 prompt 长度记录为当前历史长度。
- 把 prefill logits 拷回 host，用 greedy sampler 得到第一个新 token。
- 绑定 decode 的 `input_ids`、`past_len`、`logits_last` 和每层 cache binding。
- 循环执行 decode，每步把当前 token 和 `past_len` 拷到 GPU，执行 engine，更新 `cache.current_len()`，输出 token id。

当前 `LLMRuntime` 的实际调度可以概括为：

```text
parse runtime_config
load plugin library
load prefill/decode engines
allocate KV cache and IO buffers
run prefill
sample first token
while not stopped:
  run decode
  sample next token
stream decoded text
update current_len
```

其中 `load tokenizer` 和 `stream decoded text` 还未实现；当前 stream 的是 token id。

### 3.4 `KVCacheManager`

位置：

- `runtime/kv_cache_manager.h`
- `runtime/kv_cache_manager.cpp`

当前作用：

- 保存 KV cache 的模型维度：
  - `layers`
  - `batch`
  - `kv_heads`
  - `max_seq_len`
  - `head_dim`
- 分别分配 K cache 和 V cache：

```cpp
cudaMalloc(&k_cache_, bytes)
cudaMalloc(&v_cache_, bytes)
```

- 维护 `current_len_`，并提供：
  - `current_len()`
  - `past_len()`
  - `set_current_len()`
  - `advance()`
- 析构时释放 GPU buffer。

当前 cache 大小公式：

```cpp
layers * batch * kv_heads * max_seq_len * head_dim * sizeof(half)
```

对 Qwen2.5-1.5B 当前配置：

```text
layers = 28
batch = 1
kv_heads = 2
max_seq_len = 1024
head_dim = 128
dtype = FP16
```

单个 K 或 V cache：

```text
28 * 1 * 2 * 1024 * 128 * 2 bytes = 14,680,064 bytes
```

K+V 总共：

```text
29,360,128 bytes，约 28 MiB
```

真实推理中，`KVCacheManager` 还需要补充按层偏移 helper，例如：

```cpp
void* layer_k_cache(int layer_idx);
void* layer_v_cache(int layer_idx);
```

这部分当前已经实现。原因是 prefill/decode engine 的 binding 都是每层一个：

```text
layer0_k_cache, layer0_v_cache, ..., layer27_k_cache, layer27_v_cache
```

而 `KVCacheManager` 分配的是包含全部层的连续大 buffer。runtime 通过 `bind_cache()` 把每个 binding 指向对应层的 cache slice。

### 3.5 `TensorRTEngineRunner`

位置：

- `runtime/trt_engine_runner.h`
- `runtime/trt_engine_runner.cpp`

当前作用：

- 保存 plan 路径。
- `load()` 读取 plan 文件，创建 TensorRT runtime，反序列化 engine，并创建 execution context：

```cpp
std::ifstream f(plan_path_, std::ios::binary);
runtime_ = nvinfer1::createInferRuntime(logger());
engine_ = runtime_->deserializeCudaEngine(plan.data(), plan.size());
context_ = engine_->createExecutionContext();
```

它现在是 TensorRT engine 的 C++ 执行封装，负责：

- 读取 `.plan` 文件并 `deserializeCudaEngine()`。
- 创建 execution context。
- 查询 tensor 名称、shape、dtype、input/output 模式。
- 为 `input_ids`、`past_len`、`logits_last`、KV cache bindings 设置地址。
- 在 CUDA stream 上调用 `enqueueV3()`。

plugin library 的加载由 `LLMRuntime` 在创建 runner 前完成。

### 3.6 `Sampler`

位置：

- `runtime/sampler.h`
- `runtime/sampler.cpp`

当前作用：

- 实现 greedy top-1：

```cpp
int64_t Sampler::greedy(const std::vector<float>& logits) const {
  auto it = std::max_element(logits.begin(), logits.end());
  return static_cast<int64_t>(std::distance(logits.begin(), it));
}
```

真实推理中，sampler 接收 `logits_last`，输出下一个 token id。当前只支持 greedy，后续如果要支持配置里的 `temperature/top_k/top_p`，需要扩展 sampler。

### 3.7 `Streamer`

位置：

- `runtime/streamer.h`
- `runtime/streamer.cpp`

当前作用：

- `write()` 将字符串写到 stdout 并 flush。
- `finish()` 输出换行。

真实推理中，streamer 应该接收 tokenizer 解码出的增量文本，用于流式打印生成结果。它不应该参与采样、KV cache 或 TensorRT 执行。

### 3.8 `benchmark/run_trt_benchmark.py`

位置：`benchmark/run_trt_benchmark.py`

当前作用：

- 当前实际执行 TensorRT plan 的 benchmark 入口。
- 加载 plugin library。
- 反序列化 engine。
- 创建 execution context。
- 分配 CUDA tensor。
- 调用 `context.set_tensor_address()`。
- 调用 `context.execute_async_v3()`。
- 记录 latency、tokens/s、peak memory、engine size、binding 是否复用。

prefill benchmark：

```text
input_ids: [1, 256]
output: logits_last
```

decode benchmark：

```text
input_ids: [1, 1]
past_len: [1]
layer*_k_cache/layer*_v_cache: torch.zeros(...)
output: logits_last
```

需要注意：decode benchmark 当前给 KV cache inputs 绑定的是 zero tensor，所以它是插件和 engine 的性能 smoke，不是基于 prompt KV Cache 的正确生成验证。

## 4. TensorRT engine 与 plugin 在 runtime 中的角色

### 4.1 prefill engine

由 `engine/build_prefill_engine.py` 构建。

当前 prefill engine：

- 输入：`input_ids` 和每层 `layer*_k_cache/layer*_v_cache`
- 输出：`logits_last`
- attention 路径：full causal attention
- Linear 路径：`weight_source="awq_plugin"` 时使用 `AWQLinearPlugin`
- 不输出每层 K/V
- 通过 `RoPEKVCacheUpdatePlugin` 把每层 prompt K/V 写入 runtime 的 KV Cache

它当前可以用于：

- 测 prefill latency 和 tokens/s。
- 基于完整 prompt 算出第一个新 token 的 logits。
- 为后续 decode 准备 prompt KV Cache。

### 4.2 decode engine

由 `engine/build_decode_engine.py` 构建。

当前 decode engine：

- 输入：
  - `input_ids: [1, 1]`
  - `past_len: [1]`
  - 每层 `layer*_k_cache`
  - 每层 `layer*_v_cache`
- 输出：`logits_last`
- Linear 路径：`AWQLinearPlugin`
- attention 路径：
  - `RoPEKVCacheUpdatePlugin`
  - `DecodeAttentionPlugin`
- `past_len` 是 runtime input binding；plugin field 中的 `past_len` 只是 fallback/static 默认值。

decode engine 的语义是：

```text
假设 cache[0..past_len-1] 已经包含历史 token K/V
当前 token 计算 K/V 并写入 cache[past_len]
当前 Q 读取 cache[0..past_len] 做 attention
输出 logits_last
```

在 C++ runtime 中，prompt KV Cache 已由 prefill 写入，所以 decode 读取的是 prompt-aware 的同一套 cache。Python decode benchmark 为了测单 engine 性能仍然会用 synthetic/zero cache，因此 benchmark 输出不等价于自然语言生成质量。

### 4.3 plugin library

位置：`build/plugins/libqwen_trt_plugins.so`

runtime 必须在反序列化含 plugin 的 TensorRT plan 前加载这个动态库。否则 TensorRT runtime 找不到 plugin creator，engine 不能正常反序列化或执行。

当前工程中的关键 plugin：

- `AWQLinearPlugin`
  - prefill/decode 都会用到。
  - 负责 AWQ INT4 packed weight + FP16 activation 的 Linear。
- `RoPEKVCacheUpdatePlugin`
  - prefill/decode 都会用到。
  - 输出 `q_rope` 和 `k_rope`。
  - prefill 时一次写入整段 prompt K/V cache。
  - decode 时根据 runtime `past_len` 追加当前 token K/V cache。
- `DecodeAttentionPlugin`
  - decode 路径使用。
  - 读取 K/V cache，完成单 token decode attention。

## 5. 当前 C++ CLI 运行流程

当前运行：

```bash
scripts/run_cli_jetson.sh
```

实际流程是：

```text
app/main.cpp
  -> 解析 --runtime-config、--input-ids、--max-new-tokens
  -> LLMRuntime::generate()
     -> 解析 runtime_config
     -> dlopen plugin library
     -> 反序列化 prefill/decode TensorRT plan
     -> 创建 KVCacheManager
     -> 绑定 prefill input/output/KV cache
     -> prefill enqueueV3()
     -> greedy 采样第一个 token
     -> 绑定 decode input/past_len/output/KV cache
     -> decode loop enqueueV3()
     -> Streamer 输出 token ids
     -> 返回
```

当前不会执行：

- tokenizer 编码
- token 解码

所以 C++ CLI 当前用于验证 token-id 级真实推理，而不是最终自然语言文本生成。

## 6. 当前 Python benchmark 运行流程

当前 benchmark：

```bash
python3 benchmark/run_trt_benchmark.py \
  --engine plans/qwen2_5_1_5b_awq_prefill.plan \
  --kind prefill

python3 benchmark/run_trt_benchmark.py \
  --engine plans/qwen2_5_1_5b_awq_decode.plan \
  --kind decode
```

流程是：

```text
load_plugin_library()
deserialize_cuda_engine()
create_execution_context()
allocate torch CUDA tensors
set_tensor_address()
execute_async_v3() warmup
execute_async_v3() benchmark iterations
record latency/tokens_per_second/peak memory
```

对于 decode benchmark，除 `past_len` 外，所有非 `input_ids` 的输入都会被分配为 zero tensor：

```python
bindings[name] = torch.zeros(shape, device="cuda", dtype=dtype)
```

所以当前 decode benchmark 能说明：

- decode plan 可以反序列化。
- plugin 可以执行。
- fixed decode shape `[1, 1]` 可以运行。
- 当前 kernel 和 binding 复用下的性能表现。

它不能说明：

- prompt KV Cache 已经被正确填充。
- decode 输出已经和 HF prompt-aware generation 对齐。

## 7. 目标端到端推理流程

真实推理应该按下面流程补齐：

```text
1. CLI 读取 prompt 和 runtime_config
2. runtime 解析 runtime_config
3. 加载 libqwen_trt_plugins.so
4. 反序列化 prefill plan 和 decode plan
5. 加载 tokenizer
6. tokenizer 将 prompt 编码为 input_ids
7. KVCacheManager 分配 K/V cache
8. Prefill engine 执行完整 prompt
9. Prefill 阶段通过 `RoPEKVCacheUpdatePlugin` 写入 prompt K/V cache
10. Prefill 输出 logits_last
11. Sampler 采样第一个新 token
12. Decode loop:
    - 把当前 token 写入 decode input_ids
    - 绑定每层 k_cache/v_cache slice
    - 执行 decode engine
    - Decode plugin 追加当前 token K/V
    - Decode attention 读取历史 K/V
    - 输出 logits_last
    - Sampler 采样下一个 token
    - Streamer 输出新增文本
    - KVCacheManager advance(1)
13. 遇到 eos 或 max_new_tokens 后停止
```

其中 tokenizer encode/decode 是当前缺口；第 8 到第 12 步的 token-id 级推理链路已经跑通。

## 8. KV Cache 与 runtime binding 的关系

prefill/decode engine 的每层 cache 输入形如：

```text
layer0_k_cache: [kv_heads, max_seq_len, head_dim]
layer0_v_cache: [kv_heads, max_seq_len, head_dim]
...
layer27_k_cache
layer27_v_cache
```

而 `KVCacheManager` 当前分配的是两块连续大 buffer：

```text
k_cache: [layers, batch, kv_heads, max_seq_len, head_dim]
v_cache: [layers, batch, kv_heads, max_seq_len, head_dim]
```

真实 runtime 在绑定 decode engine 时，需要把：

```text
layer_i_k_cache -> k_cache + layer_i_offset
layer_i_v_cache -> v_cache + layer_i_offset
```

也就是每个 TensorRT binding 指向全局 cache 的对应层 slice。

当前采用“prefill plugin 直接写外部 KV Cache”的路线。prefill engine 接收每层 cache binding，plugin 直接写入同一套 cache layout，runtime 的 cache 所有权模型与 decode 一致。

## 9. 仍需补齐的工程项

为了让 C++ runtime 从 token-id 级真实推理变成完整文本生成 runtime，需要补齐：

- tokenizer 接入，至少支持 prompt encode 和 token decode。
- 更完整的 JSON 解析，接入 sampling/stop/tokenizer_dir 等字段。
- sampler 从 greedy 扩展到配置中的 temperature/top-k/top-p。
- 端到端正确性验证：同一 prompt 下，对比 HF `use_cache=True` 的逐 token 输出。
- 稳定性能验收：区分 benchmark harness、C++ token-id runtime、自然语言 runtime。

## 10. 小结

当前 runtime 模块的定位和基本实现已经成立：

- C++ runtime：执行 token-id 级 prefill + decode + KV cache 推理。
- Python benchmark runner：固定输入下的 TensorRT plan 性能测试入口。
- prefill engine：能跑 full prompt，输出 `logits_last`，并写 prompt KV Cache。
- decode engine：能根据 runtime `past_len` 读取和追加 cache。
- 下一步关键是 tokenizer/text decode、采样策略和端到端正确性验证。
