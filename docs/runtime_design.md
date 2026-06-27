# Runtime 设计记录

当前 runtime 采用任务书要求的模块划分：

- `KVCacheManager`：负责 `cudaMalloc/cudaFree`、K/V Cache 指针和 `current_len/past_len` 生命周期。
- `TensorRTEngineRunner`：负责 plan 文件加载；后续扩展为 TensorRT runtime/context/binding/enqueueV3。
- `Sampler`：当前实现 greedy top-1。
- `Streamer`：负责流式输出。
- `LLMRuntime`：负责串联 tokenizer、prefill、decode、sampler、stop 和 streamer。

当前实现状态：

- 已完成 C++/CUDA 编译链路验证。
- 已完成 KV Cache 分配 smoke。
- 已完成 CLI 参数与 streaming smoke。
- 真实 TensorRT enqueueV3 推理尚未接入。

后续真实推理流程：

1. 加载 `libqwen_trt_plugins.so`。
2. 反序列化 `PrefillEngine.plan` 和 `DecodeEngine.plan`。
3. tokenizer 将 prompt 编码为 `input_ids` 和 `position_ids`。
4. `KVCacheManager` 分配 `[28, 1, 2, 1024, 128]` FP16 K/V Cache。
5. PrefillEngine 写入 prompt K/V Cache，输出 `logits_last`。
6. greedy sampler 选择第一个 decode token。
7. DecodeEngine 每轮处理 `[1, 1]` token，更新 KV Cache，输出 logits。
8. sampler/stop/streamer 完成文本输出。
