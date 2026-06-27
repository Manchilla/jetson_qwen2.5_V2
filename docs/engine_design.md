# TensorRT Engine 设计记录

任务书要求两个 engine：

- `plans/qwen2_5_1_5b_awq_prefill.plan`
- `plans/qwen2_5_1_5b_awq_decode.plan`

PrefillEngine：

- 输入：
  - `input_ids: [1, S]`
  - `position_ids: [1, S]`
  - K/V Cache 指针或张量
  - `past_len = 0`
- 输出：
  - `logits_last: [1, vocab_size]`
- profile：
  - min S = 1
  - opt S = 256
  - max S = 1024

DecodeEngine：

- 输入：
  - `input_ids: [1, 1]`
  - `position_ids: [1, 1]`
  - K/V Cache 指针或张量
  - `past_len = current_len`
- 输出：
  - `logits: [1, vocab_size]`
- profile：
  - min S = 1
  - opt S = 1
  - max S = 1

当前实现状态：

- `engine/build_prefill_engine.py` 和 `engine/build_decode_engine.py` 可以在 WSL 与 Jetson 上生成 TensorRT smoke plan。
- smoke plan 的 metadata 明确标记：
  - `engine_kind = smoke_constant_logits`
  - `is_final_qwen_engine = false`
- smoke plan 仅用于验证 TensorRT builder、序列化、脚本和部署路径，不代表最终 Qwen 推理正确性。

后续实现重点：

1. 在 `engine/awq_weight_loader.py` 解析 AWQ `qweight/scales/qzeros`。
2. 在 `engine/qwen_layer_builder.py` 构建 28 层 Qwen decoder。
3. 接入 `RMSNormPlugin`。
4. 接入 `AWQLinearPlugin`，在 kernel 内执行 INT4 unpack、group-wise dequant 和 W4A16 GEMM/GEMV。
5. 接入 `RoPEKVCacheUpdatePlugin`。
6. 接入 `DecodeAttentionPlugin`，实现 GQA 映射和 `softmax(QK^T)V`。
7. 使用 reference 输出做 logits/top-k/token 正确性对比。
