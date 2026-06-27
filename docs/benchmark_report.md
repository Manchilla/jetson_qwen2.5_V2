# Benchmark Report

生成时间：2026-06-27T12:28:35+08:00

## 验收配置

- batch_size: 1
- context: 使用 plan metadata 中的 context_tokens
- weight: AWQ INT4 W4A16 plugin
- activation: FP16

## KV Cache Smoke

```text
kv_cache_bytes_per_tensor=14680064
kv_cache_total_bytes=29360128
cuda_allocation_ok=true
```

## Prefill Benchmark

```json
{
  "engine": "/home/ubuntu/deploy/jetson_qwen25_trt_awq/plans/qwen2_5_1_5b_awq_prefill.plan",
  "kind": "prefill",
  "batch_size": 1,
  "context_tokens": 256,
  "input_seq_len": 256,
  "weight_quantization": "awq_int4_w4a16_plugin",
  "activation_dtype": "fp16",
  "engine_kind": "qwen_prefill_awq_plugin",
  "is_final_qwen_engine": true,
  "iterations": 10,
  "warmup": 3,
  "latency_ms_mean": 17175.79765625,
  "latency_ms_median": 17178.0546875,
  "latency_ms_min": 17166.171875,
  "latency_ms_max": 17181.046875,
  "tokens_per_second": 14.906094843137184,
  "torch_cuda_peak_allocated_mb": 0.58056640625,
  "engine_size_mb": 1551.121753692627,
  "bindings_reused": true,
  "fixed_decode_shape": false
}
```

- tegrastats peak RAM: 4315/7620 MB

## Decode Benchmark

```json
{
  "engine": "/home/ubuntu/deploy/jetson_qwen25_trt_awq/plans/qwen2_5_1_5b_awq_decode.plan",
  "kind": "decode",
  "batch_size": 1,
  "context_tokens": 256,
  "input_seq_len": 1,
  "weight_quantization": "awq_int4_w4a16_plugin",
  "activation_dtype": "fp16",
  "engine_kind": "qwen_decode_awq_plugin",
  "is_final_qwen_engine": true,
  "iterations": 50,
  "warmup": 10,
  "latency_ms_mean": 65.83753463745117,
  "latency_ms_median": 65.81582641601562,
  "latency_ms_min": 65.54083251953125,
  "latency_ms_max": 66.05219268798828,
  "tokens_per_second": 15.186235201764037,
  "torch_cuda_peak_allocated_mb": 28.580078125,
  "engine_size_mb": 1541.3053169250488,
  "bindings_reused": true,
  "fixed_decode_shape": true
}
```

- tegrastats peak RAM: 4139/7620 MB
