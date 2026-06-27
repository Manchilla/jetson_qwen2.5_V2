# Benchmark Report

生成时间：2026-06-27T10:54:23+08:00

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
  "latency_ms_mean": 17172.782584099787,
  "latency_ms_median": 17167.535677499927,
  "latency_ms_min": 17161.498301000393,
  "latency_ms_max": 17220.65922799993,
  "tokens_per_second": 14.907301566187916,
  "torch_cuda_peak_allocated_mb": 0.58056640625,
  "engine_size_mb": 1551.121753692627
}
```

- tegrastats peak RAM: 4319/7620 MB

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
  "latency_ms_mean": 267.7318196599663,
  "latency_ms_median": 267.73598349973327,
  "latency_ms_min": 267.05714400031866,
  "latency_ms_max": 268.4373029997005,
  "tokens_per_second": 3.734990044521198,
  "torch_cuda_peak_allocated_mb": 28.580078125,
  "engine_size_mb": 1541.3054084777832
}
```

- tegrastats peak RAM: 4107/7620 MB
