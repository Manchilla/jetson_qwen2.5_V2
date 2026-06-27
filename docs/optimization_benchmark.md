# Stage 13 Optimization Benchmark

Baseline commit: `1692979 baseline: capture stage 13 jetson awq trt state`

Benchmark command:

```bash
bash benchmark/bench_memory.sh docs/benchmark_report.md
```

Configuration:

- batch_size: 1
- context_tokens: 256
- weight: AWQ INT4 W4A16 plugin
- activation: FP16
- prefill plan: `plans/qwen2_5_1_5b_awq_prefill.plan`
- decode plan: `plans/qwen2_5_1_5b_awq_decode.plan`

## Results

| Step | Commit | Optimization | Prefill tok/s | Decode tok/s | Prefill peak RAM | Decode peak RAM | Decode engine MB | Notes |
|---|---|---|---:|---:|---|---|---:|---|
| 0 | `1692979` | Baseline split RoPEKV + DecodeAttention plugins | 14.907301566187916 | 3.734990044521198 | 4319/7620 MB | 4107/7620 MB | 1541.3054084777832 | Current verified stage-13 state |
