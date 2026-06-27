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
| 1 | `22f5938` | AWQLinearPlugin decode GEMV, one output column per block | 14.90355986347245 | 3.665004476746727 | 4317/7620 MB | 4203/7620 MB | 1541.3054084777832 | Regressed decode; next iteration should reduce GEMV launch/block overhead |
| 2 | `a9f3bf3` | INT4 unpack vectorized by packed 8-output GEMV block | 14.911332407696248 | 14.664253672326808 | 4297/7620 MB | 4066/7620 MB | 1541.3054084777832 | Large decode gain from reducing GEMV block count and reusing packed qweight/qzero loads |
| 3 | `161d087` | Cache decode qzeros/scales in shared memory per AWQ group | 14.909327306257477 | 11.310956283967124 | 4302/7620 MB | 4192/7620 MB | 1541.3054084777832 | Regressed decode; per-group barriers cost more than cached global loads |
| 4 | `17c9989` | DecodeAttentionPlugin q vector cache and total_len shared memory sizing | 14.914240596819003 | 14.654854137901658 | 4300/7620 MB | 4167/7620 MB | 1541.3054084777832 | Roughly neutral vs step 2; q cache/shared sizing did not improve end-to-end decode |
| 5 | `1bfa575` | Remove RoPEKVCacheUpdatePlugin device-to-device cudaMemcpy workspace | 14.90842637473969 | 14.793147574278496 | 4296/7620 MB | 4180/7620 MB | 1541.3053169250488 | Best decode so far; direct q_rope output and in-place KV cache update reduce plugin overhead |
| 6 | `bb053c0` | Benchmark on non-default CUDA stream with event timing and one final sync | 14.906529156129961 | 15.148928499518163 | 4314/7620 MB | 4093/7620 MB | 1541.3053169250488 | Measurement harness now avoids per-iteration CPU-GPU synchronize; latency is CUDA event time |
| 7 | `1073fd9` | Verify reusable benchmark input/output/KV buffers | 14.897287817060285 | 15.138704146990817 | 4328/7620 MB | 4105/7620 MB | 1541.3053169250488 | `bindings_reused=true`; engine rebuild skipped after Jetson builder was killed because this step only changes benchmark harness metadata |
| 8 | `7ed7ce5` | Enforce fixed decode input shape in benchmark | 14.906094843137184 | 15.186235201764037 | 4315/7620 MB | 4139/7620 MB | 1541.3053169250488 | Final run: `bindings_reused=true`, `fixed_decode_shape=true`; decode input_ids is static `(1, 1)` |
