# Stage 6 FP16 PC Engine Report

Date: 2026-06-25

## Scope

Stage 6 is implemented on the PC RTX2060 6GB as requested. The goal is to validate the TensorRT graph design before the AWQ prefill/decode engines.

Runtime constraints:

- batch_size = 1
- seq_len = 32
- max_new_tokens smoke = 16
- FP16 weights and decoder activations
- FP32 is used only where HF FP16 also promotes or where TensorRT FP16 would overflow: RMSNorm reduction, attention scores/softmax, and final logits.

## Engine Files

- `engine/build_fp16_pc_engine.py`
- `engine/network_builder.py`
- `engine/qwen_layer_builder.py`
- `engine/weight_loader.py`
- `engine/awq_weight_loader.py`
- `engine/plugin_loader.py`
- `engine/run_fp16_pc_engine.py`
- `engine/validate_fp16_pc_engine.py`
- `engine/generate_fp16_pc.py`

Main output:

- `plans/fp16_pc_engine.plan`
- `plans/fp16_pc_engine.plan.json`

## Validation

TensorRT-only run:

- report: `reference/outputs/fp16_pc_engine_case0_run.json`
- finite: true
- shape: `[1, 151936]`

HF FP16 logits comparison:

- report: `reference/outputs/fp16_pc_engine_validation.json`
- cosine: 0.9999756161574873
- mean_abs_error: 0.018101587891578674
- max_abs_error: 0.09912109375
- top10_overlap: 10/10
- passed: true

Rolling generation smoke:

- report: `reference/outputs/fp16_pc_engine_generation_smoke.json`
- max_new_tokens: 16
- passed: true

## Issues Fixed

1. RoPE pairing

   Qwen2 uses `rotate_half` semantics, pairing the first half of each head dimension with the second half. Adjacent-dimension RoPE produced finite but incorrect deeper-layer outputs.

2. RMSNorm overflow

   TensorRT selected FP16 square/reduce for RMSNorm despite FP32 casts, causing residual outlier channels to square-overflow and normalize to zero. RMSNorm internals now explicitly set FP32 precision and FP32 output types.

3. Decoder activation dtype

   Decoder projections and residual streams are kept in FP16 to match HF FP16 behavior. RMSNorm internals and attention score/softmax remain FP32 for correctness and stability.
