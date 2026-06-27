# Prompt Assets

This folder contains two seed files for the Qwen2.5-1.5B Jetson deployment workflow.

- `reference_prompts.jsonl`: fixed prompts for FP16 reference generation and later correctness checks. These are small, stable, and human-readable.
- `awq_calibration_seed.jsonl`: synthetic calibration seed samples for AWQ W4A16 experiments. These are not training data; they are representative inputs used to expose activation distributions during quantization.

Recommended first run:

```text
reference:
  batch_size = 1
  max_prompt_len <= 1024
  do_sample = false
  save logits top-k and generated text

calibration:
  samples = 128
  max_calib_seq_len = 512 or 1024
  batch_size = 1
  use tokenizer.apply_chat_template(...)
```

The two files serve different purposes:

- Reference prompts are the correctness anchor.
- Calibration prompts are the quantization distribution anchor.
