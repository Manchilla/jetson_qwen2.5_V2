# AWQ 量化流程记录

阶段 2 中模型下载已跳过，模型由用户放置在：

```text
model/Qwen2___5-1___5B-Instruct/
```

AWQ 校准数据：

```text
data/awq_calibration_seed.jsonl
```

校准文本准备：

```bash
source /home/manchill/trt_env/bin/activate
python tools/prepare_calibration.py \
  --config configs/model_config.json \
  --input data/awq_calibration_seed.jsonl \
  --output reference/outputs/awq_calibration_text.jsonl
```

量化：

```bash
source /home/manchill/trt_env/bin/activate
python tools/quant_awq.py \
  --config configs/model_config.json \
  --calibration data/awq_calibration_seed.jsonl \
  --output-dir models/awq_qwen2.5_1.5b \
  --w-bit 4 \
  --q-group-size 128 \
  --version GEMM \
  --max-calib-samples 128 \
  --max-calib-seq-len 512 \
  --n-parallel-calib-samples 1
```

验证：

```bash
python tools/inspect_weights.py --model-dir models/awq_qwen2.5_1.5b
python tools/validate_awq_linear.py --awq-model-dir models/awq_qwen2.5_1.5b
```

注意：

- `awq` 包导入时会提示 AutoAWQ 已废弃，这是包自身状态，不影响当前脚本调用。
- 当前尚未执行完整 AWQ 量化，因为这一步耗时较长且会生成大文件；脚本入口已准备好。
