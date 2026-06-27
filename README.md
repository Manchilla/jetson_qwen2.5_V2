# Jetson Qwen2.5-1.5B AWQ INT4 TensorRT Prototype

本工程按任务书实现 Jetson Orin Nano 8GB 端侧 Qwen2.5-1.5B-Instruct 推理系统。

当前策略：

- 模型已由用户下载到 `model/Qwen2___5-1___5B-Instruct/`，不再执行模型下载阶段。
- PC/WSL 侧负责 reference 生成、AWQ 量化、权重检查、测试输入导出和代码开发。
- Jetson 侧负责 TensorRT/CUDA 编译、engine 构建、CLI 运行和正确性验证。
- 性能验收已纳入阶段 12；当前可运行 1-layer smoke benchmark，最终 28 层 AWQ INT4 W4A16 plugin 指标仍需完整 TensorRT plugin 接入后重新测量。

## 快速入口

```bash
source /home/manchill/trt_env/bin/activate

# 1. 生成 FP16/BF16 reference
python reference/run_hf_reference.py \
  --config configs/model_config.json \
  --prompts data/reference_prompts.jsonl \
  --output-dir reference/outputs/hf_reference

# 2. 准备 AWQ 校准文本
python tools/prepare_calibration.py \
  --config configs/model_config.json \
  --input data/awq_calibration_seed.jsonl \
  --output reference/outputs/awq_calibration_text.jsonl

# 3. 执行 AWQ 量化
python tools/quant_awq.py \
  --config configs/model_config.json \
  --calibration data/awq_calibration_seed.jsonl \
  --output-dir models/awq_qwen2.5_1.5b

# 4. 检查权重
python tools/inspect_weights.py --model-dir model/Qwen2___5-1___5B-Instruct
python tools/inspect_weights.py --model-dir models/awq_qwen2.5_1.5b

# 5. 导出 Jetson 正确性测试输入
python tools/export_test_inputs.py \
  --reference-dir reference/outputs/hf_reference \
  --output-dir reference/outputs/test_inputs
```

同步到 Jetson：

```bash
bash scripts/sync_to_jetson.sh
```

Jetson 环境检查：

```bash
ssh ubuntu@192.168.10.50 'bash ~/deploy/jetson_qwen25_trt_awq/scripts/setup_jetson_env.sh'
```

## 目录说明

- `configs/`：模型、运行时和构建配置。
- `data/`：reference prompts 与 AWQ 校准数据。
- `model/`：用户已下载的原始 HF 模型。
- `models/`：任务书约定的模型产物目录，包含 AWQ 与 tokenizer 同步产物。
- `reference/`：HF reference 生成与张量对比工具。
- `tools/`：量化、权重检查和测试输入导出工具。
- `engine/`：TensorRT network 构建脚本。
- `plugins/`：TensorRT plugin 与 CUDA kernel。
- `runtime/`：KV Cache、engine runner、sampler、streamer 和 LLM runtime。
- `app/`：CLI 入口。
- `benchmark/`：正确性和性能测试入口。
- `scripts/`：环境检查、同步、构建和运行脚本。
- `docs/`：环境、设计、同步、编程记录和 benchmark 文档。
