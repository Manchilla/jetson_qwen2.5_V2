# 编程过程记录

## 2026-06-25

### 当前输入

- 模型已存在：`model/Qwen2___5-1___5B-Instruct/`
- Reference 提示词：`data/reference_prompts.jsonl`
- AWQ 校准集：`data/awq_calibration_seed.jsonl`
- 用户要求：按任务书编程，阶段 2 的模型下载跳过；记录过程和问题；关键代码和关键流程加注释；性能验收暂不做要求。

### 已完成

1. 盘点工程目录。
2. 验证模型配置与任务书参数一致：
   - `num_hidden_layers = 28`
   - `hidden_size = 1536`
   - `intermediate_size = 8960`
   - `num_attention_heads = 12`
   - `num_key_value_heads = 2`
   - `rope_theta = 1000000.0`
3. 建立任务书要求的工程目录骨架。
4. 新增基础配置：
   - `configs/model_config.json`
   - `configs/runtime_config.json`
   - `configs/build_config.json`
5. 新增 PC/WSL 工具：
   - `reference/run_hf_reference.py`
   - `tools/prepare_calibration.py`
   - `tools/quant_awq.py`
   - `tools/inspect_weights.py`
   - `tools/validate_awq_linear.py`
   - `tools/export_test_inputs.py`
   - `reference/compare_tensors.py`
6. 新增同步、Jetson 环境检查、构建和运行脚本。
7. 新增 C++/CUDA runtime 与 plugin smoke 骨架。
8. 新增 TensorRT prefill/decode smoke engine builder。
9. WSL 本地验证：
   - Python 脚本语法检查通过。
   - `tools/prepare_calibration.py` smoke 通过。
   - `tools/inspect_weights.py` 可读取 HF safetensors。
   - `reference/run_hf_reference.py --limit 1 --max-new-tokens-override 4` 通过。
   - CMake/CUDA 编译 `qwen_trt_plugins`、`qwen_trt_cli`、`bench_memory_smoke` 通过。
   - `bench_memory_smoke` 可成功分配 KV Cache。
   - TensorRT prefill/decode smoke plan 可在 WSL 生成。
10. Jetson 验证：
   - `scripts/setup_jetson_env.sh` 通过。
   - `scripts/build_plugins_jetson.sh` 通过。
   - `scripts/build_runtime_jetson.sh` 通过。
   - `build/benchmark/bench_memory_smoke` 通过。
   - `build/app/qwen_trt_cli --prompt "hello from jetson"` 通过。
   - `scripts/build_prefill_engine_jetson.sh` 通过。
   - `scripts/build_decode_engine_jetson.sh` 通过。

### 需要注意的问题

1. 当前工程不是 Git 仓库。
2. WSL `trt_env` TensorRT Python 版本为 10.12，而 Jetson TensorRT 为 10.3。最终 engine 必须在 Jetson 上构建，不能直接复用 WSL 生成的 plan。
3. Jetson 端 `nvcc` 不在默认 PATH，脚本需要显式加入 `/usr/local/cuda/bin`。
4. Jetson 端没有安装 transformers/tokenizers/safetensors/awq；按任务书这些模型处理步骤应主要在 PC/WSL 完成。
5. 当前 TensorRT engine builder 还不是完整 Qwen decoder graph，而是 smoke plan；后续要在 `engine/qwen_layer_builder.py` 中接入 RMSNorm、AWQLinear、RoPE/KV Cache 和 DecodeAttention。
6. 当前 C++ CLI 是 runtime smoke，不具备真实文本生成能力；真实生成需要完整 TensorRT engine 和 tokenizer 接入。

### 纠偏记录：同步范围与目录结构

用户指出第 13/14 节要求按工程目录职责与阶段同步 Jetson 必要文件，而不是把整个工程根目录同步到 Jetson。已纠正：

1. 停止了正在执行的 AWQ 量化进程，避免继续生成半成品。
2. 将用户已下载模型从 `model/Qwen2___5-1___5B-Instruct/` 复制到任务书约定目录：
   - `models/hf_qwen2.5_1.5b/`
3. 将 HF 配置文件复制到 `configs/`：
   - `configs/hf_config.json`
   - `configs/hf_configuration.json`
   - `configs/hf_generation_config.json`
   - `configs/hf_tokenizer_config.json`
4. 更新 `configs/model_config.json`，后续 PC/WSL reference 与 AWQ 默认使用 `models/hf_qwen2.5_1.5b/`。
5. 重写 `scripts/sync_to_jetson.sh` 为白名单 staging 同步，只同步 Jetson 必需内容：
   - `configs/`
   - `models/awq_qwen2.5_1.5b/`
   - `models/tokenizer/`
   - `engine/`
   - `plugins/`
   - `runtime/`
   - `app/CMakeLists.txt`
   - `app/main.cpp`
   - `benchmark/`
   - Jetson 侧 build/run/setup 脚本
   - `CMakeLists.txt`
   - `README.md`
6. 不再同步以下 PC/WSL-only 内容：
   - 原始 `model/`
   - `models/hf_qwen2.5_1.5b/`
   - `data/`
   - `reference/`
   - `tools/`
   - PDF 任务书
   - `build/`
   - Python cache

### 阶段 6：PC RTX2060 FP16 TensorRT baseline

用户将阶段 6 调整为在 PC RTX2060 6GB 上验证 FP16 baseline，主要目标是验证 TensorRT 图设计。已完成：

1. 新增 `engine/build_fp16_pc_engine.py`，生成 `plans/fp16_pc_engine.plan`。
2. 新增/完善真实 Qwen TensorRT 图：
   - `engine/network_builder.py`
   - `engine/qwen_layer_builder.py`
   - `engine/weight_loader.py`
   - `engine/awq_weight_loader.py`
   - `engine/plugin_loader.py`
3. `network_builder.build_network(mode="fp16" | "prefill" | "decode")` 已按阶段要求设计：
   - `fp16` 和 `prefill` 使用 full causal attention。
   - `decode` 保留 KV-cache/plugin attention 分支，后续阶段实现。
4. 按 batch=1、seq_len=32、FP16 only 主干构建完整 28 层 engine。
5. 新增验证脚本：
   - `engine/run_fp16_pc_engine.py`
   - `engine/validate_fp16_pc_engine.py`
   - `engine/generate_fp16_pc.py`

排查和修复：

1. 发现 Qwen2 RoPE 不能使用相邻维度配对，已修正为 first-half/second-half `rotate_half` 语义。
2. 发现 TensorRT RMSNorm square/reduce 仍可能选择 FP16，遇到 2000+ residual outlier 时平方溢出，导致 norm 输出归零。已显式为 RMSNorm 内部 square/reduce/sqrt/recip/mul 设置 FP32 precision 和 output type。
3. 将 decoder 主干 Linear、attention context、residual、SwiGLU 输出保持为 FP16，以匹配 HF FP16；RMSNorm reduction、attention score/softmax、final logits 保留必要 FP32。

验收结果：

1. 1/3/4 层 hidden-state 对齐通过，top10 一致。
2. 完整 engine 构建成功：
   - `plans/fp16_pc_engine.plan`
   - TensorRT 构建峰值约 CPU 5888 MiB、GPU 5923 MiB。
3. 完整 logits 对齐通过：
   - report：`reference/outputs/fp16_pc_engine_validation.json`
   - cosine = 0.9999756161574873
   - mean_abs_error = 0.018101587891578674
   - max_abs_error = 0.09912109375
   - top10_overlap = 10/10
4. rolling-window greedy 功能 smoke 通过：
   - report：`reference/outputs/fp16_pc_engine_generation_smoke.json`
   - max_new_tokens = 16

说明：

- exact greedy 逐 token 与 HF 不作为阶段 6 严格验收，因为第一步 logits top1/top2 极接近，FP16 舍入会导致 greedy 分叉；阶段 6 正确性以同输入 final logits cosine、误差和 top-k overlap 为准。
- 后续阶段 7/8 仍需将 `build_prefill_engine.py` 和 `build_decode_engine.py` 从 smoke builder 替换为基于 AWQ/plugin/KV-cache 的真实 engine。
