# 阶段状态记录

更新时间：2026-06-25

## 阶段 1：HF 模型 Reference 生成

状态：完成。

结果：

- Reference manifest：`reference/outputs/hf_reference/manifest.json`
- case 数：40
- 缺失文件：0
- prompt tokens 总数：2002
- generated tokens 总数：5226
- 已导出 Jetson 测试输入：`tests/fixtures/reference/`

## 阶段 2：AWQ INT4 量化

状态：完成。

结果：

- AWQ 输出目录：`models/awq_qwen2.5_1.5b/`
- AWQ 模型大小：约 1.1GB
- 量化配置：
  - `w_bit = 4`
  - `q_group_size = 128`
  - `version = GEMM`
  - calibration samples = 128
  - max calib seq len = 512

## 阶段 3：AWQ 权重验证

状态：完成。

结果：

- 权重 manifest：`reference/outputs/awq_weights_manifest.json`
- 验证报告：`reference/outputs/awq_weight_validation.json`
- `qweight` 数：196
- `qzeros` 数：196
- `scales` 数：196
- 28 层 × 7 个 Linear 检查通过。

## 阶段 4：同步必要文件到 Jetson

状态：完成。

结果：

- Jetson 部署目录：`/home/ubuntu/deploy/jetson_qwen25_trt_awq`
- 已同步：
  - `configs/`
  - `models/awq_qwen2.5_1.5b/`
  - `models/tokenizer/`
  - `engine/`
  - `plugins/`
  - `runtime/`
  - `app/main.cpp`
  - `benchmark/`
  - `scripts/setup_jetson_env.sh`
  - Jetson build/run 脚本
  - `tests/fixtures/reference/`
- 未同步：
  - 原始 `model/`
  - `models/hf_qwen2.5_1.5b/`
  - `data/`
  - `reference/`
  - `tools/`
  - PDF 任务书

## 阶段 5：Jetson 编译 Plugin

状态：完成。

结果：

- Jetson 编译产物：`build/plugins/libqwen_trt_plugins.so`
- 当前 plugin 库包含完整 TensorRT `IPluginV2DynamicExt` plugin 集合：
  - `AWQLinearPlugin`
  - `RoPEKVCacheUpdatePlugin`
  - `DecodeAttentionPlugin`
- TensorRT 10 上会有 V2 plugin deprecation warning，但当前工程仍使用 `IPluginV2DynamicExt`，并已完成构建、engine 序列化、runtime 反序列化与执行验证。

## 阶段 6：FP16 TensorRT Correctness Baseline

状态：完成。

实现内容：

- PC RTX2060 6GB 上完成 FP16 baseline，不在 Jetson 上执行该阶段。
- 新增完整 TensorRT Network API 构建入口：`engine/build_fp16_pc_engine.py`
- 新增共享网络构建器：`engine/network_builder.py`
  - `build_network(mode="fp16" | "prefill" | "decode")`
  - stage 6 使用 `mode="fp16"`
  - `prefill` 复用 full attention 路径
  - `decode` 保留 KV-cache/plugin 分支入口，后续阶段实现
- 完成 Qwen decoder layer builder：`engine/qwen_layer_builder.py`
  - embedding gather
  - RMSNorm
  - Q/K/V/O Linear
  - Qwen2 half-split RoPE
  - GQA repeat_kv
  - causal full attention
  - SwiGLU MLP
  - final RMSNorm + tied lm_head logits
- 完成 FP16/AWQ/plugin loader：
  - `engine/weight_loader.py`
  - `engine/awq_weight_loader.py`
  - `engine/plugin_loader.py`
- 新增执行与验证脚本：
  - `engine/run_fp16_pc_engine.py`
  - `engine/validate_fp16_pc_engine.py`
  - `engine/generate_fp16_pc.py`

构建约束：

- batch_size = 1
- seq_len = 32
- max_new_tokens smoke = 16
- FP16 权重和主干激活；RMSNorm reduction、attention scores/softmax 和 final logits 使用必要 FP32 以匹配 HF FP16 行为并避免溢出。

产物：

- 完整 FP16 PC engine：`plans/fp16_pc_engine.plan`
- metadata：`plans/fp16_pc_engine.plan.json`
- TensorRT-only 运行报告：`reference/outputs/fp16_pc_engine_case0_run.json`
- HF FP16 logits 对齐报告：`reference/outputs/fp16_pc_engine_validation.json`
- rolling-window greedy smoke：`reference/outputs/fp16_pc_engine_generation_smoke.json`

正确性结果：

- full logits shape：`[1, 151936]`
- finite：true
- cosine：0.9999756161574873
- mean_abs_error：0.018101587891578674
- max_abs_error：0.09912109375
- top10_overlap：10/10
- 验证通过阈值：cosine >= 0.98 且 mean_abs_error <= 1.0

关键修复：

- Qwen2 RoPE 必须使用 first-half/second-half 配对的 `rotate_half` 语义，不能用相邻维度成对旋转。
- TensorRT 在 RMSNorm square/reduce 上即使输入 cast FP32，也可能选择 FP16 reduce；已显式设置 RMSNorm 内部层 `precision=float32` 和 `output_type=float32`，避免 residual outlier 平方溢出导致 norm 输出归零。

## 阶段 7：Jetson 构建 AWQ PrefillEngine

状态：context=256 正式 prefill plan 已通过，并已接入 prompt KV Cache 写入。

已完成：

- `engine/build_prefill_engine.py` 已支持 `--weight-source awq_plugin`，构建时加载 `build/plugins/libqwen_trt_plugins.so`。
- 新增 `AWQPluginWeightLoader`，decoder 主干 Linear 通过 packed AWQ INT4 `qweight/qzeros/scales` 创建 `AWQLinearPlugin`，避免离线 dequant FP16 常量膨胀。
- prefill engine 已为每层创建 `layer*_k_cache/layer*_v_cache` input binding。
- prefill decoder layer 已调用 `RoPEKVCacheUpdatePlugin` 输出 `q_rope/k_rope`，并把整段 prompt K/V 写入 runtime 外部 KV Cache。
- 保留阶段 6 FP16 PC 路径默认行为：`weight_source="fp16"` 仍走 `FP16WeightLoader`。
- Jetson 已成功构建 28 层、logits 输出的正式 prefill plan：`plans/qwen2_5_1_5b_awq_prefill.plan`，metadata 标记：
  - `engine_kind = qwen_prefill_awq_plugin`
  - `seq_len = 256`
  - `num_layers = 28`
  - `outputs = ["logits_last"]`
  - `prefill_cache_strategy = rope_kv_cache_update_plugin_writes_prompt_kv_cache`
  - `uses_kv_cache_bindings = true`
  - `weight_quantization = awq_int4_w4a16_plugin`
  - `activation_dtype = fp16`
  - `is_final_qwen_engine = true`

验收说明：

- 本轮最终验收上下文为 `context_tokens = 256`。

## 阶段 8：Jetson 构建 AWQ DecodeEngine

状态：context=256 的 28 层 KV-cache decode plan 已通过，并已接入 runtime `past_len` binding。

已完成：

- `engine/build_decode_engine.py` 已支持 `--weight-source awq_plugin` 和 `--past-len`，decoder Linear 走 `AWQLinearPlugin`。
- 新增 `RoPEKVCacheUpdatePlugin` 与 `DecodeAttentionPlugin` TensorRT `IPluginV2DynamicExt` 类，decode graph 通过 28 组 K/V cache binding 进入 KV-cache 路径。
- decode network 新增 `past_len: int32 [1]` input binding；`RoPEKVCacheUpdatePlugin` 和 `DecodeAttentionPlugin` 均可读取 runtime `past_len`。
- PC/WSL 已成功构建 1-layer AWQ decode regression plan：`plans/qwen_awq_decode_regression_1layer.plan`。
- Jetson 已成功构建 28 层、logits 输出的 decode KV-cache plan：`plans/qwen2_5_1_5b_awq_decode.plan`，metadata 标记：
  - `engine_kind = qwen_decode_awq_plugin`
  - `seq_len = 1`
  - `context_tokens = 256`
  - `decode_past_len = 255`
  - `num_layers = 28`
  - `outputs = ["logits_last"]`
  - `weight_quantization = awq_int4_w4a16_plugin`
  - `activation_dtype = fp16`
  - `decode_strategy = runtime_past_len_rope_kv_cache_update_plugin_plus_decode_attention_plugin`
  - `uses_runtime_past_len = true`
  - `is_final_qwen_engine = true`

实现限制：

- 当前 decode graph 为两段式插件链：`RoPEKVCacheUpdatePlugin` 先输出旋转后的 Q/K，并对外部 K/V cache binding 执行 in-place 写入，随后 `DecodeAttentionPlugin` 读取 Q 与 K/V cache 执行 GQA attention。

## 阶段 9：KV Cache Manager

状态：完成基础运行时管理。

结果：

- `KVCacheManager` 可在 Jetson 上分配 batch=1、layers=28、kv_heads=2、max_seq_len=1024、head_dim=128 的 K/V cache。
- `KVCacheManager` 已提供 `layer_k_cache(layer_idx)` / `layer_v_cache(layer_idx)`，runtime 可把每层 TensorRT binding 指向连续大 cache buffer 的对应 slice。
- `KVCacheManager` 维护 `current_len`，prefill 后设置为 prompt 长度，decode 每步成功后递增。
- Jetson smoke：
  - `kv_cache_bytes_per_tensor = 14680064`
  - `kv_cache_total_bytes = 29360128`
  - `cuda_allocation_ok = true`

已完成：

- KV cache pointer 已作为 TensorRT decode engine binding 进入真实 decode graph：
  - `input_ids`
  - `layer0_k_cache` / `layer0_v_cache` 到 `layer27_k_cache` / `layer27_v_cache`

## 阶段 10：Runtime 与 CLI

状态：token id 级真实推理已跑通。

结果：

- Jetson 重新编译通过：
  - `build/plugins/libqwen_trt_plugins.so`
  - `build/app/qwen_trt_cli`
  - `build/benchmark/bench_memory_smoke`
- `LLMRuntime` 已加载 plugin library，反序列化 prefill/decode plan，绑定 `input_ids`、`past_len`、`logits_last` 与每层 K/V cache，执行 prefill + decode loop。
- 当前 CLI 使用 `--input-ids` 传入 token ids，输出生成 token ids；尚未接入 tokenizer/text decode。
- Jetson smoke 输出示例：`[runtime] generated token ids: 0 0 0 0`。

## 阶段 11：DecodeAttentionPlugin 优化

状态：AWQLinear、RoPEKVCacheUpdate 与 DecodeAttention TensorRT plugin 已完成。

已完成：

- 修正 `RoPEKVCacheUpdate` CUDA kernel：Qwen2 RoPE 改为 first-half/second-half 的 `rotate_half` 配对，不再使用相邻偶/奇维配对。
- `DecodeAttention` CUDA kernel 从“复制最后一个 V 向量”的 smoke 改为按 GQA 映射执行 `softmax(QK^T/sqrt(D))V` 的 correctness-first 实现。
- 新增并验证 `AWQLinearPlugin` C++ `IPluginV2DynamicExt` 类：
  - 单插件 TensorRT validation：`reference/outputs/awq_linear_plugin_validation.json`
  - `output_dtype = DataType.HALF`
  - `mean_abs_error = 0.00018096684652846307`
  - `max_abs_error = 0.0013048648834228516`
  - direct C ABI 与 TensorRT plugin 输出一致。
- 新增 `RoPEKVCacheUpdatePlugin` C++ `IPluginV2DynamicExt` 类：
  - 输入：当前层 `q/k/v`、该层 `k_cache/v_cache`，decode 阶段还可输入 runtime `past_len`
  - 输出：`q_rope/k_rope`
  - 当前实现不再使用 workspace 或 device-to-device copy，直接调用 `qwen_rope_kv_cache_update_fp16` 写入 K/V cache binding
- 新增纯 `DecodeAttentionPlugin` C++ `IPluginV2DynamicExt` 类：
  - 输入：`q_rope/k_cache/v_cache`
  - 调用 `qwen_decode_attention_fp16`
  - 1-layer split KV decode regression 已在 Jetson 运行通过，`context_tokens = 16`
  - 28-layer split KV decode plan 已在 Jetson 构建并 benchmark 通过，`context_tokens = 256`

后续优化：

- 可继续优化 RoPE/cache update 的 workspace 拷贝和 decode attention kernel 并行度。

## 阶段 12：Jetson Benchmark

状态：context=256 正式 benchmark 完成。

产物：

- `docs/benchmark_report.md`
- `reference/outputs/jetson_prefill_benchmark.json`
- `reference/outputs/jetson_decode_benchmark.json`

当前可测结果：

- batch_size = 1
- prefill context_tokens = 256
- decode context_tokens = 256
- weight_quantization = `awq_int4_w4a16_plugin`
- activation_dtype = `fp16`
- prefill token/s = 14.907301566187916
- decode token/s = 3.734990044521198
- prefill tegrastats peak RAM = 4319/7620 MB
- decode tegrastats peak RAM = 4107/7620 MB
- plan size：
  - prefill = 1551.121753692627 MB
  - decode = 1541.3054084777832 MB

验收说明：

- Prefill 结果来自 28 层、logits 输出、`is_final_qwen_engine=true` 的 AWQ INT4 W4A16 plugin plan。
- Decode 结果来自 28 层、logits 输出、57 输入 KV-cache binding、两段式 `RoPEKVCacheUpdatePlugin -> DecodeAttentionPlugin`、`is_final_qwen_engine=true` 的 AWQ INT4 W4A16 plugin plan。
- 本轮最终验收上下文为 256；尚未扩展测试 512/1024 上下文。

## 阶段 13：优化调整

状态：context=256 两段式 KV-cache plugin 优化闭环完成，后续可扩展更长上下文与性能优化。

已完成：

- 增加 `QWEN_NUM_LAYERS`、`PREFILL_SEQ_LEN`、`QWEN_OUTPUT_HIDDEN` 构建开关，便于在 Jetson 上先做小图 smoke，再尝试正式图。
- benchmark 脚本开始记录 token/s、engine size、KV cache memory 与 tegrastats peak RAM。
- `scripts/build_prefill_engine_jetson.sh` 和 `scripts/build_decode_engine_jetson.sh` 默认 `QWEN_WEIGHT_SOURCE=awq_plugin`，可回退 `awq_dequant`。
- `benchmark/run_trt_benchmark.py` 会在反序列化 AWQ plugin engine 前加载插件库。
- `benchmark/run_trt_benchmark.py` 已支持多输入 TensorRT engine，会自动为 decode K/V cache bindings 分配 FP16 cache tensor。

后续优化方向：

- 扩展并记录 context=512/1024 的 prefill/decode benchmark。
- 继续优化 `RoPEKVCacheUpdatePlugin` workspace 拷贝、`DecodeAttentionPlugin` kernel 并行度，并减少默认 stream 同步警告。
