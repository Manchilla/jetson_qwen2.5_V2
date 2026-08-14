# V2 WSL 与 Jetson 程序代码差异分析

生成日期：2026-08-14

## 1. 结论先行

在之前解决“输出全是 `!!!!`”以及“生成文本仍然不符合正常 Qwen 回答”的过程中，主要工程流程是：

1. 在 WSL 工程目录中修改 Python/TensorRT Network/Plugin/Runtime 代码。
2. 将必要源码同步到 Jetson 部署目录。
3. 在 Jetson 上重新编译 plugin/runtime，重新 build prefill/decode TensorRT engine。
4. 在 Jetson 上运行 token id 级别 CLI 和 Python tokenizer wrapper 做真实文本推理验证。

当前对比结果说明：

- Jetson 上用于当前推理的核心源码，在 WSL 中都有对应文件。
- Jetson 部署目录不是 WSL 工程的完整镜像，它缺少 WSL 本地的 Git 仓库、很多技术文档、若干辅助调试脚本、`common/` 工程辅助模块等。
- 核心可执行路径相关文件中，`engine/`、`runtime/llm_runtime.cpp`、`configs/runtime_config.json` 等内容与 WSL 对齐，主要只是时间戳不同。
- 真正出现内容差异的源码只有两个 CUDA kernel 文件，差异是 WSL 侧多了中文注释，不影响编译逻辑和推理语义。
- `build/`、`plans/`、`models/`、`model/`、`data/`、`reference/` 属于生成产物、模型、engine、测试数据或本地资源，本次不按“代码差异”判断。

## 2. 对比对象

| 项目 | 路径 | 作用 |
| --- | --- | --- |
| WSL 源工程 | `/home/manchill/my_proj/jeston_qwen_1_5b_V2` | 主要开发目录，包含 Git、源码、文档、工具脚本、模型/参考数据等 |
| Jetson 部署目录 | `/home/ubuntu/deploy/jetson_qwen25_trt_awq` | Jetson 上实际编译、build engine、运行 CLI/benchmark/text wrapper 的目录 |

Jetson 部署目录没有 `.git`，因此它更像一个运行部署目录，而不是完整开发仓库。Git 状态、历史提交、文档沉淀应以 WSL 工程为准。

## 3. 对比方法

本次使用只读 dry-run 对比，没有修改 WSL 或 Jetson 文件。

核心命令逻辑如下：

```bash
cd /home/manchill/my_proj/jeston_qwen_1_5b_V2

rsync -ani -c --delete \
  --exclude='.git/' \
  --exclude='build/' \
  --exclude='plans/' \
  --exclude='models/' \
  --exclude='model/' \
  --exclude='data/' \
  --exclude='reference/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='*.pyc' \
  --exclude='*.pdf' \
  --exclude='*.pdf:Zone.Identifier' \
  ./ jetson:/home/ubuntu/deploy/jetson_qwen25_trt_awq/

rsync -ani -c --delete \
  --exclude='.git/' \
  --exclude='build/' \
  --exclude='plans/' \
  --exclude='models/' \
  --exclude='model/' \
  --exclude='data/' \
  --exclude='reference/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='*.pyc' \
  --exclude='*.pdf' \
  --exclude='*.pdf:Zone.Identifier' \
  jetson:/home/ubuntu/deploy/jetson_qwen25_trt_awq/ ./
```

说明：

- `-n` 表示 dry-run，不实际同步。
- `-c` 表示按 checksum 比较文件内容，而不是只看时间戳。
- 本次排除了模型、plan、build、reference 等生成或资源目录，重点比较源码、配置、文档、脚本。

## 4. 总体差异表

| 类别 | 当前状态 | 影响 |
| --- | --- | --- |
| Git 仓库 | WSL 有 `.git`，Jetson 没有 `.git` | Jetson 不能直接看 Git 历史；提交和版本管理应在 WSL 做 |
| 核心 engine 构建代码 | WSL 与 Jetson 内容一致，仅时间戳不同 | 当前 Jetson engine 构建逻辑来自 WSL 同步结果 |
| 核心 runtime 代码 | WSL 与 Jetson 内容一致，仅时间戳不同 | 当前 Jetson 推理路径与 WSL 代码一致 |
| 核心配置 | `configs/runtime_config.json` 内容一致，仅时间戳不同 | 当前运行配置已同步 |
| CUDA plugin kernel | 两个文件内容有差异，但只是 WSL 多了注释 | 不影响功能；如需完全一致，可再次同步 |
| 文档 | WSL 文档明显多于 Jetson | 技术文档主要留在 WSL，Jetson 只保留了少量调试文档 |
| 工具脚本 | WSL 工具脚本多于 Jetson | 一些离线分析/调试/量化脚本只在 WSL，不影响 Jetson 当前运行 |
| 编译产物/engine/model | 本次不比较 | 它们是平台相关或大文件资源，不应用源码一致性标准判断 |

## 5. 关键运行代码差异

### 5.1 内容一致，仅时间戳不同

这些文件在 WSL 和 Jetson 中按 checksum 比较内容一致，只是时间戳不同：

| 文件 | 作用 | 当前判断 |
| --- | --- | --- |
| `configs/runtime_config.json` | runtime 加载 prefill/decode plan、plugin、token 限制、采样参数 | 内容一致 |
| `engine/awq_weight_loader.py` | 加载 AWQ INT4 packed 权重、scales、zeros、bias | 内容一致 |
| `engine/build_decode_engine.py` | 构建 decode TensorRT engine | 内容一致 |
| `engine/build_prefill_engine.py` | 构建 prefill TensorRT engine | 内容一致 |
| `engine/network_builder.py` | 组装 TensorRT Network，区分 prefill/decode | 内容一致 |
| `engine/qwen_layer_builder.py` | 构建 decoder layer、AWQLinearPlugin、RoPE/KV cache、attention、MLP | 内容一致 |
| `engine/validate_awq_linear_plugin.py` | AWQLinearPlugin 验证脚本 | 内容一致 |
| `runtime/llm_runtime.cpp` | C++ 推理主流程，处理 prefill、decode、KV cache、sampling | 内容一致 |
| `tools/debug_trt_logits.py` | 调试 TensorRT logits 与参考输出 | 内容一致 |
| `tools/qwen_text_cli.py` | Python tokenizer wrapper，完成文字输入与 token id 输出解码 | 内容一致 |

这说明之前修复“全是 `!!!!`”和“不正常 Qwen 回答”的关键改动，已经存在于 Jetson 当前源码中。

## 6. 实际内容不同的源码

本次 checksum 发现两个 CUDA plugin 文件内容不同：

| 文件 | 差异内容 | 是否影响功能 |
| --- | --- | --- |
| `plugins/decode_attention_kernel.cu` | WSL 多了关于把 Q 搬进 shared memory、计算 `Q*K^T` 的中文注释 | 不影响功能 |
| `plugins/rope_kv_cache_kernel.cu` | WSL 多了关于 RoPE 旋转的中文注释 | 不影响功能 |

实际 diff 摘要：

```diff
plugins/decode_attention_kernel.cu
+  // 把 Q 搬进 Shared Memory
   q_shared[tid] = __half2float(q[q_head * head_dim + tid]);
   __syncthreads();

+  // 计算 Q*K^T
   for (int pos = 0; pos < total_len; ++pos) {
```

```diff
plugins/rope_kv_cache_kernel.cu
+  // 对两个维度执行一次 RoPE 旋转。
 __device__ void apply_rope_half_pair(...)
```

这两个差异是注释级差异，不改变 CUDA kernel 的实际计算逻辑。若希望 Jetson 与 WSL 完全一致，下一次同步时也可以把这两个文件覆盖到 Jetson。

## 7. Jetson 缺少但 WSL 存在的文件

### 7.1 WSL 本地工程管理文件

| 文件 | Jetson 状态 | 说明 |
| --- | --- | --- |
| `.gitignore` | Jetson 缺少 | Git 管理文件，主要应保留在 WSL |
| `environment_report_wsl_jetson.md` | Jetson 缺少 | 环境报告文档，主要用于 WSL 工程记录 |

### 7.2 WSL 独有的 `common/`

| 文件 | Jetson 状态 | 说明 |
| --- | --- | --- |
| `common/__init__.py` | Jetson 缺少 | 工程辅助 Python 包入口 |
| `common/project.py` | Jetson 缺少 | 本地工程路径/辅助逻辑 |

当前 Jetson 推理路径未依赖这两个文件，否则运行时会直接报 import 或路径错误。

### 7.3 WSL 独有或未同步的技术文档

Jetson 的 `docs/` 目录当前只看到：

```text
text_level_inference_debug_report.md
```

WSL 的 `docs/` 目录包含更多文档，例如：

| 文档 | Jetson 状态 |
| --- | --- |
| `V2_job.md` | Jetson 缺少 |
| `V2_summary_process.md` | Jetson 缺少 |
| `awq_linear_plugin_cpp_cuda_code_walkthrough.md` | Jetson 缺少 |
| `benchmark_report.md` | Jetson 缺少 |
| `engine_design.md` | Jetson 缺少 |
| `fp16_pc_engine_build_debug_summary.md` | Jetson 缺少 |
| `kv_cache_principle_and_project_flow.md` | Jetson 缺少 |
| `optimization_benchmark.md` | Jetson 缺少 |
| `plugin_cuda_kernel_programming_details.md` | Jetson 缺少 |
| `prefill_decode_memory_peak_analysis.md` | Jetson 缺少 |
| `programming_log.md` | Jetson 缺少 |
| `quantization.md` | Jetson 缺少 |
| `rope_kv_cache_update_plugin_and_decoder_layer.md` | Jetson 缺少 |
| `runtime_design.md` | Jetson 缺少 |
| `runtime_token_id_inference_guide.md` | Jetson 缺少 |
| `stage_status.md` | Jetson 缺少 |
| `sync_workflow.md` | Jetson 缺少 |
| `tensorrt_network_engine_explained.md` | Jetson 缺少 |
| `tensorrt_plugin_programming_guide.md` | Jetson 缺少 |

这说明 Jetson 端不是完整文档归档目录。文档类交付应以 WSL 中的 `docs/` 为准。

### 7.4 WSL 独有或未同步的工具脚本

| 文件 | Jetson 状态 | 作用 |
| --- | --- | --- |
| `tools/awq_reference_generate.py` | Jetson 缺少 | 生成 AWQ/reference 对照输出 |
| `tools/awq_reference_stage_stats.py` | Jetson 缺少 | 分阶段统计参考输出 |
| `tools/compare_awq_dequant_to_hf.py` | Jetson 缺少 | 比较 AWQ dequant 与 HF |
| `tools/compare_awq_linear_formula_to_autoawq.py` | Jetson 缺少 | 对齐 AWQLinear 公式和 AutoAWQ |
| `tools/export_test_inputs.py` | Jetson 缺少 | 导出测试输入 |
| `tools/hf_reference_logits.py` | Jetson 缺少 | 生成 HF logits 参考 |
| `tools/inspect_awq_model_structure.py` | Jetson 缺少 | 检查 AWQ 模型结构 |
| `tools/inspect_weights.py` | Jetson 缺少 | 检查权重 |
| `tools/prepare_calibration.py` | Jetson 缺少 | 准备校准数据 |
| `tools/quant_awq.py` | Jetson 缺少 | AWQ 量化工具 |
| `tools/validate_awq_linear.py` | Jetson 缺少 | AWQ linear 验证 |

这些多数是 WSL/PC 侧量化、参考验证、debug 工具，不是 Jetson 当前 C++ runtime 的必要文件。

## 8. Jetson 中与 WSL 对齐的关键推理链路

| 阶段 | 关键文件 | 当前两端关系 |
| --- | --- | --- |
| AWQ 权重加载 | `engine/awq_weight_loader.py` | 内容一致 |
| TensorRT Network 构建 | `engine/network_builder.py` | 内容一致 |
| decoder layer 构建 | `engine/qwen_layer_builder.py` | 内容一致 |
| prefill engine 构建 | `engine/build_prefill_engine.py` | 内容一致 |
| decode engine 构建 | `engine/build_decode_engine.py` | 内容一致 |
| C++ runtime 推理 | `runtime/llm_runtime.cpp` | 内容一致 |
| 文本级 wrapper | `tools/qwen_text_cli.py` | 内容一致 |
| logits debug | `tools/debug_trt_logits.py` | 内容一致 |
| Decode attention kernel | `plugins/decode_attention_kernel.cu` | 仅注释不同 |
| RoPE KV cache kernel | `plugins/rope_kv_cache_kernel.cu` | 仅注释不同 |

因此，从“能不能复现当前 Jetson 真实推理逻辑”的角度看，WSL 中保留了 Jetson 当前使用的核心源码。

## 9. 关于之前两个问题的改动是否已在 Jetson

### 9.1 “全是 !!!!”问题

该问题主要和 logits/权重路径语义不正确有关。相关修复集中在：

| 文件 | 修复方向 | 当前 Jetson 状态 |
| --- | --- | --- |
| `engine/awq_weight_loader.py` | 保持 AWQ packed INT4 `qweight/qzeros` 的 int32 bitstream，不误转 FP16；补 bias 读取路径 | 已同步，内容一致 |
| `engine/qwen_layer_builder.py` | AWQLinearPlugin 输出后补 projection bias；final logits 支持 `last_token_index` | 已同步，内容一致 |
| `engine/network_builder.py` | prefill formal engine 增加 `last_token_index` input | 已同步，内容一致 |
| `runtime/llm_runtime.cpp` | prompt 右 padding，绑定 `last_token_index=prompt_len-1`，KV cache current length 使用真实 prompt length | 已同步，内容一致 |

### 9.2 “生成文本仍然不符合正常 Qwen 回答”问题

该问题主要和 prefill 固定长度 padding 后取错最后 token、以及 prompt KV cache 长度处理有关。相关修复集中在：

| 文件 | 修复方向 | 当前 Jetson 状态 |
| --- | --- | --- |
| `engine/network_builder.py` | formal prefill logits 从真实最后 token gather，而不是从 padded 序列末尾取 | 已同步，内容一致 |
| `engine/qwen_layer_builder.py` | `final_logits(..., last_token_index=...)` 支持动态 gather | 已同步，内容一致 |
| `runtime/llm_runtime.cpp` | runtime 识别 engine 是否有 `last_token_index` binding，并按真实 prompt 长度绑定 | 已同步，内容一致 |
| `tools/qwen_text_cli.py` | tokenizer wrapper 负责 chat template、tokenize、调用 C++ CLI、decode token ids | 已同步，内容一致 |

这解释了为什么当前 Jetson 已经可以输出正常中文 Qwen 回答。

## 10. 不建议拿来做源码差异判断的目录

以下目录可能在 WSL 和 Jetson 上不同，这是正常现象：

| 目录 | 原因 |
| --- | --- |
| `build/` | Jetson 是 aarch64/CUDA 12.6/TensorRT 10.3 编译产物；WSL 是 x86_64 环境 |
| `plans/` | TensorRT engine plan 与 TensorRT 版本、GPU、构建 shape 绑定，Jetson plan 不应视为普通源码 |
| `models/` | Jetson 可能只保留 tokenizer/AWQ 模型运行所需文件，WSL 可能有完整或不同缓存 |
| `model/` | WSL tokenizer/model 路径与 Jetson tokenizer 路径不同 |
| `data/` | 本地测试/校准数据，不一定部署 |
| `reference/` | HF/FP16/AWQ reference 输出，主要用于 PC/WSL 调试 |

这些目录应通过部署脚本或构建流程管理，不建议用 Git 或普通源码 diff 直接判断。

## 11. 当前建议

| 目标 | 建议操作 |
| --- | --- |
| 保持 WSL 是唯一源码真相 | 后续所有代码修改继续先在 WSL 做，提交 Git，再同步到 Jetson |
| 保持 Jetson 可运行 | 只同步 Jetson 运行/编译需要的源码、配置和必要脚本 |
| 让两端源码完全一致 | 运行一次明确的 rsync 同步，把 `plugins/` 中注释级差异也同步到 Jetson |
| 让 Jetson 也能查历史 | 可选：在 Jetson 部署目录初始化 Git 或直接 clone WSL/GitHub 仓库，但这不是当前运行必需 |
| 避免误删部署产物 | 同步源码时继续排除 `build/`、`plans/`、`models/` 等目录，除非明确要更新对应产物 |

## 12. 最终判断

当前工程可以认为：

1. WSL 是主开发仓库和文档仓库。
2. Jetson 是部署运行目录。
3. 之前关键 bugfix 是先在 WSL 修改，再同步到 Jetson 构建验证。
4. Jetson 当前用于推理的核心源码，在 WSL 中都有。
5. 两端源代码主要差异不是功能代码缺失，而是：
   - Jetson 缺少 WSL 本地文档和辅助工具；
   - Jetson 没有 Git；
   - 两个 plugin CUDA 文件仅有注释级差异；
   - build/plan/model 等平台相关产物没有纳入源码一致性比较。

