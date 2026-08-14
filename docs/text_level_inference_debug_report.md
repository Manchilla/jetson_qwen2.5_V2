# 文字级推理输出异常 Debug 记录

本文记录 2026-08-13 在 Jetson Orin Nano 部署目录 `/home/ubuntu/deploy/jetson_qwen25_trt_awq` 中，对“文字级问答输出全是感叹号”的排查过程、关键证据、已修复问题和后续待处理问题。

## 1. 现象

用户侧通过 tokenizer 包装脚本输入：

```text
简单介绍一下 Jetson Orin Nano。
```

运行后得到：

```text
[runtime] generated token ids: 0 0 0 0 0 0 0 0 ...
[decoded answer]
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
```

这里的 `!` 不是 tokenizer 本身生成了感叹号，而是 Qwen tokenizer 中 token id `0` 解码出来的文本片段。因此第一判断是：C++ runtime / sampler 从 TensorRT logits 中持续选到了 `0`，需要先确认 logits 是否正常。

## 2. 首先排除 tokenizer

在 Jetson 上用 `models/tokenizer` 做只读验证：

```bash
cd /home/ubuntu/deploy/jetson_qwen25_trt_awq

python3 - <<'PY'
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("models/tokenizer", local_files_only=True)
messages = [{"role": "user", "content": "简单介绍一下 Jetson Orin Nano。"}]
prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
ids = tok(prompt_text, add_special_tokens=False)["input_ids"]

print("num_ids =", len(ids))
print("first =", ids[:10])
print("last =", ids[-10:])
print("pad =", tok.pad_token_id, "eos =", tok.eos_token_id)
print(tok.decode(ids[:30]))
PY
```

结果显示：

```text
num_ids = 37
pad = 151643 eos = 151645
```

说明 tokenizer 文件存在，chat template 可以正常工作，`transformers` 关于 PyTorch 版本的提示只影响模型加载，不影响 tokenizer-only 使用。

## 3. 直接检查 TensorRT logits

新增工具：

```text
tools/debug_trt_logits.py
```

用途：

1. 直接反序列化 prefill/decode TensorRT engine。
2. 按 engine IO dtype 分配 CUDA tensor。
3. 绑定 `input_ids` 和每层 KV cache binding。
4. 执行 prefill/decode。
5. 打印 logits 的 finite / NaN / Inf 统计和 top-k token。

首次运行正式 engine：

```bash
cd /home/ubuntu/deploy/jetson_qwen25_trt_awq
python3 tools/debug_trt_logits.py --max-new-tokens 4 --topk 10
```

关键输出：

```text
[prefill] shape=(1,151936) dtype=torch.float32 finite=0/151936
[prefill] nan=151936 +inf=0 -inf=0
[decode_step1] nan=151936
```

结论：

1. `!!!!!!!!` 的直接原因不是 tokenizer。
2. 也不是 sampler 单独选错。
3. prefill engine 的 `logits_last` 已经全部是 NaN。
4. benchmark 之前能跑，是因为 benchmark 只计时，没有检查输出数值是否 finite。

## 4. 继续定位 NaN 从哪里产生

新增工具：

```text
tools/build_prefill_debug_stage.py
tools/run_prefill_stage_debug.sh
tools/run_hidden_layer_scan.sh
```

这些工具用于临时构建 debug-stage engine，把 decoder layer 中间张量直接标记为 TensorRT output，例如：

```text
input_norm
q_proj
q_rope
attention
attention_residual
post_attention_norm
mlp_gate
mlp_hidden_fp32
mlp_down
```

### 4.1 完整 hidden 输出验证

先构建 hidden-output prefill plan：

```bash
python3 engine/build_prefill_engine.py \
  --model-config configs/model_config.json \
  --build-config configs/build_config.json \
  --output plans/debug_prefill_hidden.plan \
  --seq-len 256 \
  --weight-source awq_plugin \
  --plugin-library build/plugins/libqwen_trt_plugins.so \
  --output-hidden
```

运行：

```bash
python3 tools/debug_trt_logits.py \
  --prefill-engine plans/debug_prefill_hidden.plan \
  --skip-decode \
  --topk 5
```

输出：

```text
[prefill_output] shape=(1,256,1536) dtype=torch.float16 finite=0/393216
[prefill_output] nan=393216
```

说明 NaN 不是最后 `lm_head` 才产生，而是在 decoder 主干中已经出现。

### 4.2 分层扫描

运行：

```bash
bash tools/run_hidden_layer_scan.sh
```

关键结果：

| 层数 | hidden 状态 |
|---:|---|
| 1 layer | finite，std 约 340，已经异常偏大 |
| 2 layers | 出现少量 `+inf` |
| 4 layers | 全 NaN |
| 8/12/16/20/24/28 layers | 全 NaN |

结论：数值爆炸发生在早期 decoder 层，不是最后一层或 decode 阶段才坏。

### 4.3 第一层分段扫描

修复前 `awq_plugin` 路径的 1 层结果：

| debug stage | 状态 |
|---|---|
| `input_norm` | finite，std 约 0.708 |
| `q_proj` | finite，但 std 约 5.34，max 约 155 |
| `attention_residual` | finite，但 std 约 5.73 |
| `mlp_gate` | finite，但 std 约 8.23 |
| `mlp_hidden_fp32` | finite，但 std 约 38.22 |
| `mlp_down` | finite，但 std 约 340 |

第一层尚未 NaN，但 MLP 输出已经远大于正常激活范围，后续层累积后进入 Inf/NaN。

## 5. awq_plugin 与 awq_dequant 对照

为了判断问题在 TensorRT 主图还是 AWQ plugin，构建 `awq_dequant` 对照路径。这里发现并修复了一个 debug 脚手架问题：

```text
tools/build_prefill_debug_stage.py
```

原来只在 `weight_source=awq_plugin` 时加载插件库，但 prefill 网络即使走 `awq_dequant`，仍会使用 `RoPEKVCacheUpdatePlugin` 写 prompt KV cache，所以 debug 构建脚本必须只要插件 `.so` 存在就加载。

修复后运行：

```bash
WEIGHT_SOURCE=awq_dequant bash tools/run_prefill_stage_debug.sh \
  post_attention_norm mlp_gate mlp_hidden_fp32 mlp_down
```

`awq_dequant` 路径结果：

| debug stage | 状态 |
|---|---|
| `post_attention_norm` | finite，std 约 0.229 |
| `mlp_gate` | finite，std 约 0.617 |
| `mlp_hidden_fp32` | finite，std 约 0.395 |
| `mlp_down` | finite，std 约 0.757 |

这说明：

1. safetensors 中的 AWQ 权重本身可以被 Python fallback 正常反量化。
2. TensorRT 主图的大结构也能在 `awq_dequant` 路径下保持正常量级。
3. 故障集中到 `awq_plugin` 路径。

## 6. 误导性假设与排除

### 6.1 不是单个 AWQLinearPlugin CUDA kernel 算错

项目已有验证脚本：

```text
engine/validate_awq_linear_plugin.py
```

使用真实 AWQ 权重构建单层 plugin engine，并与 Python AWQ dequant 参考结果对比。

运行：

```bash
python3 engine/validate_awq_linear_plugin.py \
  --prefix model.layers.0.self_attn.q_proj \
  --rows 1

python3 engine/validate_awq_linear_plugin.py \
  --prefix model.layers.0.mlp.gate_proj \
  --rows 256
```

结果显示 mean absolute error 约 `1e-4` 到 `3e-4`，单个 plugin 与参考实现一致。

后来又给该脚本补了：

```bash
--rank3
```

用于验证三维输入 `(1, rows, in_features)`。结果同样通过。因此问题不是 CUDA kernel 在 `rows=1` 或 `rows=256` 下单独计算错误，也不是输入 rank=3 本身导致。

### 6.2 不是 tokenizer 或 decode KV cache 的第一故障

因为 prefill `logits_last` 已经全 NaN，decode 只是继承了坏的 prefill 输出。KV cache 可能仍有后续 correctness 问题，但不是这次 `0 0 0` 的首要原因。

## 7. 真正根因：AWQPluginWeightLoader 破坏了 packed INT4 权重

关键代码位置：

```text
engine/awq_weight_loader.py
```

原始继承关系：

```python
class AWQDequantFP16WeightLoader(AWQWeightLoader):
    def tensor(...):
        # 默认把 tensor 转成 fp16/float

class AWQPluginWeightLoader(AWQDequantFP16WeightLoader):
    def linear_plugin_fields(...):
        pack = self.linear_pack(prefix)
```

问题在于：

1. `AWQPluginWeightLoader` 继承自 `AWQDequantFP16WeightLoader`。
2. `AWQDequantFP16WeightLoader.tensor()` 默认会把 tensor 转成 FP16。
3. `AWQWeightLoader.linear_pack()` 内部调用的是 `self.tensor(...)`，会发生动态派发。
4. 因此 `AWQPluginWeightLoader.linear_plugin_fields()` 取 `qweight/qzeros` 时，实际走到了会转 FP16 的 `tensor()`。
5. packed INT4 的 int32 比特流先被当数值转成 FP16，再 cast 回 int32，原始 bit pattern 已经被破坏。

修复前用 `QWEN_PLUGIN_DEBUG=1` 构建 q_proj debug engine，日志中可以看到异常字段：

```text
[AWQLinearPluginCreator] ... q0=2147483647 z0=2147483647
```

这种极端值不是正常 packed INT4 权重的稳定首值，更像是 int32 packed 数据经过错误浮点转换后的饱和值。

## 8. 修复内容

### 8.1 保持 plugin 字段为原始 int32 packed 数据

修复位置：

```text
engine/awq_weight_loader.py
```

修复方式：

```python
pack = {
    "qweight": AWQWeightLoader.tensor(self, f"{prefix}.qweight"),
    "qzeros": AWQWeightLoader.tensor(self, f"{prefix}.qzeros"),
    "scales": AWQWeightLoader.tensor(self, f"{prefix}.scales"),
}
```

这里必须显式调用基类 `AWQWeightLoader.tensor(...)`，不能调用 `self.linear_pack(...)`，因为 `linear_pack()` 内部仍会动态派发到子类重写后的 `tensor()`。

修复后 debug 日志变为：

```text
[AWQLinearPluginCreator] ... q0=1737981595 z0=2038925447
```

这说明 plugin 接收到的是原始 int32 packed bitstream。

### 8.2 AWQ dequant/plugin 路径恢复 bias

检查 AWQ safetensors：

```text
model.layers.0.self_attn.q_proj.bias: 存在
model.layers.0.self_attn.k_proj.bias: 存在
model.layers.0.self_attn.v_proj.bias: 存在
model.layers.0.self_attn.o_proj.bias: 不存在
lm_head.weight: 不存在
```

因此：

1. `lm_head` 继续使用 tied embedding 是合理的，因为 AWQ artifact 没有独立 `lm_head.weight`。
2. q/k/v projection 的 bias 应该加回。

修复位置：

```text
engine/awq_weight_loader.py
engine/qwen_layer_builder.py
```

`AWQDequantFP16WeightLoader.linear()` 现在会返回 bias；`AWQLinearPlugin` 输出后，如果存在 `{prefix}.bias`，也会添加 bias。

### 8.3 prefill 构建脚本统一加载插件库

修复位置：

```text
engine/build_prefill_engine.py
tools/build_prefill_debug_stage.py
```

原因：prefill 网络即使不用 `AWQLinearPlugin`，也可能需要 `RoPEKVCacheUpdatePlugin` 写 KV cache。因此只要 `build/plugins/libqwen_trt_plugins.so` 存在，就加载插件库。

### 8.4 plugin 输出显式 FP16 cast

修复位置：

```text
engine/qwen_layer_builder.py
```

`AWQLinearPlugin` CUDA kernel 的输出指针是 `half*`。现在在 TensorRT 网络中对 plugin 输出做显式 FP16 dtype/cast，减少后续 TensorRT 中间张量 dtype 推断不稳定带来的风险。

## 9. 修复后验证

### 9.1 第一层 debug stage 恢复正常量级

修复后运行：

```bash
WEIGHT_SOURCE=awq_plugin bash tools/run_prefill_stage_debug.sh \
  q_proj attention attention_residual mlp_gate mlp_hidden_fp32 mlp_down
```

关键结果：

| debug stage | 修复后 `awq_plugin` |
|---|---|
| `q_proj` | finite，std 约 2.956 |
| `attention` | finite，std 约 0.246 |
| `attention_residual` | finite，std 约 0.225 |
| `mlp_gate` | finite，std 约 0.617 |
| `mlp_hidden_fp32` | finite，std 约 0.395 |
| `mlp_down` | finite，std 约 0.757 |

这些值已经与 `awq_dequant` 对照路径基本一致，说明 packed INT4 字段损坏问题已修复。

### 9.2 重建正式 prefill/decode engine

在 Jetson 上重建：

```bash
cd /home/ubuntu/deploy/jetson_qwen25_trt_awq

python3 engine/build_prefill_engine.py \
  --model-config configs/model_config.json \
  --build-config configs/build_config.json \
  --output plans/qwen2_5_1_5b_awq_prefill.plan \
  --seq-len 256 \
  --weight-source awq_plugin

python3 engine/build_decode_engine.py \
  --model-config configs/model_config.json \
  --build-config configs/build_config.json \
  --output plans/qwen2_5_1_5b_awq_decode.plan \
  --past-len 255 \
  --weight-source awq_plugin
```

构建成功，正式 plan 已被覆盖更新。

### 9.3 logits 不再 NaN

运行：

```bash
python3 tools/debug_trt_logits.py --max-new-tokens 4 --topk 8
```

修复后关键输出：

```text
[prefill] finite=151936/151936
[prefill] nan=0 +inf=0 -inf=0

[decode_step1] finite=151936/151936
[decode_step1] nan=0 +inf=0 -inf=0
```

这说明本次导致 `generated token ids: 0 0 0 ...` 的数值 NaN 故障已经被修掉。

## 10. 当前仍存在的问题

修复 NaN 后，贪心 top-1 生成不再是全 0，但文本仍然不符合正常 Qwen 回答，例如：

```text
generated text=' limpentar希望通过希望通过'
```

用临时 `seq_len=37` prefill plan 去掉左 padding 后，logits 仍然 finite，但输出仍然不正常：

```text
generated text='Ã±a yaboler斯塔'
```

因此当前状态应区分为：

1. tokenizer：已验证可用。
2. TensorRT 数值稳定性：packed INT4 loader 修复后，prefill/decode logits 已不再 NaN。
3. 文字级语义正确性：仍未通过，需要继续做模型 parity。

后续建议重点检查：

1. TensorRT RoPE 与 HF Qwen2.5 RoPE 的逐元素对齐。
2. attention mask、position ids、padding 处理与 HF 行为是否一致。
3. `RoPEKVCacheUpdatePlugin` 写入的 K/V cache 与 full attention 中使用的 K/V 是否逐元素一致。
4. decode engine 的 `past_len`、cache position 和 prefill 写 cache 的 position 是否完全一致。
5. 用 1 层、2 层、全层分别对齐 HF/PyTorch 或 `awq_dequant` reference logits，而不只看 finite。

## 11. 这次新增/修改的调试工具

新增：

```text
tools/debug_trt_logits.py
tools/build_prefill_debug_stage.py
tools/run_prefill_stage_debug.sh
tools/run_hidden_layer_scan.sh
tools/inspect_awq_tensor_shapes.py
tools/compare_qproj_from_norm.py
tools/run_qproj_plugin_debug.sh
tools/run_after_bias_check.sh
```

这些工具主要用于阶段性定位，不属于 runtime 必须路径。

修改：

```text
engine/awq_weight_loader.py
engine/qwen_layer_builder.py
engine/build_prefill_engine.py
engine/validate_awq_linear_plugin.py
```

其中核心修复是 `engine/awq_weight_loader.py` 中 plugin 字段必须读取原始 int32 packed AWQ 权重。

## 12. 最小复现与验证命令

### 12.1 检查 tokenizer

```bash
cd /home/ubuntu/deploy/jetson_qwen25_trt_awq

python3 - <<'PY'
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("models/tokenizer", local_files_only=True)
messages = [{"role": "user", "content": "简单介绍一下 Jetson Orin Nano。"}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
ids = tok(text, add_special_tokens=False)["input_ids"]
print(len(ids), ids[:10], ids[-10:])
print(tok.decode(ids[:30]))
PY
```

### 12.2 检查 logits finite

```bash
python3 tools/debug_trt_logits.py --max-new-tokens 4 --topk 8
```

判断标准：

```text
prefill finite 应为 151936/151936
prefill nan 应为 0
decode_step* nan 应为 0
```

### 12.3 检查 AWQ plugin 一层数值

```bash
WEIGHT_SOURCE=awq_plugin bash tools/run_prefill_stage_debug.sh \
  q_proj attention attention_residual mlp_gate mlp_hidden_fp32 mlp_down
```

如果再次出现 `mlp_down std` 数百甚至几千，优先检查 `AWQPluginWeightLoader.linear_plugin_fields()` 是否又把 `qweight/qzeros` 走到了 FP16 转换路径。

## 13. 第二轮修复：从 finite 到语义正确

上一轮修复后，prefill/decode logits 已经不再 NaN，但正式 `seq_len=256` engine 的生成仍然不符合正常 Qwen 回答。继续排查后，定位到两个问题：

1. AWQ plugin 路径漏加了 q/k/v projection bias。
2. 固定 256 prefill 使用左填充，而网络没有 padding mask / position_ids 输入，导致 prompt 的位置语义和 HF/AutoAWQ reference 不一致。

### 13.1 用 HF 与 AutoAWQ 建立参考

新增脚本：

```text
tools/hf_reference_logits.py
tools/awq_reference_generate.py
tools/awq_reference_stage_stats.py
tools/compare_awq_linear_formula_to_autoawq.py
```

HF BF16 和 AutoAWQ 参考对同一问题的 greedy 前 4 个 token 都是：

```text
35641 930 2521 258
```

解码为：

```text
Jetson Orin
```

说明 HF 原始模型和 AWQ 量化产物本身是正常的，问题在本项目 TensorRT 网络/runtime。

### 13.2 q/k/v bias 漏加

AutoAWQ hook 显示第一层 `q_proj` 输出：

```text
std 约 5.844
first token top1 后续能生成 Jet
```

本项目 TensorRT 修复前的 `q_proj` 输出：

```text
std 约 4.863
```

进一步用 `tools/compare_awq_linear_formula_to_autoawq.py` 对比发现：

```text
project_formula_no_bias 约等于修复前 TensorRT q_proj
project_formula + bias 约等于 AutoAWQ q_proj
```

因此 `AWQLinearPlugin` 本身没有 bias 参数时，必须在 plugin 输出后由 TensorRT network 追加 bias add。

修复位置：

```text
engine/awq_weight_loader.py
engine/qwen_layer_builder.py
```

修复后，`SEQ_LEN=37` 的第一层 TensorRT debug stage 与 AutoAWQ reference 对齐：

| stage | TensorRT 修复后 |
|---|---|
| `q_proj` | std 约 5.844 |
| `k_rope` | std 约 68.731 |
| `v_heads` | std 约 0.386 |
| `attention_out` | std 约 0.317 |
| `post_attention_norm` | std 约 0.189 |
| `mlp_gate` | std 约 0.590 |
| `mlp_down` | std 约 0.468 |

这些值与 AutoAWQ 第一层 hook 的统计基本一致。

### 13.3 固定 256 prefill 的 padding 与 last token 问题

原 runtime 要求 `--input-ids` 必须正好等于 prefill engine 的固定长度 256。为了喂入 37 个真实 prompt token，之前只能左填充：

```text
[pad] * 219 + prompt_tokens
```

这有两个问题：

1. 当前 TensorRT 网络没有 padding attention mask，所以 prompt token 会把左侧 pad token 当成真实历史上下文。
2. 当前网络没有 position_ids 输入，左填充会让真实 prompt 从 position 219 开始，而 HF/AutoAWQ reference 的同一 prompt 从 position 0 开始。

正确处理方式改为：

```text
prompt_tokens + [pad] * (256 - prompt_len)
```

也就是右填充。由于 causal mask 会阻止真实 prompt token 看未来 pad，真实 prompt 的 attention 与 position 都能保持和无 padding reference 一致。

但是右填充后，固定 `seq_len=256` 的最后位置是 pad token，不能再固定取 `S-1` 的 logits。因此 prefill engine 新增一个输入 binding：

```text
last_token_index
```

当 prompt 长度是 37 时：

```text
last_token_index = 36
```

`QwenLayerBuilder.final_logits()` 现在用 TensorRT gather 从 `[B, S, H]` 取真实最后 prompt token 的 hidden，再接 tied embedding `lm_head` 输出 logits。

修复位置：

```text
engine/network_builder.py
engine/qwen_layer_builder.py
runtime/llm_runtime.cpp
tools/debug_trt_logits.py
configs/runtime_config.json
```

runtime 现在接受 `<= prefill_seq_len` 的真实 token ids，内部右填充到 256，并把 KV cache 的 `current_len` 设置为真实 prompt 长度，而不是 256。这样 decode 的 `past_len` 从 37 开始，下一 token 写入 cache position 37。

### 13.4 修复后验证

正式 256 prefill engine 重新构建后，metadata 中输入变为：

```text
['input_ids', 'last_token_index', 'layer0_k_cache', 'layer0_v_cache', ...]
```

运行：

```bash
python3 tools/debug_trt_logits.py --max-new-tokens 1 --topk 8
```

关键输出：

```text
[prompt] raw_tokens=37 prefill_seq_len=256 right_pad=219
[prompt] last_token_index=36 prompt_len=37
[prefill] top1 id=35641 text='Jet'
```

这与 HF BF16 / AutoAWQ reference 的首 token 一致。

随后重新编译 C++ runtime：

```bash
bash scripts/build_runtime_jetson.sh
```

直接传 37 个真实 token id 运行：

```bash
./build/app/qwen_trt_cli \
  --runtime-config configs/runtime_config.json \
  --input-ids 151644,8948,198,2610,525,1207,16948,11,3465,553,54364,14817,13,1446,525,264,10950,17847,13,151645,198,151644,872,198,100405,109432,24366,930,2521,258,62951,1773,151645,198,151644,77091,198 \
  --max-new-tokens 16
```

输出 token ids：

```text
35641 930 2521 258 62951 54851 33561 24366 930 ...
```

解码开头为：

```text
Jetson Orin Nano 是 NVIDIA Jetson ...
```

### 13.5 文字级运行入口

新增轻量 wrapper：

```text
tools/qwen_text_cli.py
```

用法：

```bash
cd /home/ubuntu/deploy/jetson_qwen25_trt_awq
PYTHONIOENCODING=utf-8 python3 tools/qwen_text_cli.py \
  --question "简单介绍一下 Jetson Orin Nano。" \
  --max-new-tokens 64
```

它做三件事：

1. 用 `models/tokenizer` 或 `runtime_config.json` 中的 tokenizer 目录渲染 Qwen chat template。
2. 把真实 prompt token ids 传给 C++ `qwen_trt_cli`。
3. 解析 C++ runtime 输出的 generated token ids，并 decode 成文字。

当前注意事项：如果通过 Windows PowerShell -> WSL -> SSH 多层转发中文命令，终端捕获可能出现中文 mojibake；这通常是外层终端编码问题，不代表 tokenizer 或 engine 错误。在 Jetson UTF-8 shell 中直接运行上述命令更可靠。
