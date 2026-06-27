# FP16 PC Engine 构建与排障总结

日期：2026-06-25

本文总结阶段 6 在 PC RTX2060 6GB 上构建 `fp16_pc_engine` 的过程，包括参与构建的程序文件、每层 TensorRT network 的代码位置、NaN/Inf 排查过程，以及最终提高 cosine 正确性的过程。文中的 MLP/SwiGLU 指任务描述中的 FNN/FFN 前馈网络模块。

## 1. 构建出的产物

最终 engine：

- `plans/fp16_pc_engine.plan`
- `plans/fp16_pc_engine.plan.json`

最终验证结果：

- `reference/outputs/fp16_pc_engine_case0_run.json`
- `reference/outputs/fp16_pc_engine_validation.json`
- `reference/outputs/fp16_pc_engine_generation_smoke.json`

关键指标：

- seq_len：32
- batch_size：1
- num_layers：28
- logits shape：`[1, 151936]`
- finite：true
- cosine：0.9999756161574873
- mean_abs_error：0.018101587891578674
- max_abs_error：0.09912109375
- top10_overlap：10/10
- rolling-window generation smoke：max_new_tokens = 16，通过

## 2. 哪些程序文件构建了 fp16_pc_engine

### 2.1 构建入口

文件：`engine/build_fp16_pc_engine.py`

作用：

- 解析构建参数：`--seq-len`、`--num-layers`、`--output-hidden`、`--debug-stage`、`--output`
- 创建 TensorRT `Builder`、`Network`、`BuilderConfig`
- 调用 `build_network(mode="fp16")`
- 序列化写出 `plans/fp16_pc_engine.plan`
- 写出 metadata json

关键代码：

- 参数定义：`engine/build_fp16_pc_engine.py:12-21`
- 读取 `configs/model_config.json` 和模型路径：`engine/build_fp16_pc_engine.py:28-38`
- 创建 TensorRT builder/network/config：`engine/build_fp16_pc_engine.py:40-44`
- 调用 `build_network(mode="fp16")`：`engine/build_fp16_pc_engine.py:46-58`
- `builder.build_serialized_network` 并写出 plan：`engine/build_fp16_pc_engine.py:60-68`

### 2.2 网络总装

文件：`engine/network_builder.py`

作用：

- 提供统一入口 `build_network(mode="fp16" | "prefill" | "decode")`
- 读取模型维度并构造 `QwenDims`
- 创建 `FP16WeightLoader`
- 创建 `QwenLayerBuilder`
- 添加 `input_ids`
- 添加 embedding gather
- 循环堆叠 decoder layer
- 根据参数输出 hidden/debug tensor 或 final logits
- 设置 FP16 builder flag 和 workspace

关键代码：

- `build_network` 函数签名：`engine/network_builder.py:12-25`
- mode 校验和 decode 分支占位：`engine/network_builder.py:33-36`
- batch/hidden/seq/layer 数检查：`engine/network_builder.py:38-47`
- Qwen 维度装配：`engine/network_builder.py:49-59`
- 初始化权重加载器和 layer builder：`engine/network_builder.py:60-61`
- 添加 `input_ids`：`engine/network_builder.py:63-65`
- embedding gather：`engine/network_builder.py:67-69`
- 循环构建 decoder layers：`engine/network_builder.py:76-79`
- debug/hidden/logits 输出选择：`engine/network_builder.py:81-95`
- 设置 FP16 flag、precision constraints、workspace：`engine/network_builder.py:97-104`
- metadata 返回：`engine/network_builder.py:106-119`

### 2.3 每层 network 的实现位置

文件：`engine/qwen_layer_builder.py`

这是 TensorRT Network API 逐层搭建 Qwen decoder 的核心文件。

#### 基础算子封装

- constant/scalar/shuffle/permute/elementwise/unary/cast/activation：
  - `engine/qwen_layer_builder.py:44-84`

这些函数是后面 RMSNorm、Attention、MLP 的基础 building block。

#### RMSNorm

控制代码：

- `engine/qwen_layer_builder.py:86-141`

逻辑：

1. 输入 cast 到 FP32
2. square
3. reduce mean
4. 加 eps
5. sqrt
6. reciprocal
7. 乘回输入
8. 乘 RMSNorm weight
9. 输出 cast 回 FP16

关键点：

- square/reduce/sqrt/recip/mul 都显式设置 `precision=float32` 和 `output_type=float32`
- 这是后来修复 cosine 漂移的关键

#### Linear

控制代码：

- `engine/qwen_layer_builder.py:143-159`

逻辑：

1. 从 HF safetensors 读取 `prefix.weight` 和可选 `prefix.bias`
2. HF Linear 权重是 `[out_features, in_features]`
3. TensorRT matmul 右操作数需要 `[in_features, out_features]`
4. 所以使用 `weight.T`
5. bias 存在时做 elementwise sum
6. decoder 主干输出 cast 回 FP16

这段同时服务：

- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj

#### RoPE

控制代码：

- RoPE matrix：`engine/qwen_layer_builder.py:173-192`
- 应用 RoPE：`engine/qwen_layer_builder.py:194-203`

关键点：

- Qwen2 使用 `rotate_half` 语义
- head_dim 前半部分和后半部分配对旋转
- 不是相邻维度 `(0,1)、(2,3)` 配对
- RoPE matmul 输入提升到 FP32，输出再 cast 回 FP16

#### GQA repeat_kv

控制代码：

- `engine/qwen_layer_builder.py:205-223`

逻辑：

- Qwen2.5-1.5B 为 GQA：`num_attention_heads=12`，`num_key_value_heads=2`
- 每个 KV head repeat 到多个 query head
- 当前实现用 slice + concatenation 完成 repeat

#### Causal mask

控制代码：

- `engine/qwen_layer_builder.py:225-230`

逻辑：

- 创建 `[1, 1, seq_len, seq_len]` 上三角 mask
- mask 值为 `-10000.0`

#### Attention

控制代码：

- full attention：`engine/qwen_layer_builder.py:232-274`
- attention mode dispatch：`engine/qwen_layer_builder.py:279-295`

逻辑：

1. K/V 做 GQA repeat：`engine/qwen_layer_builder.py:233-234`
2. Q/K cast 到 FP32：`engine/qwen_layer_builder.py:235-236`
3. Q/K 预缩放 `1/16`，避免 dot-product 溢出：`engine/qwen_layer_builder.py:237-249`
4. `einsum("bhqd,bhkd->bhqk")` 计算 attention scores：`engine/qwen_layer_builder.py:250-254`
5. 乘回 `(16*16)/sqrt(head_dim)`：`engine/qwen_layer_builder.py:255-256`
6. 加 causal mask：`engine/qwen_layer_builder.py:259`
7. softmax：`engine/qwen_layer_builder.py:260-263`
8. softmax 后 cast 回 FP16，以匹配 HF eager attention 行为：`engine/qwen_layer_builder.py:266-269`
9. `einsum("bhqk,bhkd->bhqd")` 得到 context：`engine/qwen_layer_builder.py:269-274`

mode 分支：

- `fp16` 和 `prefill`：走 full attention
- `decode`：要求 K/V cache，后续阶段接 KV-cache plugin

#### Decoder layer 主流程，包括 Attention 与 FNN/FFN

控制代码：

- `engine/qwen_layer_builder.py:297-346`

流程：

1. input RMSNorm：`engine/qwen_layer_builder.py:299-302`
2. q/k/v projection：`engine/qwen_layer_builder.py:303-305`
3. q/k split heads + RoPE：`engine/qwen_layer_builder.py:308-309`
4. v split heads：`engine/qwen_layer_builder.py:310`
5. attention：`engine/qwen_layer_builder.py:317-320`
6. o_proj：`engine/qwen_layer_builder.py:321-323`
7. attention residual：`engine/qwen_layer_builder.py:324-327`
8. post-attention RMSNorm：`engine/qwen_layer_builder.py:329-332`
9. gate/up projection，FNN/FFN 第一段：`engine/qwen_layer_builder.py:333-336`
10. SiLU gate：`engine/qwen_layer_builder.py:337`
11. SwiGLU hidden，FNN/FFN 激活乘积：`engine/qwen_layer_builder.py:338-341`
12. down projection，FNN/FFN 输出投影：`engine/qwen_layer_builder.py:342-344`
13. MLP/FNN residual：`engine/qwen_layer_builder.py:345-346`

#### Final logits

控制代码：

- `engine/qwen_layer_builder.py:348-362`

逻辑：

1. final RMSNorm
2. slice 最后一个 token hidden
3. cast 到 FP32
4. 使用 tied embedding weight 作为 lm_head
5. matmul 得到 `[1, vocab_size]` logits

### 2.4 权重加载

文件：`engine/weight_loader.py`

作用：

- 懒加载 HF safetensors
- 根据 tensor key 查找所在 safetensors 文件
- 按需转换为 FP16/FP32 numpy
- 为 Linear 返回 weight 和可选 bias
- 为 RMSNorm 返回 weight
- 为 embedding 返回 `model.embed_tokens.weight`

关键代码：

- safetensors index：`engine/weight_loader.py:25-32`
- tensor 读取和 dtype 转换：`engine/weight_loader.py:40-49`
- Linear weight/bias 读取：`engine/weight_loader.py:51-55`
- RMSNorm weight：`engine/weight_loader.py:57-58`
- embedding：`engine/weight_loader.py:60-61`

### 2.5 后续阶段接口

文件：`engine/awq_weight_loader.py`

- AWQ qweight/qzeros/scales 懒加载：`engine/awq_weight_loader.py:10-49`
- 阶段 6 FP16 engine 不直接使用它
- 阶段 7/8 AWQ prefill/decode engine 会用它接 plugin

文件：`engine/plugin_loader.py`

- plugin so 加载：`engine/plugin_loader.py:7-16`
- 阶段 6 FP16 engine 不依赖 plugin
- 后续 decode/KV-cache/plugin engine 会用到

## 3. 验证脚本

### 3.1 TensorRT-only runner

文件：`engine/run_fp16_pc_engine.py`

关键代码：

- 根据 TensorRT dtype 分配 torch output tensor：`engine/run_fp16_pc_engine.py:26-33`
- 读取 fixture 并裁剪/补齐到 engine seq_len：`engine/run_fp16_pc_engine.py:48-58`
- 反序列化 engine 并创建 context：`engine/run_fp16_pc_engine.py:60-65`
- 设置 tensor address 并执行：`engine/run_fp16_pc_engine.py:71-81`
- finite、shape、top-k 报告：`engine/run_fp16_pc_engine.py:83-114`
- 指定 flat indices 调试关键通道：`engine/run_fp16_pc_engine.py:102-106`

### 3.2 HF 对齐验证

文件：`engine/validate_fp16_pc_engine.py`

关键代码：

- TensorRT logits/hidden 执行：`engine/validate_fp16_pc_engine.py:52-81`
- 加载 HF FP16 模型：`engine/validate_fp16_pc_engine.py:94-100`
- 完整 hidden engine 对齐时，hook final norm 输入，避免 HF `hidden_states[-1]` 已经经过 final norm 的下标误差：`engine/validate_fp16_pc_engine.py:102-122`
- 对齐 final logits：`engine/validate_fp16_pc_engine.py:123-125`
- cosine、误差、top10 overlap 计算：`engine/validate_fp16_pc_engine.py:164-195`

## 4. NaN / Inf 排查过程

### 4.1 现象

早期完整 engine 能构建，但运行输出出现 NaN 或 Inf。直接看最终 logits 无法判断是 embedding、RoPE、attention、RMSNorm 还是 MLP 的问题。

### 4.2 排查思路

采用 `--debug-stage` 做逐段输出：

- embedding
- input_norm
- q_proj
- q_rope
- k_rope
- v_heads
- attention_scores
- attention_probs
- attention_context
- attention_out
- attention_residual
- post_attention_norm
- mlp_gate
- mlp_hidden
- mlp_down

每次构建小层数 engine，比如：

```bash
python engine/build_fp16_pc_engine.py \
  --seq-len 32 \
  --num-layers 1 \
  --debug-stage attention_scores \
  --output plans/debug_attention_scores.plan
```

然后运行：

```bash
python engine/run_fp16_pc_engine.py \
  --engine plans/debug_attention_scores.plan \
  --fixtures tests/fixtures/reference \
  --case-index 0 \
  --output reference/outputs/debug_attention_scores.json
```

### 4.3 发现和修复

#### 问题 1：runner dtype 错配导致误判风险

早期 runner 没有严格按 TensorRT output dtype 分配 torch tensor。若 TensorRT 输出是 FP32，而 runner 按 FP16 解释内存，会出现假 NaN/异常值。

解决：

- `torch_dtype_for_trt` 按 TensorRT dtype 映射 torch dtype：`engine/run_fp16_pc_engine.py:26-33`
- output tensor 按 engine output dtype 分配：`engine/run_fp16_pc_engine.py:72-74`

#### 问题 2：RoPE 数值路径产生 NaN

早期 RoPE matmul 使用 FP16 路径时，在部分调试点出现 NaN。

解决：

- RoPE 输入提升到 FP32：`engine/qwen_layer_builder.py:197-199`
- RoPE matrix 使用 FP32：`engine/qwen_layer_builder.py:177-190`
- RoPE 输出 cast 回 FP16：`engine/qwen_layer_builder.py:202-203`

#### 问题 3：attention scores 溢出为 Inf

即使 Q/K cast 到 FP32，TensorRT 的 attention dot-product 仍可能使用 FP16 相关 tactic，导致 `q*k` 累加溢出。

排查证据：

- q/k/v 自身 finite
- `attention_scores` 出现 Inf

解决：

- Q/K 在 dot-product 前各乘 `1/16`：`engine/qwen_layer_builder.py:237-249`
- dot-product 后乘回 `(16*16)/sqrt(head_dim)`：`engine/qwen_layer_builder.py:255-256`
- attention scores 层强制 FP32 output：`engine/qwen_layer_builder.py:250-254`

最终 `reference/outputs/debug_attention_scores.json` 显示：

- finite：true
- shape：`[1, 12, 32, 32]`

## 5. cosine 准确度提升过程

### 5.1 现象

NaN/Inf 修复后，完整 engine 可运行且 finite，但最终 logits 对齐不够好。早期结果约为：

- cosine：0.9369
- top10_overlap：7/10

这说明图能跑，但有隐藏的语义或精度偏差。

### 5.2 排查思路

不直接盯最终 logits，而是做分层 hidden-state 对齐：

1. 1 层 hidden 对齐
2. 2 层 hidden 对齐
3. 3 层 hidden 对齐
4. 4 层 hidden 对齐
5. 28 层 hidden 对齐
6. final logits 对齐

同时使用 HF hook 观察中间层：

- attention 输出
- MLP 输出
- post-attention RMSNorm 输入/输出

### 5.3 问题 1：RoPE 语义错误

早期 RoPE 使用相邻维度配对旋转，即 `(0,1)、(2,3)`。

但 Qwen2 的 `rotate_half` 语义是：

- head_dim 前半部分和后半部分配对
- 例如 head_dim=128 时，`0` 与 `64` 配对，`1` 与 `65` 配对

修复位置：

- `engine/qwen_layer_builder.py:173-192`

修复后：

- 1 层 hidden cosine 达到 0.999995+
- top10 完全一致

### 5.4 问题 2：HF hidden_states 下标误判

验证完整 28 层 hidden 时，直接取 HF `hidden_states[28]` 会拿到 final RMSNorm 之后的 hidden。

但 TensorRT `--output-hidden` 输出的是 decoder layers 之后、final RMSNorm 之前的 hidden。

解决：

- 在 `validate_fp16_pc_engine.py` 中对完整 hidden 对齐注册 `model.model.norm` 的 forward pre hook
- 捕获 final norm 输入

相关代码：

- `engine/validate_fp16_pc_engine.py:102-122`

### 5.5 问题 3：RMSNorm FP16 reduce 溢出导致深层漂移

修正 RoPE 后，1/2 层对齐很好，但第 3 层开始出现明显偏差：

- HF 第 3 层 MLP 输出某些通道达到 2700 左右
- TRT 同层 MLP down 最大只有约 3

继续定位：

1. TRT 第 3 层 attention_out 在关键通道只有小修正，和 HF 同量级
2. TRT attention_residual 中关键通道仍保留 2350/2126/1578，说明 residual 正常
3. TRT post_attention_norm 中关键通道 520/940 变成 0
4. HF post_attention_norm 中同样通道应为约 93/58

直接证据：

- 修复前 post_attention_norm selected values：`[0.0, 0.0, -0.0, ...]`
- 修复后 `reference/outputs/debug_l2_post_attention_norm_selected.json`：
  - selected_values：`[93.25, 57.9375, -0.0012035, 41.5625, 39.5625, 38.65625]`

根因：

- residual outlier 达到 2000+ 后，RMSNorm 内部 square 如果走 FP16，会发生平方溢出
- reduce mean 受 Inf 影响
- reciprocal 后使部分 norm 输出归零
- TensorRT 即使输入 cast FP32，也可能选择 FP16 reduce/tactic

解决：

- 在 RMSNorm 内部显式设置每个关键层：
  - `precision = trt.float32`
  - `set_output_type(0, trt.float32)`

修复代码：

- square：`engine/qwen_layer_builder.py:92-96`
- reduce mean：`engine/qwen_layer_builder.py:98-102`
- eps add：`engine/qwen_layer_builder.py:104-112`
- sqrt：`engine/qwen_layer_builder.py:114-118`
- reciprocal：`engine/qwen_layer_builder.py:120-124`
- norm multiply：`engine/qwen_layer_builder.py:126-130`
- weight multiply：`engine/qwen_layer_builder.py:131-141`

### 5.6 修复后的验证结果

3 层 hidden：

- report：`reference/outputs/fp16_pc_3layer_hidden_validation.json`
- cosine：0.9999996917190803
- mean_abs_error：0.003661324270069599
- top10_overlap：10/10

4 层 hidden：

- report：`reference/outputs/fp16_pc_4layer_hidden_validation.json`
- cosine：0.9999998052342577
- mean_abs_error：0.004285425413399935
- top10_overlap：10/10

完整 final logits：

- report：`reference/outputs/fp16_pc_engine_validation.json`
- cosine：0.9999756161574873
- mean_abs_error：0.018101587891578674
- max_abs_error：0.09912109375
- top10_overlap：10/10
- passed：true

## 6. 最终构建命令

完整 engine：

```bash
source ~/trt_env/bin/activate
python engine/build_fp16_pc_engine.py \
  --seq-len 32 \
  --output plans/fp16_pc_engine.plan
```

TensorRT-only 运行：

```bash
python engine/run_fp16_pc_engine.py \
  --engine plans/fp16_pc_engine.plan \
  --fixtures tests/fixtures/reference \
  --case-index 0 \
  --output reference/outputs/fp16_pc_engine_case0_run.json
```

HF FP16 logits 对齐：

```bash
python engine/validate_fp16_pc_engine.py \
  --engine plans/fp16_pc_engine.plan \
  --output reference/outputs/fp16_pc_engine_validation.json \
  --min-cosine 0.98 \
  --max-mean-abs 1.0
```

rolling-window 生成 smoke：

```bash
python engine/generate_fp16_pc.py \
  --engine plans/fp16_pc_engine.plan \
  --case-index 0 \
  --max-new-tokens 16 \
  --output reference/outputs/fp16_pc_engine_generation_smoke.json
```

## 7. 结论

`fp16_pc_engine` 已在 PC RTX2060 6GB 上完成构建和正确性验证。当前 TensorRT 图已经覆盖 Qwen2.5-1.5B 的完整 decoder-only FP16 baseline，包括 embedding、28 层 decoder、final RMSNorm 和 tied lm_head。

阶段 6 形成的 `network_builder.py` 和 `qwen_layer_builder.py` 可以作为后续 AWQ PrefillEngine、DecodeEngine、KV Cache 和 plugin 接入的图设计基础。后续阶段需要把 `build_prefill_engine.py`、`build_decode_engine.py` 从 smoke builder 替换为基于该真实图的 AWQ/plugin 版本。
