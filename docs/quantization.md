# AWQ 量化理论与本项目编程实现

本文说明本项目如何从 Hugging Face 原始 BF16/FP16 权重模型生成 AWQ INT4 模型，并进一步把 AWQ 量化权重接入 TensorRT Network、`AWQLinearPlugin` 和最终 engine。用户问题中提到的 “BP16” 在工程语境里对应当前 Qwen HF/AWQ 配置中的 `bfloat16`，本文统一写作 BF16；TensorRT 推理侧 activation 使用 FP16。

## 1. 当前量化产物状态

当前工程已有 AWQ 量化模型：

```text
models/awq_qwen2.5_1.5b/
```

该目录中的 `quantization_run.json` 记录了实际量化配置：

```json
{
  "source_model_dir": "/home/manchill/my_proj/jeston_qwen_1_5b_V2/models/hf_qwen2.5_1.5b",
  "calibration": "data/awq_calibration_seed.jsonl",
  "calibration_samples": 128,
  "max_calib_seq_len": 512,
  "quant_config": {
    "zero_point": true,
    "q_group_size": 128,
    "w_bit": 4,
    "version": "GEMM"
  },
  "export_compatible": false
}
```

`models/awq_qwen2.5_1.5b/config.json` 中的量化字段为：

```json
{
  "quantization_config": {
    "bits": 4,
    "group_size": 128,
    "modules_to_not_convert": null,
    "quant_method": "awq",
    "version": "gemm",
    "zero_point": true
  },
  "torch_dtype": "bfloat16"
}
```

当前模型主要维度：

```text
hidden_size = 1536
num_hidden_layers = 28
num_attention_heads = 12
num_key_value_heads = 2
intermediate_size = 8960
vocab_size = 151936
```

以第 0 层 `q_proj` 为例，实际 safetensors 中的 AWQ tensor 为：

```text
model.layers.0.self_attn.q_proj.qweight [1536, 192] int32
model.layers.0.self_attn.q_proj.qzeros  [12, 192] int32
model.layers.0.self_attn.q_proj.scales  [12, 1536] float16
```

这些 shape 正好对应：

```text
in_features = 1536
out_features = 1536
out_packed = out_features / 8 = 192
num_groups = in_features / group_size = 1536 / 128 = 12
```

embedding 和 norm 等非 Linear 权重仍保留 BF16：

```text
model.embed_tokens.weight [151936, 1536] bfloat16
model.norm.weight         [1536] bfloat16
```

当前工程没有单独保存 `lm_head.qweight`。`QwenLayerBuilder.final_logits()` 使用 tied embedding weight 构建最后的 logits MatMul，因此最终 `lm_head` 路径不是 `AWQLinearPlugin`，而是使用 embedding 权重作为 TensorRT constant。

## 2. AWQ 量化理论简述

AWQ 是 Activation-aware Weight Quantization，即“感知激活分布的权重量化”。它的目标是在不重新训练模型的情况下，把大部分 Linear 权重从 BF16/FP16 压缩到 INT4，同时尽量保持模型输出精度。

普通 weight-only 量化通常只看权重本身的范围，例如每组权重求 min/max，然后线性映射到 INT4。AWQ 的核心思想是：并不是所有权重通道对最终输出都同等重要，应该结合校准数据中真实 activation 的分布，保护对输出影响更大的通道。

简化理解：

```text
原始 Linear:
Y = X * W

AWQ:
1. 用校准数据跑模型，观察 X 的激活分布。
2. 根据 activation 重要性搜索/应用通道缩放。
3. 对缩放后的 W 做 group-wise INT4 量化。
4. 推理时使用 packed INT4 weight + scale + zero 做反量化近似。
```

AWQ 是 weight-only 量化：

- 权重是 INT4。
- activation 仍是 FP16/BF16。
- 运行时计算通常是 W4A16，即 INT4 weight + FP16 activation。

在本项目 TensorRT 推理中，最终采用：

```text
weight: AWQ INT4
activation: FP16
plugin output: FP16
```

## 3. Group-wise asymmetric INT4 量化

当前配置：

```text
w_bit = 4
q_group_size = 128
zero_point = true
version = GEMM
```

`w_bit=4` 表示每个量化权重值用 4 bit 表示，取值范围通常为：

```text
0..15
```

`q_group_size=128` 表示沿 `in_features` 方向每 128 个输入通道为一组。每组、每个输出通道都有自己的 scale/zero。

带 zero point 的 asymmetric 反量化可以写成：

```text
w_dequant = (q_int4 - q_zero) * scale
```

在本项目中，CUDA kernel 和 FP16 fallback dequant 都使用同一约定：

```text
qzeros 直接作为 zero point 使用，没有额外 +1 偏移。
```

这一点已经在 `AWQLinearPlugin` 单算子验证中确认，否则会出现明显数值误差。

## 4. HF BF16 原始模型如何量化成 AWQ INT4

本项目通过 `tools/quant_awq.py` 调用 AutoAWQ 完成量化。入口命令如下：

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

### 4.1 读取原始 HF 模型

`tools/quant_awq.py` 从 `configs/model_config.json` 读取原始 HF 模型路径：

```python
cfg = load_json(args.config)
model_dir = resolve_path(cfg["hf_model_dir"])
```

然后使用 AutoAWQ 加载模型：

```python
model = AutoAWQForCausalLM.from_pretrained(
    str(model_dir),
    torch_dtype="auto",
    trust_remote_code=True,
    safetensors=True,
    device_map=args.device_map,
    low_cpu_mem_usage=True,
)
```

这里 `torch_dtype="auto"` 会遵循模型 config 中的 dtype。当前 AWQ config 显示源模型 dtype 为 `bfloat16`。

### 4.2 准备校准文本

校准数据来自：

```text
data/awq_calibration_seed.jsonl
```

`tools/prepare_calibration.py` 和 `tools/quant_awq.py` 都会使用 tokenizer 的 chat template 把 messages 序列转成纯文本：

```python
prompt_to_text(tokenizer, item["messages"], add_generation_prompt=False)
```

也就是说，量化校准不是随便拿原始 JSON，而是按 Qwen tokenizer/chat template 生成模型真实会看到的输入文本。

当前量化实际使用：

```text
calibration_samples = 128
max_calib_seq_len = 512
```

### 4.3 调用 AutoAWQ 量化

量化配置在 `tools/quant_awq.py` 中构造：

```python
quant_config = {
    "zero_point": args.zero_point,
    "q_group_size": args.q_group_size,
    "w_bit": args.w_bit,
    "version": args.version,
}
```

实际传给 AutoAWQ：

```python
model.quantize(
    tokenizer,
    quant_config=quant_config,
    calib_data=calib_texts,
    max_calib_samples=len(calib_texts),
    max_calib_seq_len=args.max_calib_seq_len,
    n_parallel_calib_samples=args.n_parallel_calib_samples,
    export_compatible=args.export_compatible,
)
```

AutoAWQ 在内部完成：

1. 用校准样本跑模型，采集各 Linear 输入 activation 的统计信息。
2. 搜索/应用 AWQ 的通道缩放策略，保护重要通道。
3. 对 Linear 权重做 group-wise INT4 量化。
4. 生成 AutoAWQ GEMM layout 的 `qweight`、`qzeros`、`scales`。

### 4.4 保存 AWQ 模型

量化后保存：

```python
model.save_quantized(str(output_dir), safetensors=True, shard_size="5GB")
tokenizer.save_pretrained(output_dir)
```

并写出：

```python
quantization_run.json
```

用于记录源模型、校准数据和量化配置。

脚本还会把 tokenizer 文件复制到：

```text
models/tokenizer/
```

这样 rsync 到 Jetson 时 tokenizer 和 AWQ 模型路径都比较明确。

## 5. AWQ safetensors 中保存了什么

对每个被量化的 Linear，AutoAWQ 保存：

```text
<prefix>.qweight
<prefix>.qzeros
<prefix>.scales
```

以 `model.layers.0.self_attn.q_proj` 为例：

```text
qweight: [1536, 192] int32
qzeros:  [12, 192] int32
scales:  [12, 1536] float16
```

含义是：

- `qweight` 的第一维是 `in_features`。
- `qweight` 的第二维是 `out_features / 8`，因为每个 int32 打包 8 个 4-bit 权重。
- `qzeros` 的第一维是 `in_features / group_size`。
- `qzeros` 的第二维同样是 `out_features / 8`。
- `scales` 按 `[num_groups, out_features]` 保存，每个 group、每个输出通道一个 scale。

当前 decoder layer 中这些 Linear 会被 AWQ 化：

- `self_attn.q_proj`
- `self_attn.k_proj`
- `self_attn.v_proj`
- `self_attn.o_proj`
- `mlp.gate_proj`
- `mlp.up_proj`
- `mlp.down_proj`

embedding、RMSNorm weight、最终 tied embedding lm_head 等不走 AWQ INT4 plugin，而是作为 BF16/FP16 常量被 TensorRT 使用。

## 6. INT4 packing 与 AutoAWQ GEMM 顺序

AWQ GEMM layout 中，每个 int32 打包 8 个 INT4 值：

```text
32 bits / 4 bits = 8 values
```

逻辑上：

```text
qweight[in_col, pack_col]
    -> output columns:
       pack_col * 8 + 0
       pack_col * 8 + 1
       ...
       pack_col * 8 + 7
```

但是 AutoAWQ GEMM packing 的 nibble 顺序不是简单的 `0,1,2,3,4,5,6,7`。本项目验证后的顺序为：

```cpp
constexpr int reverse_order[8] = {0, 4, 1, 5, 2, 6, 3, 7};
```

代码位置：

```text
plugins/awq_linear_kernel.cu
engine/awq_weight_loader.py
```

这意味着逻辑输出列 lane 要先映射到 packed int32 中的 nibble 位置：

```cpp
int nibble = awq_nibble_for_logical_col(lane);
```

如果这个顺序错了，qweight/qzeros 解包出的通道会错位，Linear 输出会明显错误。

## 7. 本项目如何读取 AWQ 权重

AWQ 权重读取逻辑在：

```text
engine/awq_weight_loader.py
```

核心类有三个：

### 7.1 `AWQWeightLoader`

负责从 safetensors 懒加载原始 AutoAWQ tensor：

```python
def linear_pack(self, prefix: str) -> dict[str, np.ndarray]:
    return {
        "qweight": self.tensor(f"{prefix}.qweight"),
        "qzeros": self.tensor(f"{prefix}.qzeros"),
        "scales": self.tensor(f"{prefix}.scales"),
    }
```

该类不做反量化，保留 AutoAWQ 保存的 packed layout。

### 7.2 `AWQDequantFP16WeightLoader`

这是 fallback 路径，用 Python/Numpy 把 AWQ INT4 权重反量化回 FP16 矩阵，再交给 TensorRT 原生 MatrixMultiply。

它的主要用途是：

- 在 AWQ plugin 完全接好前构建 fallback engine。
- 验证 AWQ INT4 packed 权重的解包和反量化是否正确。

核心反量化公式：

```python
dequant = (
    (iweight - np.repeat(izeros, group_size, axis=0)).astype(np.float32)
    * np.repeat(scales.astype(np.float32), group_size, axis=0)
).astype(np.float16)
```

然后转置回 Hugging Face Linear 权重习惯的 `[out_features, in_features]`：

```python
return np.ascontiguousarray(dequant.T)
```

### 7.3 `AWQPluginWeightLoader`

这是最终 TensorRT AWQ plugin 路径使用的 loader。

它设置：

```python
use_awq_linear_plugin = True
```

使 `QwenLayerBuilder.linear()` 走：

```python
return self.awq_linear_plugin(x, prefix, name)
```

它不会把权重反量化成 FP16，而是把 qweight/qzeros/scales 整理成 plugin field：

```python
qweight = pack["qweight"].reshape(-1).astype(np.int32)
qzeros = pack["qzeros"].reshape(-1).astype(np.int32)
scales = pack["scales"].reshape(-1).astype(np.float16)
scales_bits = scales.view(np.int16)
```

返回给 TensorRT builder：

```python
{
    "qweight": qweight,
    "qzeros": qzeros,
    "scales_bits": scales_bits,
    "in_features": int(pack["qweight"].shape[0]),
    "out_features": int(pack["qweight"].shape[1] * 8),
    "group_size": group_size,
}
```

注意：`scales` 通过 `view(np.int16)` 传入，是为了用 TensorRT `PluginFieldType.INT16` 携带 FP16 bit pattern。C++ plugin creator 再把这些 bit 还原成 `half`。

## 8. AWQ 权重如何进入 TensorRT Network

在 `engine/network_builder.py` 中，当：

```python
weight_source == "awq_plugin"
```

会创建：

```python
weights = AWQPluginWeightLoader(model_dir)
layers = QwenLayerBuilder(trt, network, weights, dims, ...)
```

之后每次构建 Linear：

```python
def linear(self, x, prefix, name):
    if getattr(self.weights, "use_awq_linear_plugin", False):
        return self.awq_linear_plugin(x, prefix, name)
```

`QwenLayerBuilder.awq_linear_plugin()` 会：

1. 从 TensorRT plugin registry 找到 `AWQLinearPlugin` creator。
2. 调用 `weights.linear_plugin_fields(prefix)` 获取 qweight/qzeros/scales。
3. 构造 `PluginFieldCollection`。
4. 调用 `creator.create_plugin(...)`。
5. 通过 `network.add_plugin_v2([x], plugin)` 把 AWQLinearPlugin 加入 TensorRT network。

Python 侧关键代码结构：

```python
plugin_fields = [
    trt.PluginField("qweight", fields["qweight"], trt.PluginFieldType.INT32),
    trt.PluginField("qzeros", fields["qzeros"], trt.PluginFieldType.INT32),
    trt.PluginField("scales", fields["scales_bits"], trt.PluginFieldType.INT16),
    trt.PluginField("in_features", np.array([fields["in_features"]], dtype=np.int32), trt.PluginFieldType.INT32),
    trt.PluginField("out_features", np.array([fields["out_features"]], dtype=np.int32), trt.PluginFieldType.INT32),
    trt.PluginField("group_size", np.array([fields["group_size"]], dtype=np.int32), trt.PluginFieldType.INT32),
]
plugin = creator.create_plugin(f"{name}_awq_linear", trt.PluginFieldCollection(plugin_fields))
layer = self.network.add_plugin_v2([x], plugin)
```

## 9. AWQLinearPlugin 如何保存和使用权重

C++ plugin 文件：

```text
plugins/awq_linear_plugin.cpp
```

CUDA kernel 文件：

```text
plugins/awq_linear_kernel.cu
```

### 9.1 build 阶段接收权重

`AWQLinearPluginCreator::createPlugin()` 遍历 `PluginFieldCollection`：

```cpp
if (std::strcmp(f.name, "qweight") == 0) {
    qweight.assign(p, p + f.length);
} else if (std::strcmp(f.name, "qzeros") == 0) {
    qzeros.assign(p, p + f.length);
} else if (std::strcmp(f.name, "scales") == 0) {
    ...
}
```

对于 scales，Python 传入的是 int16 bit pattern，C++ 侧这样恢复：

```cpp
std::uint16_t bits = static_cast<std::uint16_t>(p[j]);
std::memcpy(&scales[j], &bits, sizeof(bits));
```

最终创建：

```cpp
new AWQLinearPlugin(name, in_features, out_features, group_size, qweight, qzeros, scales)
```

### 9.2 engine 序列化

`AWQLinearPlugin::serialize()` 会把以下内容写入 `.plan`：

```text
in_features
out_features
group_size
qweight_count
qzeros_count
scales_count
qweight data
qzeros data
scales data
```

因此 AWQ INT4 权重会进入 TensorRT engine plan。运行时不需要再从 AWQ safetensors 读取每层 qweight。

### 9.3 runtime 反序列化

runtime 加载 `.plan` 时，TensorRT 通过：

```cpp
deserializePlugin(...)
```

调用 AWQLinearPlugin 的反序列化构造函数，从 engine 的 serialized data 中恢复 host vector：

```cpp
qweight_host_
qzeros_host_
scales_host_
```

### 9.4 首次 enqueue 时拷贝到 GPU

plugin 第一次运行时调用：

```cpp
ensureDevice()
```

它会：

```cpp
cudaMalloc(&qweight_dev_, qweight_bytes)
cudaMalloc(&qzeros_dev_, qzeros_bytes)
cudaMalloc(&scales_dev_, scales_bytes)
cudaMemcpy(qweight_dev_, qweight_host_.data(), ...)
cudaMemcpy(qzeros_dev_, qzeros_host_.data(), ...)
cudaMemcpy(scales_dev_, scales_host_.data(), ...)
```

之后 CUDA kernel 从 device 侧 qweight/qzeros/scales 读取数据。

## 10. AWQLinearPlugin 的运行时反量化计算

CUDA wrapper：

```cpp
qwen_awq_linear_w4a16_fp16(...)
```

核心输入：

```text
x: FP16 activation
qweight: int32 packed INT4
qzeros: int32 packed INT4
scales: FP16
y: FP16 output
rows
in_features
out_features
group_size
```

通用反量化逻辑：

```cpp
int group = in_col / group_size;
int w = unpack_int4(qweight[in_col * out_packed + pack_col], nibble);
int z = unpack_int4(qzeros[group * out_packed + pack_col], nibble);
float scale = __half2float(scales[group * out_features + out_col]);
float xv = __half2float(x[row * in_features + in_col]);
acc += xv * (static_cast<float>(w - z) * scale);
```

最后：

```cpp
y[row * out_features + out_col] = __float2half(acc);
```

### 10.1 prefill 路径

prefill engine 输入 shape：

```text
[batch=1, seq_len=256, hidden]
```

`AWQLinearPlugin::enqueue()` 计算：

```text
rows = batch * seq_len = 256
```

此时走 general kernel：

```cpp
awq_linear_w4a16_kernel<<<grid, block, 0, stream>>>(...)
```

每个 CUDA thread 负责一个 `(row, out_col)`，内部串行遍历 `in_features`。

### 10.2 decode 路径

decode engine 输入 shape：

```text
[batch=1, seq_len=1, hidden]
```

`rows = 1`，走阶段 13 优化后的 packed-8 GEMV kernel：

```cpp
awq_linear_w4a16_gemv_pack8_kernel<<<grid, block, shared_bytes, stream>>>(...)
```

设计：

```text
grid.x = out_packed = out_features / 8
block.x = 128
一个 block 负责 8 个输出列
```

一个 block 只读取一次：

```cpp
packed_w = qweight[in_col * out_packed + pack_col]
packed_z = qzeros[group * out_packed + pack_col]
```

然后解出 8 个 lane，同时累加 8 个输出列。这个设计贴合 AutoAWQ GEMM 的 packed INT4 layout，是当前 decode 性能提升的关键。

## 11. 如何验证 AWQ 权重和 plugin 计算正确

本项目有两类验证。

### 11.1 权重结构验证

脚本：

```bash
python tools/validate_awq_linear.py --awq-model-dir models/awq_qwen2.5_1.5b
```

它会检查每一层关键 Linear 是否存在：

```text
qweight
qzeros
scales
```

覆盖模块：

- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj

输出：

```text
reference/outputs/awq_weight_validation.json
```

### 11.2 AWQLinearPlugin 单算子验证

脚本：

```bash
python engine/validate_awq_linear_plugin.py \
  --awq-model-dir models/awq_qwen2.5_1.5b \
  --plugin-library build/plugins/libqwen_trt_plugins.so \
  --prefix model.layers.0.self_attn.q_proj \
  --rows 1
```

验证流程：

1. 从 AWQ safetensors 读取 qweight/qzeros/scales。
2. 创建一个只包含 `AWQLinearPlugin` 的 TensorRT engine。
3. 直接调用 CUDA wrapper 得到 direct 输出。
4. 通过 TensorRT engine 执行 plugin 得到 actual 输出。
5. 用 `AWQDequantFP16WeightLoader` 反量化出的 FP16 权重做 reference。
6. 比较误差。

当前已验证结果保存在：

```text
reference/outputs/awq_linear_plugin_validation.json
```

历史最终有效验证值：

```text
mean_abs_error = 0.00018096684652846307
max_abs_error  = 0.0013048648834228516
output_dtype   = DataType.HALF
```

这个验证证明：

- qweight/qzeros/scales 的读取顺序正确。
- AutoAWQ nibble reorder 正确。
- qzeros 不需要额外 `+1`。
- TensorRT plugin enqueue 输出与直接 CUDA wrapper 输出一致。

## 12. AWQ 权重如何进入最终 prefill/decode engine

构建 prefill engine：

```bash
python engine/build_prefill_engine.py \
  --model-config configs/model_config.json \
  --build-config configs/build_config.json \
  --output plans/qwen2_5_1_5b_awq_prefill.plan \
  --weight-source awq_plugin \
  --plugin-library build/plugins/libqwen_trt_plugins.so
```

构建 decode engine：

```bash
python engine/build_decode_engine.py \
  --model-config configs/model_config.json \
  --output plans/qwen2_5_1_5b_awq_decode.plan \
  --weight-source awq_plugin \
  --plugin-library build/plugins/libqwen_trt_plugins.so \
  --past-len 255
```

构建时：

```text
AWQPluginWeightLoader
    -> qweight/qzeros/scales
    -> PluginFieldCollection
    -> AWQLinearPlugin
    -> network.add_plugin_v2
    -> TensorRT serialized engine
```

因此最终 `.plan` 中包含：

- `AWQLinearPlugin` layer。
- 每个 AWQLinearPlugin 序列化后的 qweight/qzeros/scales。
- 其他 TensorRT 原生层和常量。

runtime 加载 `.plan` 前仍必须加载：

```text
build/plugins/libqwen_trt_plugins.so
```

因为 `.plan` 保存的是 plugin layer 和数据，不保存 C++/CUDA 执行代码。

## 13. Prefill engine 与 decode engine 中 AWQ 的区别

| 项目 | Prefill Engine | Decode Engine |
|---|---|---|
| weight_source | `awq_plugin` | `awq_plugin` |
| Linear 权重 | AWQ INT4 qweight/qzeros/scales | AWQ INT4 qweight/qzeros/scales |
| activation | FP16 | FP16 |
| AWQLinearPlugin | 有 | 有 |
| Linear rows | `batch * seq_len = 256` | `batch * seq_len = 1` |
| AWQ kernel | general W4A16 kernel | packed-8 GEMV kernel |
| attention | full attention | KV cache decode attention |

也就是说，AWQ INT4 权重在 prefill 和 decode engine 中都存在；区别在于 decode 的 `rows == 1` 会触发专门优化过的 GEMV kernel。

## 14. 当前 AWQ 方案的边界

当前工程的 AWQ 方案是 weight-only W4A16：

- Linear 权重使用 INT4。
- activation 使用 FP16。
- RMSNorm、embedding、RoPE 常量、部分 final logits 路径仍是 BF16/FP16/FP32 常量或 TensorRT 原生层。
- 没有做 activation INT8/INT4 量化。
- 没有做 KV cache 量化。
- 没有把 plugin 迁移到 TensorRT 10 新 plugin 接口，当前仍使用 `IPluginV2DynamicExt`。

这种方案的优点是：

- 大幅减小 Linear 权重体积。
- 保持 activation FP16，数值风险较低。
- 可通过自定义 CUDA kernel 针对 Jetson decode-only 优化。

代价是：

- AWQLinearPlugin 内部要做 INT4 unpack 和反量化。
- 每个 plugin 实例需要管理 qweight/qzeros/scales。
- `.plan` 仍然较大，因为会序列化所有 AWQ 权重和 TensorRT 执行计划。

## 15. 常用命令记录

准备校准文本：

```bash
source /home/manchill/trt_env/bin/activate
python tools/prepare_calibration.py \
  --config configs/model_config.json \
  --input data/awq_calibration_seed.jsonl \
  --output reference/outputs/awq_calibration_text.jsonl
```

执行 AWQ 量化：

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

验证 AWQ 权重结构：

```bash
python tools/validate_awq_linear.py \
  --awq-model-dir models/awq_qwen2.5_1.5b
```

验证 AWQLinearPlugin 单算子：

```bash
python engine/validate_awq_linear_plugin.py \
  --awq-model-dir models/awq_qwen2.5_1.5b \
  --plugin-library build/plugins/libqwen_trt_plugins.so \
  --prefix model.layers.0.self_attn.q_proj \
  --rows 1
```

## 16. 小结

本项目的 AWQ 量化链路可以概括为：

```text
HF BF16 Qwen model
    -> AutoAWQ calibration with chat-template text
    -> AWQ INT4 qweight/qzeros/scales safetensors
    -> AWQPluginWeightLoader
    -> TensorRT PluginFieldCollection
    -> AWQLinearPlugin
    -> serialized TensorRT prefill/decode engine
    -> runtime W4A16 CUDA kernel
```

理论上，AWQ 用 activation-aware 的方式选择更适合模型真实输入分布的权重量化参数；工程上，本项目保留 AutoAWQ 的 packed GEMM layout，并在 TensorRT 中通过 `AWQLinearPlugin` 直接消费 qweight/qzeros/scales，避免把权重提前反量化成 FP16，从而实现 AWQ INT4 权重、FP16 activation 的 W4A16 推理。



```C++
class Model {
public:
    void infer() {}
};

class Detector {
private:
    std::shared_ptr<Model> model;

public:
    Detector(std::shared_ptr<Model> m) : model(m) {}   //构造函数，这里使用了成员初始化列表

    void run() {
        model->infer();
    }
};

int main() {
    auto model = std::make_shared<Model>();

    Detector d1(model);
    Detector d2(model);

    d1.run();
    d2.run();
}
```
