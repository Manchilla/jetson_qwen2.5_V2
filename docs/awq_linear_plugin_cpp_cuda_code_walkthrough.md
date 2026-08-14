# AWQLinearPlugin C++ 与 CUDA 配合机制代码走读

本文专门说明 `AWQLinearPlugin` 中 C++ wrapper 与 CUDA kernel 如何配合，以及为什么项目里需要同时写 `awq_linear_plugin.cpp` 和 CUDA 实现文件。

先澄清一个文件名：当前工程中没有 `plugins/awq_linear_plugin.cu`，对应的 CUDA 文件实际叫：

```text
plugins/awq_linear_kernel.cu
```

它承担的角色就是用户问题里说的 `awq_linear_plugin.cu`：实现 AWQ Linear 的 CUDA host wrapper 和 device kernel。

## 1. 一句话结论

`awq_linear_plugin.cpp` 负责把 AWQ Linear 包装成 TensorRT 能识别、能序列化、能放进 network、能在 runtime 调用的 plugin layer。

`awq_linear_kernel.cu` 负责真正的 GPU 计算：

```text
读取 qweight
读取 qzeros
读取 scales
执行 INT4 unpack
执行 group-wise dequant
执行 FP16 activation * dequant weight 的 matmul/GEMV
输出 FP16
```

也就是说：

| 逻辑 | 主要位置 |
|---|---|
| 从 AWQ safetensors 读取 qweight/qzeros/scales | `engine/awq_weight_loader.py` |
| 把权重作为 TensorRT PluginField 传入 plugin | `engine/qwen_layer_builder.py` |
| 接收 PluginField，保存 host vector | `plugins/awq_linear_plugin.cpp` |
| serialize/deserialize 到 `.plan` | `plugins/awq_linear_plugin.cpp` |
| runtime 第一次执行时 cudaMalloc/cudaMemcpy 到 device | `plugins/awq_linear_plugin.cpp` |
| 每次推理时从 device qweight/qzeros/scales 读数 | `plugins/awq_linear_kernel.cu` |
| INT4 unpack | `plugins/awq_linear_kernel.cu` |
| dequant | `plugins/awq_linear_kernel.cu` |
| matmul/GEMV 累加 | `plugins/awq_linear_kernel.cu` |
| 写 FP16 output | `plugins/awq_linear_kernel.cu` |

## 2. 为什么还要写一个 `.cpp`

因为 TensorRT plugin 不只是一个 CUDA kernel。TensorRT 需要的是一个完整的 layer 对象，它必须回答这些问题：

```text
这个 plugin 叫什么名字？
版本是多少？
有几个输入和输出？
输出 shape 怎么推导？
支持什么 dtype 和 tensor format？
构建 engine 时如何从 PluginField 创建实例？
如何把 plugin 状态写进 .plan？
runtime 如何从 .plan 反序列化回来？
执行到这个 layer 时该调用哪个 enqueue()？
plugin 对象生命周期如何释放？
```

这些都不是 CUDA device kernel 能表达的，它们属于 TensorRT C++ plugin ABI。因此需要 `awq_linear_plugin.cpp` 实现：

```cpp
class AWQLinearPlugin final : public IPluginV2DynamicExt {
  ...
};

class AWQLinearPluginCreator final : public IPluginCreator {
  ...
};

REGISTER_TENSORRT_PLUGIN(AWQLinearPluginCreator);
```

`awq_linear_kernel.cu` 只解决“怎么算”的问题；`awq_linear_plugin.cpp` 解决“TensorRT 怎样认识、保存、调用这个算子”的问题。

理论上也可以把 TensorRT plugin class 写在 `.cu` 里让 `nvcc` 编译，但这不是本项目采用的设计。分开写更清楚：

- `.cpp`：TensorRT 接口、序列化、生命周期、host 侧内存管理。
- `.cu`：CUDA device function、CUDA kernel、kernel launcher。

## 3. 整体链路

当前 AWQ Linear 的完整链路可以分成三段：

```text
一、构建 TensorRT network / build engine 阶段

1. AWQ safetensors
   -> 磁盘上的量化模型文件，里面保存每个 Linear 的 qweight/qzeros/scales。

2. AWQPluginWeightLoader.linear_plugin_fields(prefix)
   -> Python 侧按层名 prefix 读取对应的 qweight/qzeros/scales。
   -> qweight/qzeros 保持 packed INT4 的 int32 layout。
   -> scales 保持 FP16 数值，但转成 int16 bit pattern 方便传给 TensorRT PluginField。
   -> 同时计算 in_features、out_features、group_size。

3. QwenLayerBuilder.linear(...)
   -> 构建 transformer 子图时，每遇到一个 Linear 层，就判断当前是否使用 AWQ plugin path。
   -> 如果 weights.use_awq_linear_plugin=True，就不走 TensorRT 原生 MatrixMultiply，而是调用 awq_linear_plugin(...)。

4. QwenLayerBuilder.awq_linear_plugin(x, prefix, name)
   -> 从 TensorRT plugin registry 找到 AWQLinearPluginCreator。
   -> 把 qweight/qzeros/scales_bits/in_features/out_features/group_size 打包成 PluginFieldCollection。
   -> 调用 creator.create_plugin(...) 创建 C++ plugin 对象。

5. AWQLinearPluginCreator::createPlugin(...)
   -> C++ 侧遍历 PluginFieldCollection。
   -> 把 qweight 复制进 std::vector<int32_t> qweight。
   -> 把 qzeros 复制进 std::vector<int32_t> qzeros。
   -> 把 scales 的 int16 bit pattern 还原成 std::vector<half> scales。
   -> 读取 in_features/out_features/group_size。

6. new AWQLinearPlugin(...)
   -> 创建一个 TensorRT plugin layer 实例。
   -> 把 qweight/qzeros/scales 保存为 qweight_host_/qzeros_host_/scales_host_。
   -> 注意：这时权重还在 CPU host memory，没有拷到 GPU，也没有做 unpack/dequant。

7. network.add_plugin_v2([x], plugin)
   -> 把 AWQLinearPlugin 作为一个 TensorRT layer 加入 network。
   -> 对 TensorRT 来说，这个 layer 的输入是 FP16 activation x，输出是 FP16 activation y。
   -> qweight/qzeros/scales 不作为 network input tensor，而是 plugin 内部状态。

8. TensorRT builder.build_serialized_network(network, config)
   -> TensorRT 开始把 network 编译成 serialized engine。
   -> 编译过程中 TensorRT 会查询 plugin 的输出 shape、dtype、format、workspace 等信息。
```

```text
二、engine 序列化 / .plan 生成阶段

9. AWQLinearPlugin::getOutputDimensions(...)
   -> 告诉 TensorRT 输出 shape。
   -> 当前逻辑是输入最后一维 in_features 替换为 out_features。
   -> 例如 [batch, seq_len, in_features] -> [batch, seq_len, out_features]。

10. AWQLinearPlugin::supportsFormatCombination(...)
    -> 告诉 TensorRT 这个 plugin 支持 FP16 + linear tensor format。
    -> 这约束的是 activation 输入输出，不是 qweight 的 INT4 layout。

11. AWQLinearPlugin::getSerializationSize()
    -> 告诉 TensorRT 需要多少字节来保存 plugin 内部状态。
    -> 这些状态包括 in_features/out_features/group_size 和 qweight/qzeros/scales 三个 vector。

12. AWQLinearPlugin::serialize(buffer)
    -> 把 plugin 内部状态写进 TensorRT engine。
    -> 写入内容包括 qweight_count/qzeros_count/scales_count，以及 qweight/qzeros/scales 的真实数据。

13. .plan
    -> 最终生成的 TensorRT engine 文件。
    -> .plan 保存 plugin layer 的存在、plugin type/version、shape 信息和序列化后的权重数据。
    -> .plan 不保存 awq_linear_plugin.cpp 或 awq_linear_kernel.cu 的机器码。
    -> 运行时仍然必须加载 libqwen_trt_plugins.so 来提供 plugin 执行代码。
```

```text
三、runtime 反序列化 / 推理执行阶段

14. load_plugin_library("build/plugins/libqwen_trt_plugins.so")
    -> runtime 运行 .plan 前先加载 plugin 动态库。
    -> 加载后 REGISTER_TENSORRT_PLUGIN(AWQLinearPluginCreator) 才会把 creator 注册到 TensorRT registry。

15. runtime.deserialize_cuda_engine(plan_bytes)
    -> TensorRT 读取 .plan。
    -> 当发现 engine 里有 AWQLinearPlugin layer 时，会根据 plugin name/version 找到 AWQLinearPluginCreator。

16. AWQLinearPluginCreator::deserializePlugin(...)
    -> TensorRT 把 .plan 中保存的 serialData 交给 creator。
    -> creator 创建 AWQLinearPlugin(name, serialData, serialLength)。

17. AWQLinearPlugin(serialData)
    -> C++ plugin 从 serialData 中读回 in_features/out_features/group_size。
    -> 再读回 qweight_count/qzeros_count/scales_count。
    -> 最后恢复 qweight_host_/qzeros_host_/scales_host_。
    -> 注意：这时权重仍然在 CPU host vector 中。

18. context.execute_async_v3(stream)
    -> TensorRT 开始执行 engine。
    -> 执行到 AWQLinearPlugin layer 时，TensorRT 调用 AWQLinearPlugin::enqueue(...)。

19. AWQLinearPlugin::enqueue(...)
    -> 从 TensorRT 获得输入 activation 指针 inputs[0]。
    -> 从 TensorRT 获得输出 buffer 指针 outputs[0]。
    -> 从 inputDesc 计算 rows=batch*seq_len。
    -> 调用 ensureDevice() 确保 qweight/qzeros/scales 已经在 GPU 上。

20. AWQLinearPlugin::ensureDevice()
    -> 第一次 enqueue 时执行 cudaMalloc。
    -> 把 qweight_host_ 拷贝到 qweight_dev_。
    -> 把 qzeros_host_ 拷贝到 qzeros_dev_。
    -> 把 scales_host_ 拷贝到 scales_dev_。
    -> 后续 enqueue 会复用这些 device buffer，不再重复 cudaMalloc/cudaMemcpy。

21. qwen_awq_linear_w4a16_fp16(...)
    -> 这是 .cu 中暴露给 .cpp 调用的 CUDA host wrapper。
    -> 它接收 FP16 input 指针、device qweight/qzeros/scales 指针、FP16 output 指针和 stream。
    -> 根据 rows 判断走 general kernel 还是 decode GEMV kernel。

22. awq_linear_w4a16_kernel(...)
    -> rows > 1 时使用，常见于 prefill。
    -> 每个 thread 负责一个输出元素 y[row, out_col]。
    -> 在 for in_col 循环中读取 packed qweight/qzeros、执行 INT4 unpack、读取 scale、执行 dequant、累加 matmul。

23. awq_linear_w4a16_gemv_pack8_kernel(...)
    -> rows == 1 时使用，常见于 decode 单 token。
    -> 一个 block 负责一个 packed output column，也就是最多 8 个输出通道。
    -> 一次读取 packed_w/packed_z 后解出 8 个 lane，减少重复 global memory load 和重复 unpack。
    -> 使用 shared memory 做 block 内 reduction，最后写出 8 个 FP16 输出。

24. FP16 output
    -> CUDA kernel 把 float accumulator 转成 half 写入 outputs[0]。
    -> TensorRT 后续 layer 会继续把这个输出当成普通 FP16 activation 使用。
```

把上面压缩成一条完整箭头链路，就是：

```text
AWQ safetensors
  -> Python 读取并整理 qweight/qzeros/scales
  -> PluginFieldCollection
  -> C++ Creator 接收 field
  -> AWQLinearPlugin 保存 host 权重
  -> TensorRT network.add_plugin_v2
  -> TensorRT build engine
  -> plugin serialize 到 .plan
  -> runtime 加载 libqwen_trt_plugins.so
  -> runtime 反序列化 .plan
  -> plugin 从 serialData 恢复 host 权重
  -> execute_async_v3
  -> enqueue
  -> ensureDevice 拷贝权重到 GPU
  -> .cu host wrapper 选择 kernel
  -> CUDA kernel 执行 INT4 unpack + dequant + matmul/GEMV
  -> 写出 FP16 output
```

## 4. Python 侧：把 AWQ 权重整理成 PluginField

`engine/awq_weight_loader.py` 中的 `AWQPluginWeightLoader.linear_plugin_fields()` 负责读取并整理权重：

```python
pack = self.linear_pack(prefix)
qweight = np.ascontiguousarray(pack["qweight"].reshape(-1).astype(np.int32, copy=False))
qzeros = np.ascontiguousarray(pack["qzeros"].reshape(-1).astype(np.int32, copy=False))
scales = np.ascontiguousarray(pack["scales"].reshape(-1).astype(np.float16, copy=False))
group_size = int(pack["qweight"].shape[0]) // int(pack["scales"].shape[0])
return {
    "qweight": qweight,
    "qzeros": qzeros,
    "scales_bits": np.ascontiguousarray(scales.view(np.int16)),
    "in_features": int(pack["qweight"].shape[0]),
    "out_features": int(pack["qweight"].shape[1] * 8),
    "group_size": group_size,
}
```

这里有几个关键点：

- `qweight` 是 packed INT4，每个 `int32` 打包 8 个 4-bit weight。
- `qzeros` 也是 packed INT4，每个 `int32` 打包 8 个 zero point。
- `scales` 是 FP16，但 TensorRT `PluginField` 没有直接用 FP16 field 的路径，所以这里用 `scales.view(np.int16)` 保留 FP16 bit pattern。
- `out_features = qweight.shape[1] * 8`，因为 qweight 第二维是 packed output column 数。
- `group_size = qweight.shape[0] / scales.shape[0]`，因为 scales 的第一维是 group 数。

然后 `engine/qwen_layer_builder.py` 中的 `awq_linear_plugin()` 把这些数组塞进 TensorRT plugin field：

```python
plugin_fields = [
    self.trt.PluginField("qweight", fields["qweight"], self.trt.PluginFieldType.INT32),
    self.trt.PluginField("qzeros", fields["qzeros"], self.trt.PluginFieldType.INT32),
    self.trt.PluginField("scales", fields["scales_bits"], self.trt.PluginFieldType.INT16),
    self.trt.PluginField("in_features", np.array([fields["in_features"]], dtype=np.int32), self.trt.PluginFieldType.INT32),
    self.trt.PluginField("out_features", np.array([fields["out_features"]], dtype=np.int32), self.trt.PluginFieldType.INT32),
    self.trt.PluginField("group_size", np.array([fields["group_size"]], dtype=np.int32), self.trt.PluginFieldType.INT32),
]
plugin = creator.create_plugin(f"{name}_awq_linear", self.trt.PluginFieldCollection(plugin_fields))
layer = self.network.add_plugin_v2([x], plugin)
```

到这里，TensorRT network 中出现了一个 `AWQLinearPlugin` layer。它的输入是 FP16 activation `x`，权重不作为 TensorRT tensor input，而是作为 plugin field 进入 plugin 对象。

## 5. C++ Creator：读取 qweight、qzeros、scales 字段

`awq_linear_plugin.cpp` 中的 `AWQLinearPluginCreator::createPlugin()` 接收 Python 传来的 `PluginFieldCollection`。

关键代码：

```cpp
std::vector<std::int32_t> qweight;
std::vector<std::int32_t> qzeros;
std::vector<half> scales;
for (int i = 0; fc != nullptr && i < fc->nbFields; ++i) {
  PluginField const& f = fc->fields[i];
  if (std::strcmp(f.name, "qweight") == 0) {
    auto* p = static_cast<const std::int32_t*>(f.data);
    qweight.assign(p, p + f.length);
  } else if (std::strcmp(f.name, "qzeros") == 0) {
    auto* p = static_cast<const std::int32_t*>(f.data);
    qzeros.assign(p, p + f.length);
  } else if (std::strcmp(f.name, "scales") == 0) {
    auto* p = static_cast<const std::int16_t*>(f.data);
    scales.resize(f.length);
    for (int32_t j = 0; j < f.length; ++j) {
      std::uint16_t bits = static_cast<std::uint16_t>(p[j]);
      std::memcpy(&scales[j], &bits, sizeof(bits));
    }
  }
  ...
}
```

这里的“读取 qweight/qzeros/scales”发生在 CPU 侧，是 build engine 阶段的读取：

- `qweight.assign(...)`：把 Python field 中的 int32 数组复制进 C++ `std::vector<std::int32_t>`。
- `qzeros.assign(...)`：同理。
- `scales`：Python 传入的是 int16 bit pattern，C++ 用 `memcpy` 把 16-bit bits 原样恢复成 `half`。

注意，这里还没有执行 INT4 unpack，也没有执行 dequant，更没有执行 matmul。这里仅仅是把权重数据保存到 plugin 对象里。

最后 creator 创建 plugin：

```cpp
return new AWQLinearPlugin(
    name,
    in_features,
    out_features,
    group_size,
    std::move(qweight),
    std::move(qzeros),
    std::move(scales));
```

## 6. C++ Plugin：保存 host 权重

`AWQLinearPlugin` 构造函数把这些 vector 存起来：

```cpp
AWQLinearPlugin(
    std::string name,
    int in_features,
    int out_features,
    int group_size,
    std::vector<std::int32_t> qweight,
    std::vector<std::int32_t> qzeros,
    std::vector<half> scales)
    : name_(std::move(name)),
      in_features_(in_features),
      out_features_(out_features),
      group_size_(group_size),
      qweight_host_(std::move(qweight)),
      qzeros_host_(std::move(qzeros)),
      scales_host_(std::move(scales)) {}
```

成员变量是：

```cpp
std::vector<std::int32_t> qweight_host_;
std::vector<std::int32_t> qzeros_host_;
std::vector<half> scales_host_;
void* qweight_dev_{nullptr};
void* qzeros_dev_{nullptr};
void* scales_dev_{nullptr};
```

这里分成 host 和 device 两份：

- `*_host_`：CPU 侧保存，用于序列化进 `.plan`，也用于 runtime 反序列化后恢复。
- `*_dev_`：GPU 侧指针，第一次执行 `enqueue()` 时 lazy allocation。

## 7. C++ Plugin：为什么权重要 serialize 到 `.plan`

TensorRT build engine 时会调用：

```cpp
std::size_t getSerializationSize() const noexcept override;
void serialize(void* buffer) const noexcept override;
```

当前 `serialize()` 写入顺序是：

```cpp
write_bytes(ptr, in_features_);
write_bytes(ptr, out_features_);
write_bytes(ptr, group_size_);
std::size_t qweight_count = qweight_host_.size();
std::size_t qzeros_count = qzeros_host_.size();
std::size_t scales_count = scales_host_.size();
write_bytes(ptr, qweight_count);
write_bytes(ptr, qzeros_count);
write_bytes(ptr, scales_count);
write_vector(ptr, qweight_host_);
write_vector(ptr, qzeros_host_);
write_vector(ptr, scales_host_);
```

这意味着 `.plan` 里保存了：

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

所以 runtime 运行 `.plan` 时不需要再次从 AWQ safetensors 读取每层权重。权重已经跟着 engine plan 走了。

反序列化构造函数按同样顺序读回：

```cpp
read_bytes(ptr, in_features_);
read_bytes(ptr, out_features_);
read_bytes(ptr, group_size_);
read_bytes(ptr, qweight_count);
read_bytes(ptr, qzeros_count);
read_bytes(ptr, scales_count);
read_vector(ptr, qweight_host_, qweight_count);
read_vector(ptr, qzeros_host_, qzeros_count);
read_vector(ptr, scales_host_, scales_count);
```

这里仍然只是恢复 host 权重，不做计算。

## 8. C++ Plugin：第一次 enqueue 时把权重拷到 GPU

`AWQLinearPlugin::enqueue()` 开头会调用：

```cpp
if (!ensureDevice()) {
  return 1;
}
```

`ensureDevice()` 负责 lazy allocation：

```cpp
std::size_t qweight_bytes = qweight_host_.size() * sizeof(std::int32_t);
std::size_t qzeros_bytes = qzeros_host_.size() * sizeof(std::int32_t);
std::size_t scales_bytes = scales_host_.size() * sizeof(half);
if (cudaMalloc(&qweight_dev_, qweight_bytes) != cudaSuccess) return false;
if (cudaMalloc(&qzeros_dev_, qzeros_bytes) != cudaSuccess) return false;
if (cudaMalloc(&scales_dev_, scales_bytes) != cudaSuccess) return false;
if (cudaMemcpy(qweight_dev_, qweight_host_.data(), qweight_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
if (cudaMemcpy(qzeros_dev_, qzeros_host_.data(), qzeros_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
if (cudaMemcpy(scales_dev_, scales_host_.data(), scales_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
```

这里完成的是：

```text
host qweight_host_ -> device qweight_dev_
host qzeros_host_  -> device qzeros_dev_
host scales_host_  -> device scales_dev_
```

这一步仍然不做 INT4 unpack/dequant/matmul，只是把 packed 权重和 scale 搬到 GPU。这样 CUDA kernel 每次推理时可以直接从 device memory 读。

## 9. C++ Plugin：enqueue 只负责准备参数并调用 CUDA wrapper

`AWQLinearPlugin::enqueue()` 中还会根据输入 shape 计算 `rows`：

```cpp
int rows = 1;
for (int i = 0; i + 1 < inputDesc[0].dims.nbDims; ++i) {
  rows *= inputDesc[0].dims.d[i];
}
```

如果输入是：

```text
[batch, seq_len, in_features]
```

那么：

```text
rows = batch * seq_len
```

当前项目中常见情况：

```text
prefill: [1, 256, hidden] -> rows = 256
decode:  [1, 1, hidden]   -> rows = 1
```

然后 `enqueue()` 调用 CUDA wrapper：

```cpp
auto status = qwen_awq_linear_w4a16_fp16(
    static_cast<const half*>(inputs[0]),
    static_cast<const std::int32_t*>(qweight_dev_),
    static_cast<const std::int32_t*>(qzeros_dev_),
    static_cast<const half*>(scales_dev_),
    static_cast<half*>(outputs[0]),
    rows,
    in_features_,
    out_features_,
    group_size_,
    stream);
```

这段代码说明 C++ 的运行时职责是：

- 从 TensorRT 给的 `inputs[0]` 取 FP16 activation 指针。
- 从 plugin 自己的 `qweight_dev_/qzeros_dev_/scales_dev_` 取 device 权重指针。
- 从 TensorRT 给的 `outputs[0]` 取 FP16 output 指针。
- 传入 `rows/in_features/out_features/group_size`。
- 使用 TensorRT 传入的 `cudaStream_t stream`。

真正的计算不在这里发生，而是在 `qwen_awq_linear_w4a16_fp16()` 里 launch 的 CUDA kernel 中发生。

## 10. 头文件：C++ 与 CUDA 通过普通函数符号连接

`qwen_plugin_kernels.h` 是 C++ wrapper 与 CUDA 实现之间的契约：

```cpp
extern "C" {

cudaError_t qwen_awq_linear_w4a16_fp16(
    const half* x,
    const std::int32_t* qweight,
    const std::int32_t* qzeros,
    const half* scales,
    half* y,
    int rows,
    int in_features,
    int out_features,
    int group_size,
    cudaStream_t stream);

}
```

`awq_linear_plugin.cpp` include 这个头文件，因此它知道可以调用 `qwen_awq_linear_w4a16_fp16()`。

`awq_linear_kernel.cu` 中提供同名定义。CMake 把 `.cpp` 和 `.cu` 编译出的 object 链接进同一个 `libqwen_trt_plugins.so`，所以链接器能把这个函数符号连起来。

`extern "C"` 的作用是避免 C++ name mangling，让 `.cpp` 和 `.cu` 对这个函数名有一致的 ABI 认识。

## 11. CUDA wrapper：选择 prefill/general kernel 或 decode GEMV kernel

`awq_linear_kernel.cu` 中定义：

```cpp
extern "C" cudaError_t qwen_awq_linear_w4a16_fp16(
    const half* x,
    const std::int32_t* qweight,
    const std::int32_t* qzeros,
    const half* scales,
    half* y,
    int rows,
    int in_features,
    int out_features,
    int group_size,
    cudaStream_t stream) {
  int out_packed = (out_features + 7) / 8;
  if (rows == 1) {
    dim3 block(128);
    dim3 grid(out_packed);
    std::size_t shared_bytes = 8 * block.x * sizeof(float);
    awq_linear_w4a16_gemv_pack8_kernel<<<grid, block, shared_bytes, stream>>>(
        x, qweight, qzeros, scales, y, in_features, out_features, out_packed, group_size);
    return cudaGetLastError();
  }
  dim3 block(128);
  dim3 grid((out_features + block.x - 1) / block.x, rows);
  awq_linear_w4a16_kernel<<<grid, block, 0, stream>>>(
      x, qweight, qzeros, scales, y, rows, in_features, out_features, out_packed, group_size);
  return cudaGetLastError();
}
```

这个函数是 host wrapper，不是 device kernel。它运行在 CPU 侧，但由 `.cu` 编译，负责 launch GPU kernel。

关键逻辑：

- `out_packed = ceil(out_features / 8)`，因为每个 int32 打包 8 个输出通道的 INT4 值。
- `rows == 1` 时走 decode-only GEMV 优化：`awq_linear_w4a16_gemv_pack8_kernel`。
- `rows > 1` 时走 general kernel：`awq_linear_w4a16_kernel`。
- kernel launch 使用 `stream`，这个 stream 来自 TensorRT 的 `enqueue()`。

## 12. CUDA device helper：INT4 unpack 和 AutoAWQ nibble 顺序

`.cu` 中有两个非常关键的 device helper。

第一个是 `unpack_int4()`：

```cpp
__device__ __forceinline__ int unpack_int4(std::int32_t packed, int nibble) {
  std::uint32_t bits = static_cast<std::uint32_t>(packed);
  return static_cast<int>((bits >> (4 * nibble)) & 0xFU);
}
```

含义：

```text
一个 int32 = 32 bit
一个 INT4 = 4 bit
所以一个 int32 能装 8 个 INT4
```

`nibble` 表示取第几个 4-bit 槽：

```text
nibble=0 -> bits [3:0]
nibble=1 -> bits [7:4]
...
nibble=7 -> bits [31:28]
```

第二个是 `awq_nibble_for_logical_col()`：

```cpp
__device__ __forceinline__ int awq_nibble_for_logical_col(int logical_col_mod8) {
  constexpr int reverse_order[8] = {0, 4, 1, 5, 2, 6, 3, 7};
  return reverse_order[logical_col_mod8];
}
```

AutoAWQ GEMM layout 中，一个 packed int32 里的 8 个 nibble 不是简单对应逻辑输出列 `[0,1,2,3,4,5,6,7]`，而是有重排。当前工程验证出的顺序是：

```text
logical output col mod 8: 0 1 2 3 4 5 6 7
nibble index:            0 4 1 5 2 6 3 7
```

如果这里的顺序错了，qweight/qzeros 会解到错误的输出通道，结果会明显不对。

## 13. General kernel：prefill 多 rows 的矩阵乘

`awq_linear_w4a16_kernel` 用于 `rows > 1`，也就是 prefill 或一般 batch/sequence 场景：

```cpp
__global__ void awq_linear_w4a16_kernel(
    const half* x,
    const std::int32_t* qweight,
    const std::int32_t* qzeros,
    const half* scales,
    half* y,
    int rows,
    int in_features,
    int out_features,
    int out_packed,
    int group_size) {
  int row = blockIdx.y;
  int out_col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || out_col >= out_features) {
    return;
  }

  int pack_col = out_col >> 3;
  int nibble = awq_nibble_for_logical_col(out_col & 7);
  float acc = 0.0f;
  for (int in_col = 0; in_col < in_features; ++in_col) {
    int group = in_col / group_size;
    int w = unpack_int4(qweight[in_col * out_packed + pack_col], nibble);
    int z = unpack_int4(qzeros[group * out_packed + pack_col], nibble);
    float scale = __half2float(scales[group * out_features + out_col]);
    float xv = __half2float(x[row * in_features + in_col]);
    acc += xv * (static_cast<float>(w - z) * scale);
  }
  y[row * out_features + out_col] = __float2half(acc);
}
```

这段代码就是 AWQ Linear 的核心公式：

```text
y[row, out_col] =
  sum over in_col:
    x[row, in_col] * ((qweight_int4[in_col, out_col] - qzero_int4[group, out_col]) * scale[group, out_col])
```

逐行看关键索引：

```cpp
int row = blockIdx.y;
int out_col = blockIdx.x * blockDim.x + threadIdx.x;
```

每个 CUDA thread 负责一个 `(row, out_col)` 输出元素。

```cpp
int pack_col = out_col >> 3;
int nibble = awq_nibble_for_logical_col(out_col & 7);
```

- `pack_col = out_col / 8`，找到当前输出通道所在的 packed int32 列。
- `out_col & 7 = out_col % 8`，找到这个输出通道在 packed group 中的位置。
- `awq_nibble_for_logical_col()` 把逻辑列位置转换成真实 nibble index。

```cpp
int group = in_col / group_size;
```

AWQ 是 group-wise quantization。输入通道维度每 `group_size` 个通道共享一组 zero/scale。

```cpp
int w = unpack_int4(qweight[in_col * out_packed + pack_col], nibble);
int z = unpack_int4(qzeros[group * out_packed + pack_col], nibble);
```

这里发生真实的 device 侧 qweight/qzeros 读取和 INT4 unpack：

- `qweight` layout 视作 `[in_features, out_packed]`。
- `qzeros` layout 视作 `[num_groups, out_packed]`。
- 二者都先读 packed int32，再用 `unpack_int4()` 取出对应 4-bit 值。

```cpp
float scale = __half2float(scales[group * out_features + out_col]);
float xv = __half2float(x[row * in_features + in_col]);
acc += xv * (static_cast<float>(w - z) * scale);
```

这里发生 dequant 和 matmul 累加：

- `w - z`：zero point 校正。
- `* scale`：反量化成 float weight。
- `xv * dequant_weight`：activation 乘权重。
- `acc += ...`：沿 `in_features` 累加。

```cpp
y[row * out_features + out_col] = __float2half(acc);
```

最后把 float accumulator 转回 FP16 输出。

所以用户列出的这些逻辑中：

```text
执行 INT4 unpack
执行 dequant
执行 matmul
输出 FP16
```

都在 `.cu` 的 CUDA kernel 里。

## 14. Decode kernel：rows == 1 时的 packed-8 GEMV

decode 阶段通常一次只处理一个 token，所以 `rows == 1`。这时 general kernel 会让相邻 8 个输出列重复读取同一个 packed qweight/qzero。当前项目用 `awq_linear_w4a16_gemv_pack8_kernel` 优化这个场景。

核心代码：

```cpp
constexpr int kPackCols = 8;
int pack_col = blockIdx.x;
int base_out_col = pack_col * kPackCols;
float thread_acc[kPackCols] = {};

for (int in_col = threadIdx.x; in_col < in_features; in_col += blockDim.x) {
  int group = in_col / group_size;
  std::int32_t packed_w = qweight[in_col * out_packed + pack_col];
  std::int32_t packed_z = qzeros[group * out_packed + pack_col];
  float xv = __half2float(x[in_col]);
#pragma unroll
  for (int lane = 0; lane < kPackCols; ++lane) {
    int out_col = base_out_col + lane;
    if (out_col < out_features) {
      int nibble = awq_nibble_for_logical_col(lane);
      int w = unpack_int4(packed_w, nibble);
      int z = unpack_int4(packed_z, nibble);
      float scale = __half2float(scales[group * out_features + out_col]);
      thread_acc[lane] += xv * (static_cast<float>(w - z) * scale);
    }
  }
}
```

和 general kernel 相比，它的粒度变了：

- general kernel：一个 thread 负责一个输出列。
- decode packed-8 kernel：一个 block 负责一个 packed output column，也就是最多 8 个真实输出列。

这样做的好处是同一个 `packed_w` 和 `packed_z` 只读取一次，然后在 `lane=0..7` 中解出 8 个输出通道的 INT4 值。

每个 thread 只处理一部分 `in_col`：

```cpp
for (int in_col = threadIdx.x; in_col < in_features; in_col += blockDim.x)
```

所以每个 thread 得到的是 partial sum。随后用 shared memory 做 block 内 reduction：

```cpp
extern __shared__ float partial_sums[];
#pragma unroll
for (int lane = 0; lane < kPackCols; ++lane) {
  partial_sums[lane * blockDim.x + threadIdx.x] = thread_acc[lane];
}
__syncthreads();

for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
  if (threadIdx.x < stride) {
    for (int lane = 0; lane < kPackCols; ++lane) {
      partial_sums[lane * blockDim.x + threadIdx.x] +=
          partial_sums[lane * blockDim.x + threadIdx.x + stride];
    }
  }
  __syncthreads();
}
```

最后前 8 个 thread 写 8 个输出列：

```cpp
if (threadIdx.x < kPackCols) {
  int out_col = base_out_col + threadIdx.x;
  if (out_col < out_features) {
    y[out_col] = __float2half(partial_sums[threadIdx.x * blockDim.x]);
  }
}
```

decode kernel 里同样完成：

```text
读取 qweight/qzeros/scales
INT4 unpack
dequant
GEMV 累加
FP16 output
```

只是计算组织方式更贴近 packed INT4 layout。

## 15. `linear_smoke_kernel` 不是正式 AWQ path

`awq_linear_kernel.cu` 中还有一个：

```cpp
qwen_awq_linear_smoke_fp16(...)
linear_smoke_kernel(...)
```

它的输入是 already-dequantized FP16 weight：

```cpp
const half* dequant_weight
```

注释也写明：

```cpp
// This smoke kernel consumes already-dequantized FP16 weights. The real
// AWQ path will replace this loop with packed INT4 unpack + group dequant.
```

所以不要把 smoke kernel 和真实 AWQ INT4 plugin path 混淆。真实路径是：

```text
AWQLinearPlugin::enqueue()
  -> qwen_awq_linear_w4a16_fp16()
  -> awq_linear_w4a16_kernel() or awq_linear_w4a16_gemv_pack8_kernel()
```

## 16. CMake 如何把 `.cpp` 和 `.cu` 合成一个 plugin library

`plugins/CMakeLists.txt` 中：

```cmake
add_library(qwen_trt_plugins SHARED
  rmsnorm_kernel.cu
  awq_linear_kernel.cu
  rope_kv_cache_kernel.cu
  decode_attention_kernel.cu
  plugin_registry.cpp
)

target_sources(qwen_trt_plugins PRIVATE
  awq_linear_plugin.cpp
  rope_kv_cache_plugin.cpp
  decode_attention_plugin.cpp
)
```

也就是说：

```text
awq_linear_plugin.cpp -> C++ object
awq_linear_kernel.cu  -> CUDA object
两者一起链接进 libqwen_trt_plugins.so
```

运行时 Python 或 C++ 只需要加载：

```text
build/plugins/libqwen_trt_plugins.so
```

这个 `.so` 同时包含：

- `AWQLinearPluginCreator`
- `AWQLinearPlugin`
- `qwen_awq_linear_w4a16_fp16`
- CUDA device kernels

`.plan` 只保存 plugin name/version/serialized data，不保存这些执行代码。因此 build engine 和 runtime deserialize engine 前都要加载这个 `.so`。

## 17. 换一个角度：谁负责什么

### 17.1 `awq_linear_plugin.cpp` 负责 TensorRT layer 语义

主要职责：

```text
Plugin name/version
PluginCreator 注册
PluginField 解析
输出 shape 推导
dtype/format 声明
workspace 声明
serialize/deserialize
host/device 权重生命周期
enqueue 调用 CUDA wrapper
```

它回答的是：

```text
TensorRT 如何把这个 AWQ Linear 当成一个 layer？
```

### 17.2 `awq_linear_kernel.cu` 负责数值计算

主要职责：

```text
CUDA kernel launch
INT4 packed layout 解释
AutoAWQ nibble order
qweight/qzeros/scales device 读取
group-wise dequant
matrix multiply / decode GEMV
FP16 output writeback
```

它回答的是：

```text
这个 AWQ Linear 在 GPU 上到底怎么算？
```

## 18. 常见误区

### 18.1 误区：qweight/scales/qzeros 是 `.cu` 从文件读的

不是。

`.cu` 不读文件。文件读取发生在 Python 的 `AWQPluginWeightLoader`。`.cu` 只接收已经在 GPU 上的 device pointer：

```cpp
const std::int32_t* qweight
const std::int32_t* qzeros
const half* scales
```

### 18.2 误区：C++ plugin 里执行了 INT4 unpack

不是。

C++ 只保存和搬运 packed 数据。INT4 unpack 在 `.cu`：

```cpp
int w = unpack_int4(...);
int z = unpack_int4(...);
```

### 18.3 误区：dequant 后会生成一整张 FP16 weight 矩阵

真实 AWQ plugin path 不会提前生成完整 FP16 weight 矩阵。

它是在 CUDA kernel 的 inner loop 中即时执行：

```cpp
float dequant_w = static_cast<float>(w - z) * scale;
acc += xv * dequant_w;
```

这样可以避免把 INT4 权重膨胀成完整 FP16 权重，占用更多显存。

### 18.4 误区：`.cpp` 和 `.cu` 靠文件名自动关联

不是。

它们靠这些东西关联：

```text
qwen_plugin_kernels.h 中的函数声明
awq_linear_kernel.cu 中的同名函数定义
CMake 把两个 object 链接到同一个 .so
```

## 19. 最小心智模型

可以把 `AWQLinearPlugin` 理解成两层：

```text
TensorRT 外壳层：awq_linear_plugin.cpp
  - 我是谁
  - 输入输出是什么
  - 权重怎么进 .plan
  - runtime 怎么恢复
  - enqueue 时调用哪个 CUDA 函数

CUDA 计算层：awq_linear_kernel.cu
  - packed INT4 怎么读
  - nibble 顺序怎么映射
  - zero/scale 怎么反量化
  - matmul/GEMV 怎么并行
  - FP16 output 怎么写
```

最终执行时是：

```text
TensorRT engine 执行到 AWQLinearPlugin layer
  -> 调用 AWQLinearPlugin::enqueue()
  -> enqueue() 准备指针和 shape
  -> 调用 qwen_awq_linear_w4a16_fp16()
  -> CUDA wrapper 选择 kernel
  -> CUDA kernel 完成 unpack/dequant/matmul
  -> 写出 FP16 tensor
```

所以问题“plugin 里读取 qweight、读取 scales、读取 qzeros、执行 INT4 unpack、执行 dequant、执行 matmul、输出 FP16 的逻辑是在 cu 还是 cpp 中？”可以精确回答为：

```text
qweight/qzeros/scales 的 build-time 字段读取：cpp
qweight/qzeros/scales 的 runtime device 指针读取：cu
qweight/qzeros/scales 从 host 拷到 device：cpp
INT4 unpack：cu
dequant：cu
matmul/GEMV：cu
FP16 output：cu
TensorRT plugin 注册、序列化、shape/type、enqueue：cpp
```
