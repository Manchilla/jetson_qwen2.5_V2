# V2 项目求职包装：硕士校招端侧部署方向

本文面向嵌入式 AI、端侧推理、TensorRT/CUDA、模型部署和推理优化岗位，说明如何把本项目写成简历项目，以及面试官可能从哪些角度追问。

本文只使用当前 checkout 和 Jetson 已记录的结果。项目仍有未提交修改，正式投递前应重新跑一遍验证命令，并以最终报告中的数字为准。

## 1. 项目定位

### 1.1 推荐项目名称

**Jetson Orin Nano 端侧 Qwen2.5-1.5B AWQ INT4 TensorRT 推理系统**

英文可以写成：

**Edge Deployment of Qwen2.5-1.5B with AWQ INT4 TensorRT Runtime on Jetson Orin Nano**

### 1.2 一句话定位

面向 Jetson Orin Nano 8GB，完成 Qwen2.5-1.5B-Instruct 从 AWQ INT4 权重、TensorRT prefill/decode engine、CUDA plugin 到 C++ runtime 的端侧推理链路，并通过 KV cache、GQA decode attention 和 decode-only GEMV 优化降低单 token 推理开销。

### 1.3 这个项目真正体现的能力

它不是“用现成框架部署一个模型”，而是一个小型端侧推理系统，覆盖了：

- 模型压缩：AWQ INT4、W4A16、group size 128。
- Engine 构建：用 TensorRT Network API 手工搭建 Qwen decoder graph。
- 运行时：C++ 加载 TensorRT plan，管理输入、输出、KV cache 和 decode loop。
- CUDA 优化：实现 AWQ Linear、RoPE+KV cache update、decode attention 三类 plugin/kernel。
- 端侧工程：在 Jetson 上编译、部署、运行和 benchmark，并记录共享内存峰值。
- 正确性闭环：HF reference -> FP16 TensorRT baseline -> AWQ plugin -> Jetson engine。

## 2. 简历中的推荐写法

### 2.1 一页简历版

**Jetson Orin Nano 端侧 Qwen2.5-1.5B AWQ INT4 TensorRT 推理系统**  | 个人项目

- 面向 Jetson Orin Nano 8GB，基于 TensorRT/CUDA/C++ 完成 Qwen2.5-1.5B-Instruct 端侧推理链路；采用 AWQ INT4 W4A16 权重、FP16 activation 和 batch=1 部署，构建 28 层 prefill/decode engine。
- 设计 C++ token-level runtime：加载 TensorRT plan、绑定 `input_ids`/`logits`/每层 K/V cache，执行一次 prefill 后进入单 token decode loop，并通过 `past_len` 和 `current_len` 管理动态 KV cache。
- 实现 `AWQLinearPlugin`、`RoPEKVCacheUpdatePlugin` 和 `DecodeAttentionPlugin`；针对 decode-only `rows=1` 场景实现 packed INT4 GEMV，并移除 RoPE plugin 中不必要的 device-to-device copy。
- 在 Jetson context=256、batch=1 的最终 benchmark 中，prefill 为 14.906 tok/s，decode 为 15.186 tok/s（65.84 ms/token）；tegrastats 峰值 RAM 分别为 4315 MB 和 4139 MB。
- 建立 HF/FP16/AWQ/Jetson 分层验证流程：FP16 TensorRT 与 HF reference cosine 达到 0.9999756、top-10 logits 全部重合；AWQ Linear plugin mean absolute error 为 1.81e-4。

### 2.2 更强调 CUDA 优化的版本

- 针对 Qwen2.5-1.5B 在 Jetson Orin Nano 上的 decode 瓶颈，将 decoder Linear 的 AWQ INT4 解码实现为 TensorRT plugin，并针对 `M=1` decode 输入增加 GEMV 路径；通过 packed 8-output block、INT4 nibble unpack 和 qweight/qzero/scale 访问优化，将最终 decode benchmark 提升至 15.186 tok/s。
- 将 RoPE、K/V cache 写入和 decode attention 拆分为两个 TensorRT plugin：RoPE plugin 输出旋转后的 Q/K 并原地写入 K/V cache，DecodeAttention plugin 按 GQA 映射读取历史 cache，计算 `softmax(QK^T/sqrt(d))V`。
- 使用 CUDA event、非默认 stream、buffer reuse 和固定 decode shape 重新设计 benchmark harness，避免每轮 CPU-GPU synchronize 把调度开销混入 kernel latency。

### 2.3 更强调系统部署的版本

- 完成从 PC/WSL 侧 HF reference 与 AWQ 量化，到 Jetson 侧 TensorRT engine 构建、plugin 编译、C++ runtime 执行和 tegrastats 监控的部署闭环。
- 将文本前处理与模型 runtime 解耦：Python `qwen_text_cli.py` 负责 tokenizer/chat template，C++ `qwen_trt_cli` 负责 token-level TensorRT 推理；明确了 tokenizer 边界、engine 边界和 runtime 边界。
- 结合 Jetson 8GB 统一内存约束分析 engine 权重、activation、KV cache 和 CUDA/TensorRT runtime 的占用，避免把 `torch_cuda_peak_allocated` 误认为整机显存峰值。

## 3. 推荐的面试自我介绍

### 3.1 30 秒版本

我做的是一个 Jetson Orin Nano 上的 Qwen2.5-1.5B 端侧推理项目。模型侧采用 AWQ INT4 W4A16，engine 侧把 Qwen decoder 拆成 prefill 和 decode 两条 TensorRT 路径，runtime 侧用 C++ 管理 KV cache 和 autoregressive decode。为了适配 Jetson 上 decode 的小矩阵场景，我实现了 AWQ Linear、RoPE/KV cache update 和 decode attention 三个 CUDA/TensorRT plugin，并针对 `M=1` 增加 GEMV 路径。最终在 context=256、batch=1 的 Jetson benchmark 中，decode 达到约 15.19 tok/s，整机 RAM 峰值约 4.14 GB，同时用 HF reference 和 FP16 baseline 做了数值正确性验证。

### 3.2 两分钟版本

这个项目的目标是在 Jetson Orin Nano 8GB 上落地一个可解释、可验证的 Qwen2.5-1.5B 推理 runtime。首先在 PC/WSL 侧准备 HF reference 和 AWQ INT4 权重，然后通过 TensorRT Network API 手工构建 Qwen decoder。prefill 阶段一次处理整个 prompt，并将每层 prompt 的 K/V 写入外部 cache；decode 阶段每次只处理一个新 token，通过 `past_len` 读取历史 cache，从而避免重复计算整个上下文。

性能瓶颈主要在 decode 的小 batch、小矩阵 Linear 和 attention cache 访问。为此我实现了 AWQLinearPlugin，在 plugin 中直接读取 packed INT4 `qweight/qzeros/scales`，而不是先把整层权重膨胀成 FP16；对于 decode 的单行矩阵乘增加 GEMV 分支。同时实现 RoPEKVCacheUpdatePlugin 和 DecodeAttentionPlugin，使 RoPE、KV cache 写入和 GQA decode attention 接入 TensorRT graph。**优化和 benchmark 阶段使用 CUDA event、非默认 stream、buffer reuse 和固定 `(1,1)` decode shape，避免同步与重复分配干扰测量。**

最终在 Jetson context=256、batch=1、FP16 activation 的条件下，prefill 约 14.91 tok/s，decode 约 15.19 tok/s，decode 单 token 平均延迟约 65.84 ms，tegrastats 峰值 RAM 约 4139 MB。**正确性上先用 FP16 TensorRT 对齐 HF reference，再验证 AWQ Linear plugin 和最终 engine；FP16 logits cosine 为 0.9999756，top-10 全部重合。**当前 C++ runtime 的 tokenizer 仍由 Python wrapper 提供，C++ 部分从 `input_ids` 开始负责真正的 TensorRT 推理。

## 4. 技术亮点如何讲

### 4.1 Prefill/decode 分离

不要只说“用了两个 engine”，要说清楚两条路径的计算特征：

- Prefill：输入是整个 prompt，当前 engine 的固定输入长度为 256；通过 causal full attention 一次处理 prompt，并把 prompt K/V 写入 cache。
- Decode：输入 shape 是 `(1, 1)`，每一步只处理新 token；通过 `past_len` 定位新 token 的 RoPE position，并读取历史 K/V cache。
- 这样做的核心原因是两阶段的算术强度和 shape 完全不同。Prefill 更接近大矩阵和序列并行，decode 更接近小矩阵、低 batch、cache 访问受限。

### 4.2 `last_token_index`、`token_idx`、`past_len` 的区别

这是很容易被问到的概念题：

| 名称 | 所在阶段 | 作用 |
|---|---|---|
| `input_ids` | prefill/decode | 模型真正消费的 token id；prefill 是 prompt，decode 是上一步采样出的 token |
| `last_token_index` | prefill | 从固定长度 prefill 输出中选出真实 prompt 最后一个位置的 logits，避免 padding 位置影响采样 |
| `past_len` | decode | 告诉 RoPE 和 attention 当前 cache 中已有多少 token；当前 decode 新 token 的 position 是 `past_len` |
| `current_len` | C++ runtime | `KVCacheManager` 对 cache 长度的 host 侧状态；prefill 后设为 prompt length，decode 每步加 1 |
| `next_token` | C++ runtime | greedy sampler 从上一步 logits 中选出的 token，作为下一次 decode 的 `input_ids` |

面试时可以用一句话总结：`last_token_index` 解决 prefill 输出取哪个位置，`past_len` 解决 decode 在 cache 中位于哪个位置，`next_token` 解决下一次真正输入哪个 token。

### 4.3 KV cache 语义

当前实现的 cache 约定是：

- K cache 保存 RoPE 之后的 K。
- V cache 保存原始 V，不做 RoPE。
- prefill 的 RoPE plugin 对整个 prompt 写入 K/V cache。
- decode 的 RoPE plugin 只处理当前一个 token，并把新的 K/V 写到 `past_len` 对应位置。
- DecodeAttention plugin 读取当前 Q、历史 K cache 和历史 V cache，按 GQA 完成 attention。

当前模型参数为 `num_attention_heads=12`、`num_key_value_heads=2`、`head_dim=128`，因此是 GQA。对于 query head `q_head`，KV head 映射为：

```text
kv_head = q_head / (q_heads / kv_heads)
        = q_head / 6
```

### 4.4 AWQ INT4 plugin

项目不是把 AWQ 权重先全部反量化成 FP16 再交给 TensorRT，而是让 plugin 直接读取：

```text
qweight + qzeros + scales
```

并在 kernel 内完成 INT4 unpack、zero-point/scale 还原和乘加。这样做的价值是：

- 减少 FP16 权重常量的显存占用。
- 避免 engine 构建时将量化权重整体膨胀。
- 可以针对 decode `M=1` 的形状使用 GEMV，而不是沿用更适合大矩阵的 GEMM 路径。
- 把 TensorRT graph 中的 Linear 节点与自定义 CUDA 实现连接起来。

AWQ 的 nibble 映射和 packed layout 是高风险点。面试时应该说明自己用单 plugin TensorRT validation、direct C ABI 对比和最终 engine 三层验证，而不是只凭输出“看起来合理”。

### 4.5 为什么要自定义 TensorRT plugin

可以这样回答：

1. AWQ packed INT4 权重和 decode-only GEMV 不是标准 TensorRT Linear 的直接表达形式。
2. RoPE、K/V cache 原地写入和 decode attention 的边界需要明确控制，标准层组合会产生额外 tensor 或 copy。
3. Jetson 上 decode 是低 batch、小 shape、内存访问敏感场景，plugin 可以针对实际 shape 设计 block、shared memory 和 cache 访问。
4. plugin 仍然作为 TensorRT graph 的节点存在，因此 runtime 可以继续用 TensorRT 的 engine serialization、tensor binding 和 enqueue 机制。

### 4.6 当前 tokenizer 边界

当前“完整文本推理”由两个层次组成：

```text
Python qwen_text_cli.py
    text -> chat template -> input_ids
    generated_ids -> decoded text

C++ qwen_trt_cli
    input_ids -> prefill/decode TensorRT -> generated_ids
```

这不是缺陷需要回避，而是要准确表达边界：

- 已完成的是 C++/TensorRT token-level runtime 和 Python-to-C++ 端到端文本包装。
- 尚未完成的是 tokenizer 在 C++ binary 内部的集成。
- `qwen_trt_cli --prompt` 目前不能独立完成 tokenizer；真正可靠的 C++ 输入是 `--input-ids`。

## 5. 已验证指标与证据

### 5.1 可以直接写进简历的指标

| 指标 | 当前证据 | 建议写法 |
|---|---|---|
| 模型 | Qwen2.5-1.5B-Instruct，28 layers | “部署 Qwen2.5-1.5B-Instruct 端侧推理” |
| 量化 | AWQ INT4 W4A16，group size 128 | “采用 AWQ INT4 W4A16，FP16 activation” |
| Prefill | context=256，14.906 tok/s，17.176 s/256 tokens | “prefill 约 14.91 tok/s” |
| Decode | context=256，65.84 ms/token，15.186 tok/s | “decode 约 15.19 tok/s” |
| 共享内存峰值 | prefill 4315/7620 MB，decode 4139/7620 MB | “Jetson 统一内存峰值约 4.14 GB” |
| Engine size | prefill 1551.12 MB，decode 1541.31 MB | 只在端侧资源约束问题中使用 |
| FP16 correctness | cosine=0.9999756，top10 overlap=10/10 | “FP16 TensorRT 与 HF reference 对齐” |
| AWQ Linear plugin | mean abs error=1.81e-4，max abs error=1.30e-3 | “单 plugin 数值误差验证通过” |
| KV cache | K/V 总显式分配约 29.36 MB | 解释 cache 设计时使用，不等同整机峰值 |

### 5.2 指标使用时的限定条件

所有性能数字都必须带上条件：

```text
Jetson Orin Nano / batch=1 / context=256
AWQ INT4 W4A16 / FP16 activation
prefill 或 decode engine 单独 benchmark
```

不要把 prefill tok/s 和 decode tok/s 混成一个端到端生成速度，也不要把 `torch_cuda_peak_allocated_mb` 写成 Jetson 总显存占用。Jetson 使用统一内存，整机峰值应以 `tegrastats` 为准。

当前 `docs/optimization_benchmark.md` 中的最终 step 8 是 15.186 tok/s；早期 stage 记录中的 3.735 tok/s 是优化前 baseline。简历只使用最终 benchmark JSON/report 的数字，并保留 benchmark commit 和配置条件。

## 6. 面试官高概率追问

### 6.1 “为什么 prefill 和 decode 要拆成两个 engine？”

回答主线：

Prefill 的输入长度是整个 prompt，attention 需要处理 prompt 内部的 causal token-to-token 关系；decode 每次只有一个新 token，主要读取历史 KV cache。两者的输入 shape、并行度、矩阵乘规模和 memory access pattern 不同。拆开后可以分别选择固定 shape、plugin 路径和优化策略，也能在 decode 阶段避免重复计算历史 token。

### 6.2 “一次生成的完整 runtime 顺序是什么？”

回答主线：

1. Python tokenizer 应用 chat template，生成 `input_ids`。
2. C++ runtime 加载 plugin、反序列化 prefill/decode plan，分配 KV cache。
3. Prompt padding 到 prefill engine 的固定长度，并设置 `last_token_index=prompt_len-1`。
4. Prefill graph 完成 embedding、28 层 decoder、final norm/lm_head，输出真实 prompt 最后位置的 logits，同时写入 prompt K/V cache。
5. C++ greedy sampler 得到第一个 `next_token`。
6. 每次 decode 将 `next_token` 和 `past_len` 送入 decode engine；RoPE plugin 更新当前 Q/K 和 cache，DecodeAttention 读取历史 K/V，最后输出当前 token logits。
7. 采样下一个 token，`cache.advance(1)`，直到 EOS 或达到 `max_new_tokens`。
8. Python wrapper 把生成的 token ids decode 成文本。

### 6.3 “prefill 的 padding 会不会导致错误？”

不会直接把 padding 位置作为答案，因为 prefill graph 额外接收 `last_token_index`，最终 logits 通过 gather 取真实 prompt 最后位置。padding 主要是为了适配固定 engine shape；但 attention 仍需要正确的 causal/padding 语义，且采样位置必须显式指定。

### 6.4 “KV cache 具体存什么？K 和 V 都做 RoPE 吗？”

当前实现保存 RoPE 后的 K 和原始 V。Q/K 使用相同的位置旋转规则，V 不参与 RoPE。prefill 将整个 prompt 的 K/V 写入 cache，decode 只在 `past_len` 位置追加当前 token 的 K/V，然后 attention 读取 `[0, past_len]` 的有效历史范围。

### 6.5 “为什么 decode attention 使用 GQA？”

模型有 12 个 query heads，但只有 2 个 KV heads。每 6 个 query heads 共享一个 KV head，减少 K/V cache 的容量和带宽。kernel 中通过 `q_head / 6` 做映射，再计算当前 query head 对共享 KV head 的 attention。

### 6.6 “AWQ 量化和普通 INT8 有什么不同？”

AWQ 是面向权重的 activation-aware weight quantization；本项目使用 4-bit weight、FP16 activation，也就是 W4A16。kernel 需要读取 packed INT4 权重、zero point 和 scale，并按 group size 128 还原。它不是把 activation 也量化成 INT4，因此 Linear plugin 的主要工作是低比特权重解包和 FP16 activation 乘加。

### 6.7 “为什么 decode 要单独做 GEMV？”

decode 每一步通常是 `M=1`，只有一个 token。通用 GEMM 的 tile 和线程组织不一定适合单行输入，可能产生较多无效并行或 launch/访存开销。项目对 `rows==1` 使用 decode-only GEMV，按 packed block 组织输出和 INT4 权重访问；prefill 的多 token 输入则保留更适合矩阵计算的路径。

### 6.8 “你怎么证明 plugin 是对的？”

回答验证分层：

- 先验证 AWQ 权重 manifest、qweight/qzeros/scales 数量和 shape。
- 对 AWQ Linear plugin 做单层 TensorRT plan 与 direct C ABI 对比。
- 用 FP16 TensorRT engine 对齐 HF reference，隔离 RoPE、RMSNorm、attention 和 lm_head 问题。
- 再接入 AWQ plugin 和完整 28 层 engine。
- 最后在 Jetson 上验证 plan 反序列化、KV cache binding、prefill logits、decode loop 和 benchmark。

### 6.9 “你遇到过什么最难的 bug？”

推荐讲 RoPE 语义和 decode attention：

Qwen2 使用 first-half/second-half 的 `rotate_half` 配对，不能简单按相邻偶数/奇数维度配对。修正 RoPE 后，再确认 K cache 存的是旋转后的 K、V cache 存原始 V；同时将原本只复制最后一个 V 的 smoke kernel 改为按 GQA 映射执行完整 `softmax(QK^T/sqrt(D))V`。这个问题体现了“数值正确性、cache 语义和 kernel 实现”三者必须一起验证。

### 6.10 “为什么 benchmark 需要改 measurement harness？”

如果每次 iteration 都 CPU 等待 GPU，会把同步、调度和 host overhead 混进 token latency。项目改用独立 CUDA stream、CUDA event 记录 start/end、warmup 后统一 synchronize，并复用 input/output/KV buffer；decode 还固定输入 shape `(1,1)`，保证测到的是目标 engine 路径而不是反复分配和 shape profile 的额外开销。

### 6.11 “C++ runtime 没有 tokenizer，算完整部署吗？”

要诚实回答：当前是工程级端到端文本推理，但不是单个 C++ binary 的纯文本闭环。Python wrapper 负责 chat template、tokenize 和 decode，C++ runtime 负责 token-level TensorRT 推理。这样划分让模型 runtime 保持轻量，也便于先验证 TensorRT/CUDA 部分；如果要产品化成纯 C++ 服务，还需要集成与 Hugging Face 完全一致的 BPE、special tokens 和 chat template。

### 6.12 “如果继续优化，你会做什么？”

可以按收益和风险排序：

1. 扩展 context=512/1024，重新测量 prefill/decode 和 cache memory。
2. 继续减少 RoPE/cache update 的 workspace 和 copy。
3. 优化 DecodeAttention 的并行归约、shared memory 和长上下文访问。
4. 为 runtime 增加真正的 sampling 配置，而不是当前主要使用 greedy。
5. 将 tokenizer 或文本服务层集成到更稳定的 C++/服务接口，并做多轮对话和并发测试。
6. 增加端到端首 token latency、生成阶段 latency、功耗和温度记录，而不是只测 engine 单步。

## 7. 面试时不要过度包装的内容

| 不建议的说法 | 更准确的说法 |
|---|---|
| “我实现了完整大模型框架” | “我实现了面向单模型、batch=1 的 TensorRT/CUDA 端侧 runtime 原型” |
| “C++ runtime 支持自然语言 prompt” | “Python wrapper 完成 tokenizer，C++ runtime 从 `input_ids` 开始推理” |
| “纯 CUDA 手写了整个 Transformer” | “TensorRT graph 负责主干，关键 Linear/RoPE/cache/decode attention 通过 custom plugin/kernel 接入” |
| “端到端生成速度是 15.19 tok/s” | “context=256、batch=1 的 decode engine benchmark 为 15.19 tok/s” |
| “显存占用 28 MB” | “显式 KV cache 分配约 29.36 MB；Jetson 整机 tegrastats 峰值约 4.14 GB” |
| “所有上下文长度都验证过” | “当前正式 benchmark 为 context=256，512/1024 仍需扩展验证” |
| “完成了动态 batch 服务” | “当前主要验证 batch=1、固定 profile 和单请求 CLI” |

## 8. 适合展示的代码阅读路线

面试官要求现场打开代码时，推荐按这条路线走：

1. `tools/qwen_text_cli.py`：说明 text -> input_ids 和 generated_ids -> text 的边界。
2. `app/main.cpp`：说明 `--input-ids` 如何进入 `RuntimeOptions`。
3. `runtime/llm_runtime.cpp::LLMRuntime::generate()`：说明 prefill、采样、decode loop 和 `past_len` 更新。
4. `runtime/trt_engine_runner.cpp`：说明 plan 反序列化、tensor address binding 和 `enqueueV3()`。
5. `runtime/kv_cache_manager.cpp`：说明 cache 的分配、layer slice 和 `current_len`。
6. `engine/network_builder.py::build_network()`：说明 embedding、decoder layers、cache bindings 和 final logits。
7. `engine/qwen_layer_builder.py`：说明 RMSNorm、AWQ Linear、prefill/decode attention 和 tied lm_head。
8. `plugins/awq_linear_kernel.cu`：说明 INT4 unpack、GEMM/GEMV 分支和 group scale。
9. `plugins/rope_kv_cache_kernel.cu`：说明 Q/K RoPE 和 K/V cache 写入语义。
10. `plugins/decode_attention_kernel.cu`：说明 GQA 映射、softmax 和 cache attention。
11. `docs/benchmark_report.md` 与 `docs/optimization_benchmark.md`：说明指标、测试条件和优化迭代。

## 9. 面试前准备的最小演示

### 9.1 Jetson 端验证

```bash
ssh ubuntu@192.168.10.50
cd /home/ubuntu/deploy/jetson_qwen25_trt_awq

# token-level C++ runtime
./build/app/qwen_trt_cli \
  --runtime-config configs/runtime_config.json \
  --input-ids "151644,872,198" \
  --max-new-tokens 2

# text wrapper；tokenizer 在 Python 层
python3 tools/qwen_text_cli.py \
  --root . \
  --question "你好" \
  --max-new-tokens 2
```

### 9.2 查看性能证据

```bash
cd /home/ubuntu/deploy/jetson_qwen25_trt_awq
cat reference/outputs/jetson_prefill_benchmark.json
cat reference/outputs/jetson_decode_benchmark.json
```

如果面试前重新测量，必须同时记录：Jetson 型号、JetPack/TensorRT/CUDA 版本、batch、context、warmup、iterations、是否复用 buffer、是否使用固定 decode shape，以及 tegrastats 峰值。

## 10. 最终包装建议

这个项目最适合投递以下方向：

- TensorRT/CUDA 推理优化。
- Jetson、边缘 AI、嵌入式 AI 部署。
- 大模型推理 runtime / serving 基础设施。
- 模型压缩、量化和算子开发。
- AI 编译器、算子融合和 GPU kernel 优化。

最有分量的叙事顺序是：

```text
端侧资源约束
  -> AWQ INT4 压缩
  -> prefill/decode 分离
  -> KV cache runtime
  -> custom TensorRT/CUDA plugins
  -> correctness 分层验证
  -> Jetson benchmark 和迭代优化
```

面试时不要从“我写了哪些文件”开始，而应从“端侧约束是什么、瓶颈在哪里、我如何定位、改动如何验证、指标如何变化”开始。这样项目会从代码堆叠变成一个完整的工程问题解决案例。

## 11. 证据文件索引

- 项目总流程：[docs/V2_summary_process.md](V2_summary_process.md)
- Jetson 性能报告：[docs/benchmark_report.md](benchmark_report.md)
- 优化迭代表：[docs/optimization_benchmark.md](optimization_benchmark.md)
- 阶段验收记录：[docs/stage_status.md](stage_status.md)
- KV cache 内存分析：[docs/prefill_decode_memory_peak_analysis.md](prefill_decode_memory_peak_analysis.md)
- TensorRT engine 构建：[engine/network_builder.py](../engine/network_builder.py)
- C++ runtime：[runtime/llm_runtime.cpp](../runtime/llm_runtime.cpp)
- KV cache 管理：[runtime/kv_cache_manager.cpp](../runtime/kv_cache_manager.cpp)
- AWQ kernel：[plugins/awq_linear_kernel.cu](../plugins/awq_linear_kernel.cu)
- RoPE/cache kernel：[plugins/rope_kv_cache_kernel.cu](../plugins/rope_kv_cache_kernel.cu)
- Decode attention kernel：[plugins/decode_attention_kernel.cu](../plugins/decode_attention_kernel.cu)
