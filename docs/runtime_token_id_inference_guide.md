# Token ID 级真实推理运行说明

更新时间：2026-07-02

## 结论

当前工程已经实现了一个真正的 TensorRT 推理过程，但还不是完整的“自然语言文本输入、自然语言文本输出”聊天程序。

准确说，当前 runtime 已经能完成：

- 从 C++ CLI 接收 `input_ids`。
- 加载 TensorRT plugin 动态库。
- 反序列化 prefill engine 和 decode engine。
- 分配并绑定每层 K/V cache。
- 运行 prefill engine，把 prompt 阶段每层 K/V 写入 KV cache。
- 用 prefill logits 做 greedy 采样，得到第一个新 token。
- 进入 decode 循环，每次输入 1 个 token，读取历史 KV cache，追加当前 token 的 K/V，再输出下一个 token id。

当前还没有完成：

- C++ runtime 内部没有接入 tokenizer。
- `--prompt` 参数目前只是 CLI 参数，runtime 不会把自然语言 prompt 编码成 token ids。
- 输出端也没有把 token id decode 回中文或英文文本。

所以它是“token id 级别的真实推理”，不是只跑 benchmark，也不是只验证 engine 能 deserialize。

## 当前推理链路

运行入口是 `build/app/qwen_trt_cli`。对应源码关系如下：

- `app/main.cpp`：解析 `--runtime-config`、`--input-ids`、`--max-new-tokens` 等参数。
- `runtime/llm_runtime.cpp`：实现 prefill + decode 的整体推理流程。
- `runtime/trt_engine_runner.cpp`：加载 TensorRT plan，创建 execution context，绑定 tensor address，调用 `enqueueV3`。
- `runtime/kv_cache_manager.cpp`：在 GPU 上分配每层 K/V cache。
- `runtime/sampler.cpp`：当前使用 greedy 采样，从 logits 中选择最大值 token。
- `configs/runtime_config.json`：指定 prefill/decode plan、plugin 动态库、最大序列长度等路径。

当前真实推理流程可以简化为：

```text
input_ids[1, 256]
    |
    v
prefill engine
    |-- 输出 logits_last
    |-- RoPEKVCacheUpdatePlugin 写入每层 prompt K/V cache
    v
greedy sampler 得到第 1 个新 token
    |
    v
decode loop
    |
    |-- input_ids[1, 1]
    |-- past_len 作为 runtime binding 输入
    |-- 每层 K/V cache pointer 作为 engine binding 输入
    |-- RoPEKVCacheUpdatePlugin 追加当前 token K/V
    |-- DecodeAttentionPlugin 读取历史 K/V cache 做 attention
    v
输出后续 token ids
```

这里的关键点是：prefill 和 decode 都是 TensorRT engine 真实执行，KV cache 也是真实 GPU buffer，不是 Python benchmark 里的占位数据。

## 当前固定形状限制

当前 prefill engine 是固定 shape：

```text
batch = 1
prefill seq_len = 256
```

因此手动运行时，`--input-ids` 必须传入正好 256 个逗号分隔的 token id。少于或多于 256 个都会被 C++ runtime 拒绝，报错形式类似：

```text
[runtime] current fixed-shape prefill engine requires exactly 256 input token ids
```

decode engine 固定为：

```text
batch = 1
decode seq_len = 1
```

这符合 decode-only 推理：每次只把上一步生成的新 token 喂给 decode engine。

## 在 Jetson 上手动运行

从 PC/WSL 登录 Jetson：

```bash
ssh ubuntu@192.168.10.50
```

密码：

```text
root
```

进入部署目录：

```bash
cd /home/ubuntu/deploy/jetson_qwen25_trt_awq
```

设置运行环境：

```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH="$PWD/build/plugins:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
```

如果已经构建过 runtime、plugin 和 engine，可以直接运行：

```bash
bash scripts/run_cli_jetson.sh
```

该脚本默认生成 256 个 `151643` token id 作为输入，并生成 4 个新 token。当前实测输出：

```text
[runtime] generated token ids: 0 0 0 0
```

这说明 C++ runtime 已经完整走过 prefill 和 decode 循环。由于输入是重复的特殊 token id，且输出还没有 tokenizer decode，所以这个结果只适合作为工程 smoke，不代表自然语言回答质量。

## 手动指定输入 token ids

可以自己构造 256 个 token id：

```bash
IDS="$(python3 -c 'print(",".join(["151643"] * 256))')"

./build/app/qwen_trt_cli \
  --runtime-config configs/runtime_config.json \
  --input-ids "$IDS" \
  --max-new-tokens 4
```

也可以复用 reference fixture 中的 token ids，并 padding/truncation 到 256：

```bash
IDS="$(python3 - <<'PY'
import numpy as np

ids = np.load("tests/fixtures/reference/0000_ref_zh_qa_001/input_ids.npy")
ids = ids.astype("int32").reshape(-1).tolist()

pad_token_id = 151643
ids = (ids + [pad_token_id] * 256)[:256]
print(",".join(map(str, ids)))
PY
)"

./build/app/qwen_trt_cli \
  --runtime-config configs/runtime_config.json \
  --input-ids "$IDS" \
  --max-new-tokens 4
```

注意：这里仍然只是 token id 输入。当前 C++ CLI 不会读取中文 prompt，也不会自动调用 tokenizer。

## 如果需要重新构建

在 Jetson 部署目录执行：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

重新构建 prefill engine：

```bash
bash scripts/build_prefill_engine_jetson.sh
```

重新构建 decode engine：

```bash
bash scripts/build_decode_engine_jetson.sh
```

然后再次运行：

```bash
bash scripts/run_cli_jetson.sh
```

## 当前性能

当前轻量复测环境：

- 设备：Jetson Orin Nano。
- 部署目录：`/home/ubuntu/deploy/jetson_qwen25_trt_awq`。
- batch：1。
- context：256。
- 权重：AWQ INT4 W4A16 plugin。
- activation：FP16。
- prefill plan：`plans/qwen2_5_1_5b_awq_prefill.plan`。
- decode plan：`plans/qwen2_5_1_5b_awq_decode.plan`。
- benchmark：`iterations=1, warmup=0`。

当前复测结果：

| 阶段 | 输入形状 | 平均延迟 | token/s | engine 大小 | benchmark CUDA peak allocated |
|---|---:|---:|---:|---:|---:|
| prefill | `[1, 256]` | 17123.820 ms | 14.949 token/s | 1542.719 MB | 28.581 MB |
| decode | `[1, 1]` | 450.871 ms | 2.214 token/s | 1541.333 MB | 28.581 MB |

这组数字是当前真实 runtime 改造之后的轻量验收值，适合判断“当前工程能不能跑通、当前 engine 大致性能是多少”。

阶段 13 优化文档中还有一组更稳定的固定 shape decode benchmark：`iterations=50, warmup=10`，decode 曾达到约 `15.186 token/s`。但那组结果来自当时的 benchmark harness；当前接入 prefill KV cache 写入、runtime `past_len` binding 和真实 C++ decode loop 后，应优先以上表的当前复测结果作为当前工程状态说明。后续如果继续优化 decode，需要用相同的 `iterations/warmup` 重新做稳定对比。

另一个容易混淆的点是显存：

- 表中的 `benchmark CUDA peak allocated` 是 Python benchmark 侧记录的 CUDA allocator 峰值，不等价于 Jetson 系统整体显存占用。
- `docs/benchmark_report.md` 里旧的 `tegrastats peak RAM` 更接近整机运行时占用，之前 prefill/decode 约在 `4.1 GB` 到 `4.3 GB / 7.6 GB` 区间。
- KV cache 本身在当前配置下约为 28 MB：28 层、K/V 两份、`batch=1`、`kv_heads=2`、`max_seq_len=1024`、`head_dim=128`、FP16。

## 手动运行 benchmark

在 Jetson 上运行 prefill benchmark：

```bash
python3 benchmark/run_trt_benchmark.py \
  --engine plans/qwen2_5_1_5b_awq_prefill.plan \
  --kind prefill \
  --iterations 1 \
  --warmup 0
```

运行 decode benchmark：

```bash
python3 benchmark/run_trt_benchmark.py \
  --engine plans/qwen2_5_1_5b_awq_decode.plan \
  --kind decode \
  --iterations 1 \
  --warmup 0
```

如果要做更稳定的性能验收，建议提高迭代次数：

```bash
python3 benchmark/run_trt_benchmark.py \
  --engine plans/qwen2_5_1_5b_awq_decode.plan \
  --kind decode \
  --iterations 50 \
  --warmup 10
```

## 如何走向自然语言推理

当前缺的是 tokenizer 集成，不是 TensorRT engine 的主推理流程。

要支持自然语言 prompt，需要补齐：

1. 在 C++ runtime 中接入 tokenizer，或者先用 Python/Transformers 在外部把 prompt 编码成 token ids。
2. 对短 prompt 做 padding 到 256，或重新构建支持动态/多档 prefill shape 的 engine。
3. 把生成出的 token ids 交给 tokenizer decode，恢复为文本。
4. 按 Qwen chat template 构造输入，否则即使 token id 能跑，输出也未必符合 instruct/chat 模型预期。

因此，当前手动推理的正确理解是：

```text
自然语言 prompt -> 暂未在 C++ 中实现
token ids 输入 -> 已实现
TensorRT prefill/decode -> 已实现
KV cache 跨 prefill/decode 保留 -> 已实现
输出 token ids -> 已实现
token ids 转文本 -> 暂未在 C++ 中实现
```
