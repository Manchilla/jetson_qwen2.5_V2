# WSL 与 Jetson Orin Nano 8GB 环境验证报告

生成时间：2026-06-24 23:39 CST

## 1. 任务书理解摘要

当前工程根目录仅发现任务书 PDF：

- `Jetson Orin Nano 推理系统任务书_改进.pdf`

任务目标是面向 Jetson Orin Nano 8GB 实现 Qwen2.5-1.5B-Instruct 的端侧推理系统，核心路线为：

1. PC/WSL 侧下载 Hugging Face 原始模型。
2. PC/WSL 侧生成 FP16/BF16 reference，包括 logits 和关键中间层输出。
3. PC/WSL 侧执行 AWQ INT4 量化，生成 qweight、scales、zeros 等权重产物。
4. WSL 侧开发 TensorRT Network、TensorRT Plugin、Runtime、CLI 与 benchmark 代码。
5. 通过 rsync/scp 将必要文件同步到 Jetson。
6. Jetson 侧编译 TensorRT Plugin、Runtime、App、Benchmark。
7. Jetson 侧构建两个 TensorRT engine：
   - `plans/qwen2_5_1_5b_awq_prefill.plan`
   - `plans/qwen2_5_1_5b_awq_decode.plan`
8. Jetson 侧运行 `qwen_trt_cli`，完成 prefill、decode、KV Cache、sampling、streaming output。
9. Jetson 侧执行 prefill/decode/e2e/memory benchmark。

任务书明确不走 ONNX、TensorRT-LLM 或 llama.cpp runtime，而是使用 TensorRT Network API 手写 decoder-only 计算图，并实现以下核心模块：

- `AWQLinearPlugin`
- `RMSNormPlugin`
- `RoPEKVCacheUpdatePlugin`
- `DecodeAttentionPlugin`
- `KVCacheManager`
- `TensorRTEngineRunner`
- `LLMRuntime`
- `Sampler`
- `Streamer`

目标模型参数：

- 模型：Qwen2.5-1.5B-Instruct
- `num_hidden_layers = 28`
- `hidden_size = 1536`
- `intermediate_size = 8960`
- `num_attention_heads = 12`
- `num_key_value_heads = 2`
- `head_dim = 128`
- GQA：每 6 个 Q head 对应 1 个 KV head
- `max_seq_len = 1024`
- 初期固定 `batch_size = 1`

## 2. 工程当前状态

当前工程根目录仅看到任务书 PDF 及 Windows zone 标记文件，尚未发现源码目录、脚本目录或 Git 仓库结构。

建议后续按任务书规划创建如下目录：

- `configs/`
- `models/`
- `reference/`
- `tools/`
- `engine/`
- `plugins/`
- `runtime/`
- `app/`
- `benchmark/`
- `scripts/`
- `plans/`
- `docs/`
- `build/`

## 3. WSL 与 Jetson 连通性验证

Jetson 连接信息：

- SSH 地址：`ubuntu@192.168.10.50`
- SSH 端口：`22`
- SSH 密码：`root`（2026-06-27 用户提供，用于本工程自动化 SSH/SCP 验证）
- 验证方式：WSL 内发起 SSH 和 SCP

验证结果：

- SSH 端口探测：通过
- SSH 登录：通过
- WSL -> Jetson 文件上传：通过
- Jetson -> WSL 文件下载：通过
- SHA256 校验：通过

文件互传校验结果：

```text
local_source_sha256=d8edd5bd80b0b022a86f83085ccfa57542846c3d32060130fae2b72b9db9db93
remote_sha256=d8edd5bd80b0b022a86f83085ccfa57542846c3d32060130fae2b72b9db9db93
downloaded_sha256=d8edd5bd80b0b022a86f83085ccfa57542846c3d32060130fae2b72b9db9db93
upload_ok=True
download_ok=True
```

Jetson SSH 登录返回：

```text
hostname=ubuntu
kernel=Linux ubuntu 5.15.148-tegra #1 SMP PREEMPT Tue Jan 7 17:14:38 PST 2025 aarch64
user=ubuntu
home=/home/ubuntu
```

## 4. WSL 环境报告

WSL Python 虚拟环境：

- 虚拟环境路径：`/home/manchill/trt_env`
- Python：`/home/manchill/trt_env/bin/python`
- Python 版本：`3.10.12`
- pip：`25.3`

系统信息：

- 主机名：`ManchillHa`
- 系统：Ubuntu 22.04.5 LTS on WSL2
- Kernel：`6.18.33.1-microsoft-standard-WSL2`
- 架构：`x86_64`
- CPU：Intel Core i7-9750H，6 核 12 线程
- 内存：约 11 GiB 可用
- WSL 根分区：约 1007 GiB，总用量约 7%
- Windows C 盘挂载：约 100 GiB，总用量约 90%

网络：

- WSL `eth0`：`172.23.253.11/20`
- 默认路由：`172.23.240.1`

构建与同步工具：

- GCC/G++：`11.4.0`
- CMake：`3.22.1`
- Make：`4.3`
- Git：`2.34.1`
- OpenSSH：`8.9p1`
- rsync：`3.2.7`

CUDA/GPU：

- WSL CUDA 编译器：`/usr/local/cuda-11.8/bin/nvcc`
- nvcc：CUDA `11.8`, V11.8.89
- NVIDIA-SMI：`610.43.02`
- Windows/WSL CUDA UMD：`13.3`
- GPU：NVIDIA GeForce RTX 2060, 6 GiB
- PyTorch CUDA：可用

WSL `trt_env` 关键 Python 包：

| 包 | 状态 | 版本 / 备注 |
| --- | --- | --- |
| torch | OK | `2.12.0+cu130`, CUDA available=True, torch CUDA=`13.0` |
| transformers | OK | `4.51.3` |
| tokenizers | OK | `0.21.4` |
| safetensors | OK | `0.7.0` |
| accelerate | OK | `1.13.0` |
| awq | OK | `0.2.9` |
| autoawq | Missing | 模块名 `autoawq` 不存在，但 `awq` 可导入 |
| tensorrt | OK | `10.12.0.36` |
| cuda | OK | 可导入，版本字段 unknown |
| onnx | OK | `1.21.0` |
| onnxruntime | Missing | 未安装 |
| numpy | OK | `2.2.6` |
| sentencepiece | OK | `0.2.1` |

注意：

- `awq` 导入时提示 AutoAWQ 已废弃，这是包自身警告，不影响本次环境探测。
- WSL 中 `trt_env` 的 TensorRT Python 版本为 `10.12.0.36`，Jetson 端 TensorRT 为 `10.3.0`，后续如需跨端构建/序列化 engine，应以 Jetson 端 TensorRT 版本为准。

## 5. Jetson Orin Nano 8GB 环境报告

系统信息：

- 主机名：`ubuntu`
- 系统：Ubuntu 22.04.5 LTS
- 架构：`aarch64`
- Kernel：`5.15.148-tegra`
- L4T：R36.4.3
- CPU：Cortex-A78AE，6 核
- 内存：约 7.4 GiB
- Swap：约 3.7 GiB
- 根分区：`/dev/nvme0n1p1`, 约 233 GiB，总用量约 16%

L4T 信息：

```text
# R36 (release), REVISION: 4.3, GCID: 38968081, BOARD: generic, EABI: aarch64, DATE: Wed Jan  8 01:49:37 UTC 2025
# KERNEL_VARIANT: oot
```

网络：

- 有线网口 `eno1`：`192.168.10.50/24`
- Wi-Fi `wlP1p1s0`：`192.168.133.72/24`
- 默认路由：经 Wi-Fi `192.168.133.32`
- Docker 网桥：`172.17.0.1/16`

构建与同步工具：

- GCC/G++：`11.4.0`
- CMake：`3.22.1`
- Make：`4.3`
- Git：`2.34.1`
- OpenSSH：`8.9p1`
- rsync：`3.2.7`
- scp：可用

CUDA/TensorRT：

- CUDA 安装路径：`/usr/local/cuda-12.6`
- `/usr/local/cuda` 指向系统 alternatives
- `nvcc` 默认不在当前 PATH 中，`command -v nvcc` 未找到
- 使用绝对路径 `/usr/local/cuda/bin/nvcc` 可用
- nvcc：CUDA `12.6`, V12.6.68
- TensorRT：`10.3.0.30-1+cuda12.5`
- Python TensorRT：`10.3.0`

已安装关键系统包：

```text
cuda-nvcc-12-6        12.6.68-1
cuda-toolkit-12-6     12.6.11-1
libnvinfer-dev        10.3.0.30-1+cuda12.5
libnvinfer10          10.3.0.30-1+cuda12.5
nvidia-l4t-core       36.4.3-20250107174145
python3-libnvinfer    10.3.0.30-1+cuda12.5
tensorrt              10.3.0.30-1+cuda12.5
```

Jetson Python：

- Python：`/usr/bin/python3`
- Python 版本：`3.10.12`
- pip：`22.0.2`

Jetson Python 关键包：

| 包 | 状态 | 版本 / 备注 |
| --- | --- | --- |
| tensorrt | OK | `10.3.0` |
| torch | OK | `2.5.0a0+872d972e41.nv24.08`, CUDA available=True, torch CUDA=`12.6` |
| numpy | OK | `1.23.4` |
| onnx | OK | `1.14.0` |
| transformers | Missing | 未安装 |
| tokenizers | Missing | 未安装 |
| safetensors | Missing | 未安装 |
| awq | Missing | 未安装 |
| autoawq | Missing | 未安装 |
| onnxruntime | Missing | 未安装 |
| sentencepiece | Missing | 未安装 |

`tegrastats` 单次采样：

```text
RAM 1311/7620MB
SWAP 0/3810MB
CPU [0%@729,0%@729,0%@729,0%@729,0%@729,1%@729]
GR3D_FREQ 0%
gpu@48.781C
VDD_IN 4780mW/4780mW
```

注意：

- 当前 Jetson 的 `tegrastats` 不支持 `--count` 参数，需要通过后台运行、sleep、kill 或日志文件方式采样。
- 当前 Jetson 没有安装 `nvidia-jetpack` meta package，但 L4T、CUDA、TensorRT、PyTorch CUDA 与编译工具均可用。
- Jetson 默认 PATH 未包含 `/usr/local/cuda/bin`，后续编译脚本建议显式设置：

```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

## 6. 初步结论

1. WSL 与 Jetson 通过 `192.168.10.50` 的 SSH 连接正常。
2. WSL 与 Jetson 双向文件传输正常，SHA256 校验通过。
3. WSL `trt_env` 已具备模型处理、AWQ、PyTorch CUDA、TensorRT Python 等开发依赖。
4. Jetson 端已具备 L4T R36.4.3、CUDA 12.6、TensorRT 10.3、PyTorch CUDA、CMake/GCC/rsync/SSH 等部署与编译基础环境。
5. 后续 TensorRT engine 构建和 plugin 编译应以 Jetson 端 TensorRT `10.3.0`、CUDA `12.6` 为主环境。
6. 当前工程尚未初始化任务书中要求的源码目录结构，下一步应先创建项目骨架和环境脚本，再进入 Reference、AWQ、Plugin、Runtime 等阶段。
