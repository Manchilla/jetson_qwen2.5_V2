# WSL 到 Jetson 同步流程

目标板：

- 用户：`ubuntu`
- 地址：`192.168.10.50`
- 部署目录：`/home/ubuntu/deploy/jetson_qwen25_trt_awq`

推荐同步：

```bash
bash scripts/sync_to_jetson.sh
```

同步内容采用白名单 staging，符合任务书第 13/14 节 Jetson 部署侧职责。

同步内容：

- `configs/`
- `engine/`
- `plugins/`
- `runtime/`
- `app/`
- `benchmark/`
- `scripts/`
- `models/awq_qwen2.5_1.5b/`
- `models/tokenizer/`
- `README.md`
- `CMakeLists.txt`

排除内容：

- `.git/`
- `build/`
- WSL 侧 `.plan`
- 原始 `model/`
- `models/hf_qwen2.5_1.5b/`
- `data/`
- `reference/`
- `tools/`
- PDF 任务书
- Python cache

原因：

- `build/` 与 `.plan` 必须按目标架构和目标 TensorRT 版本在 Jetson 本地生成。
- 原始 HF 权重仅用于 PC/WSL reference 和 AWQ 量化，Jetson 第一阶段只需要 AWQ 产物、tokenizer、插件源码、runtime 和测试输入。
