# V2 工程 Git 状态与上传建议

更新时间：2026-08-14  
工程路径：/home/manchill/my_proj/jeston_qwen_1_5b_V2

本文只分析当前本地 checkout，不执行 commit、remote 配置或 push。目标是把当前工作区整理成可审查、可回退、可上传的 Git 历史。

## 1. 当前 Git 状态结论

当前仓库还不适合直接上传，原因有三点：

1. 当前分支是 master，HEAD 为 abc649711b1650a47346103c63d8ba21863289b4；当时没有配置 remote，也没有上游分支，因此没有可执行的 push 目标。
2. 当前工作区混合了源码修复、文档整理、验证脚本和一个文档删除，直接 git add . 会把不同目的的内容混在同一个提交里，也可能误把不想上传的调试脚本全部加入。
3. docs/fp16_pc_engine_report.md 处于删除状态，必须先确认这是有意删除还是误删；在确认前不应提交。

本次检查使用了 WSL 内的 Git，避免 Windows Git 通过 \\wsl.localhost 操作造成换行符或所有权问题。

## 2. 工作区逐项盘点

### 2.1 已跟踪文件的未提交变更

原检查时有 13 个已跟踪路径发生变化，合计约 618 行新增、103 行删除：

| 类别 | 路径 | 当时状态 | 建议归类 |
|---|---|---:|---|
| 配置 | configs/runtime_config.json | 修改 | 与运行时修复一起审查 |
| 文档 | docs/fp16_pc_engine_report.md | 删除 | 先确认是否误删 |
| 文档 | docs/quantization.md | 修改 | 单独文档提交或随量化代码提交 |
| 文档 | docs/tensorrt_plugin_programming_guide.md | 修改 | 单独文档提交 |
| AWQ/Engine | engine/awq_weight_loader.py | 修改 | 功能提交 |
| Engine | engine/build_prefill_engine.py | 修改 | 功能提交 |
| Engine | engine/network_builder.py | 修改 | 功能提交 |
| Engine | engine/qwen_layer_builder.py | 修改 | 功能提交 |
| 验证 | engine/validate_awq_linear_plugin.py | 修改 | 功能/验证提交 |
| CUDA Plugin | plugins/decode_attention_kernel.cu | 修改 | 功能提交 |
| CUDA Plugin | plugins/rope_kv_cache_kernel.cu | 修改 | 功能提交 |
| Runtime | runtime/llm_runtime.cpp | 修改 | 功能提交 |
| 量化工具 | tools/quant_awq.py | 修改 | 功能提交 |

原检查中的 git diff --check 已通过，没有发现空白错误。该结果只说明补丁格式干净，不等于编译和推理功能已经验证通过。

### 2.2 未跟踪文件

原检查时新增文件主要分为：

- docs/ 下 7 个 V2、插件和调试说明文档；
- tools/ 下约 17 个 AWQ 对照、TensorRT 分阶段调试、参考输出和 Jetson 重建脚本。

这些文件不能仅根据“在工作区出现”就全部上传。建议逐个确认：

- 可复用、路径和参数已整理、以后仍会使用的脚本：上传；
- 只为一次性定位某个中间张量而写的临时脚本：可以保留在本地，或放到单独的 debug/ 目录并明确说明用途；
- 文档中引用了本机绝对路径、Jetson 部署路径或一次性实验数字的内容：上传前确认这些信息是否适合公开，必要时改为变量、占位符或“已验证环境”说明。

### 2.3 被忽略的本地产物

.gitignore 已忽略以下主要内容：

- build/、CMake 中间文件和 Python 缓存；
- model/、models/ 下模型权重；
- plans/*.plan、*.engine、*.onnx、*.trt；
- 日志、临时目录和编辑器文件。

这些内容通常不应通过 Git 上传。TensorRT plan 与 .so 应在目标 Jetson 的 TensorRT/CUDA 环境中重新生成，模型权重也应通过独立的模型分发或缓存流程准备。

需要特别注意：忽略规则只对尚未跟踪的文件生效。本仓库已经跟踪了许多 plans/*.plan.json 元数据和 reference/outputs/**/*.npy 参考输出。首次推送远端时，这些历史对象也会随 Git 历史上传，建议判断它们是否属于正式测试 fixture：

- 如果用于可重复的数值回归测试，可以保留，但应说明生成方式、模型版本和用途；
- 如果只是一次性调试输出，建议先停止跟踪并补充忽略规则；这不会自动缩小已经存在的历史，需要另行考虑 Git LFS 或历史清理。

## 3. 推荐的上传前工作顺序

### 第一步：先保留当前现场并确认删除项

在工程目录执行：

    cd /home/manchill/my_proj/jeston_qwen_1_5b_V2
    git status --short --branch
    git diff -- docs/fp16_pc_engine_report.md
    git show HEAD:docs/fp16_pc_engine_report.md | sed -n '1,80p'

如果 fp16_pc_engine_report.md 是误删，恢复它：

    git restore -- docs/fp16_pc_engine_report.md

如果删除是有意的，保留删除，但要在提交说明或提交正文里写明它被哪一份新报告替代。

### 第二步：建立个人工作分支

原建议是在只有本地 master 时创建工作分支，保留 master 作为本地基线：

    git switch -c codex/v2-git-upload
    git status --short --branch

如果以后要向远端主分支合并，可以通过 Pull Request 或在本地合并；不建议在没有远端、没有备份的情况下直接把大量混合修改推到 master。

### 第三步：按目的拆分提交

不要第一步就使用 git add .。建议至少拆成以下提交：

1. 功能提交：configs/runtime_config.json、engine/、plugins/、runtime/llm_runtime.cpp、tools/quant_awq.py 以及直接服务于功能验证的现有脚本。
2. 文档提交：docs/quantization.md、TensorRT plugin 指南和确认过的 V2 文档；删除 docs/fp16_pc_engine_report.md 时要和替代关系一起审查。
3. 调试工具提交：只加入可复用的 AWQ 对照、分阶段调试和重建脚本；一次性脚本不要无说明地全部上传。

功能提交可以选择性暂存：

    git add configs/runtime_config.json \
      engine/awq_weight_loader.py \
      engine/build_prefill_engine.py \
      engine/network_builder.py \
      engine/qwen_layer_builder.py \
      engine/validate_awq_linear_plugin.py \
      plugins/decode_attention_kernel.cu \
      plugins/rope_kv_cache_kernel.cu \
      runtime/llm_runtime.cpp \
      tools/quant_awq.py

    git diff --cached --name-status
    git diff --cached --check

确认暂存内容属于同一个功能后再提交：

    git commit -m "fix: align AWQ runtime and KV cache plugins"

文档和新增工具应在逐个检查后再暂存。每次提交前执行：

    git status
    git diff --cached --stat
    git diff --cached --check

### 第四步：上传前做最低限度验证

本机可以先做不依赖 Jetson 运行时的检查：

    python3 -m compileall -q engine tools reference benchmark
    git diff --check

如果当前 build/ 是可用的本地构建目录，再执行：

    cmake --build build -j2

真正的 TensorRT plan 生成、插件加载、Jetson 运行和 benchmark 应在目标 Jetson 环境中验证。Git 上传不应替代这些验证，也不应把本地 build/、模型权重和 .plan 当作源代码提交。

### 第五步：配置远端并做只读连通性检查

先在 GitHub/GitLab 等平台创建空仓库，随后在 WSL 中配置远端：

    git remote add origin <仓库URL>
    git remote -v
    git ls-remote origin

如果使用 HTTPS，使用平台支持的 token/凭据方式，不要把 token 写进脚本、配置文件或提交信息。

原检查时提交身份是 Codex <codex@local>。正式上传前建议设置真实 Git 身份：

    git config user.name "你的姓名或 Git 用户名"
    git config user.email "你的邮箱"
    git config --get user.name
    git config --get user.email

### 第六步：推送工作分支并核对结果

推荐先推送工作分支：

    git push -u origin codex/v2-git-upload
    git status --short --branch
    git log --oneline --decorate -3

只有在远端内容、提交边界和敏感信息都确认无误后，才考虑合并到远端 main/master。

## 4. 本工程上传时的内容边界

### 建议上传

- engine/、plugins/、runtime/、app/、common/、benchmark/、scripts/ 等源代码；
- configs/ 中不含本机秘密的配置模板；
- 已核对的 README.md、docs/ 和可复现验证脚本；
- 明确属于回归测试的轻量 fixture 和元数据。

### 默认不要上传

- 模型权重、tokenizer 缓存和本机模型目录；
- build/、动态库、TensorRT .plan/.engine 和 CMake 中间文件；
- 日志、Python 缓存、临时文件和 Windows Zone.Identifier；
- 含个人路径、账号、内网地址或凭据的本机专用配置；
- 没有说明输入、输出和复现命令的一次性调试产物。

Git 代码上传与 scripts/sync_to_jetson.sh 的 Jetson 部署同步是两件事。Git 负责保存源代码和可审查的配置/文档；Jetson 部署脚本负责把白名单内容同步到目标板，并在目标板本地生成适配其 TensorRT/CUDA 版本的 build 和 plan。

## 5. 最终建议

原来的建议顺序是：

1. 先确认 docs/fp16_pc_engine_report.md 是否误删；
2. 创建 codex/v2-git-upload 分支；
3. 审查并拆分源码、文档、调试脚本；
4. 检查已跟踪的 plan 元数据和 .npy 参考输出是否应作为正式 fixture；
5. 设置真实提交身份，完成本地编译/脚本检查；
6. 配置远端并用 git ls-remote 检查连接；
7. 先推送工作分支，确认远端内容后再合并主分支。

在完成这些步骤前，不建议执行 git add .、git commit -am ... 或直接 git push。其中 git commit -am 会漏掉所有未跟踪的新文档和脚本。

## 6. 当前复核后的下一步：继续上传 docs 和 tools

本节是在保留以上原有内容的基础上新增的当前执行说明。

当前复核结果：

- 当前分支：codex/v2-git-upload；
- 当前 HEAD：85decbc0bb0022301a0337ecc013b069cbac9836；
- 上游：origin/codex/v2-git-upload；
- HEAD 与上游一致；
- 当前已跟踪但未提交：docs/quantization.md、docs/tensorrt_plugin_programming_guide.md；
- 当前未跟踪：docs/ 下 8 个文档、tools/ 下 17 个脚本；
- docs/fp16_pc_engine_report.md 的删除项已经不在当前工作区状态中。

### 6.1 先上传 docs

先检查：

    git status --short --branch
    git diff -- docs/quantization.md docs/tensorrt_plugin_programming_guide.md
    git status --short | sed -n 's/^?? docs\///p'
    git diff --check

确认路径、实验条件和公开边界后，暂存本次 docs 内容：

    git add docs/quantization.md \
      docs/tensorrt_plugin_programming_guide.md \
      docs/V2_Program_dif.md \
      docs/V2_git_down.md \
      docs/V2_job.md \
      docs/V2_summary_process.md \
      docs/awq_linear_plugin_cpp_cuda_code_walkthrough.md \
      docs/plugin_cuda_kernel_programming_details.md \
      docs/rope_kv_cache_update_plugin_and_decoder_layer.md \
      docs/text_level_inference_debug_report.md

    git diff --cached --name-status
    git diff --cached --stat
    git diff --cached --check
    git commit -m "docs: add V2 runtime and plugin analysis"
    git push

### 6.2 docs 成功后再上传 tools

先逐个检查 tools/ 下脚本：

    git status --short --branch
    git status --short | sed -n 's/^?? tools\///p'
    for f in tools/*.py tools/*.sh; do
      [ -f "$f" ] && echo "===== $f" && sed -n '1,40p' "$f"
    done
    python3 -m compileall -q tools

如果确认 17 个脚本都属于本工程且适合公开，可以整体暂存：

    git add tools/*.py tools/*.sh
    git diff --cached --name-status
    git diff --cached --stat
    git diff --cached --check
    git commit -m "tools: add AWQ and TensorRT validation helpers"
    git push

如果发现一次性调试脚本，则只添加已确认的文件：

    git add tools/<确认后的脚本1> tools/<确认后的脚本2>
    git diff --cached --name-status
    git diff --cached --check

### 6.3 最终完成检查

docs 和 tools 分别提交、推送后执行：

    git status --short --branch
    git log --oneline --decorate -5
    git rev-parse HEAD
    git rev-parse '@{upstream}'

目标状态：

- 工作区没有未提交路径；
- HEAD 与 origin/codex/v2-git-upload 一致；
- docs 和 tools 分属清晰的提交；
- 模型、build、plan、动态库和日志没有进入提交。

本次只恢复原有内容并追加本节，没有执行暂存、提交或推送。
