# Qwen3-VL 视频问答 baseline

本项目在同一份 Qwen3-VL-2B 权重和视频输入上比较无剪枝与上游 EVS。完整的 vLLM 工作树在 `upstream/vllm/`，固定提交为 `2986b5c`。版本、模型及 tokenizer revision 见 [环境锁](configs/env_lock.yaml)，各对照组及门禁见 [实验计划](docs/PLAN.md)。

## 本地复现

在项目根目录运行以下命令。CPU 环境使用 Linux x86_64、Python 3.12，安装到 `.venv/`。环境检查读取同一段 16 帧 RGB 视频，用固定的 Qwen processor 处理，然后在合成的等分特征上运行冻结版 EVS。初次运行需能访问官方模型仓库中的处理器与 tokenizer 小文件。本机已缓存这部分文件。

```bash
bash scripts/fetch_vllm.sh
bash scripts/bootstrap_local.sh
.venv/bin/python -E scripts/check_local.py
.venv/bin/python -E scripts/smoke_baseline.py --group B --describe
```

## Colab 与 GPU

本机 WSL 的首次 Google 授权入口是 `bash scripts/colab_login.sh`。在目标 GPU 机器上运行 `bash scripts/colab_bootstrap.sh` 恢复独立的 `.venv-gpu/`；同一入口的 `--resolve-only` 可在 Linux CPU 主机检查依赖解析。GPU 安装步骤、模型缓存及 A-eager / A-graph / B 的实际请求命令见下列文档。

使用 `bash scripts/fetch_vllm.sh --with-eval` 可恢复 vLLM、Qwen3-VL、Video-MME 与作者引用的计分器。使用 `bash scripts/colab_smoke.sh --check-local` 可在本机用实际部署包检查三组请求。已获授权并分配 L4 后，`bash scripts/colab_smoke.sh qwen3vl-l4 B` 可上传项目、部署依赖并回收一次视频问答的输出。

[Colab 登录与会话管理](docs/COLAB.md) · [GPU 依赖与安装](docs/GPU_ENV.md) · [可复用的上游项目和请求入口](docs/BASELINE.md) · [本机验证记录](docs/EXPERIMENT_LOG.md)
