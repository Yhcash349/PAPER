# 单卡 GPU 推理环境

本项目为 L4 / RTX 4090 准备了 Linux x86_64、CPython 3.12 的独立环境。冻结提交在官方索引中发布了 cu132 wheel。对应的 PyTorch 为 `2.14.0+cu132`、TorchVision 为 `0.29.2+cu132`、TorchAudio 为 `2.11.1+cu132`、TorchCodec 为 `0.16.0+cu132`。本项目在上游允许范围内固定 Transformers 为 `5.23.0`、Triton 为 `3.8.0`。[该提交的 wheel 索引](https://wheels.vllm.ai/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/cu132/vllm/) · [CUDA 依赖](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/requirements/cuda.txt) · [通用依赖](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/requirements/common.txt)

`configs/requirements-gpu.txt` 固定 199 个运行包和 vLLM wheel 的 SHA256。官方 wheel 版本为 `0.34.0rc1.dev939+g2986b5cb0`，215356422 字节。2026-11-30 已完整下载、检查 ZIP 完整性，并将 wheel 中的 `qwen3_vl.py` 和 `evs.py` 与冻结工作树逐字节核对。使用新建的 Python 3.12 环境执行 `bash scripts/colab_bootstrap.sh --resolve-only` 成功解析全部 199 个包。实卡安装、ABI 导入和 Qwen 推理留待 M1 在目标机验证。

## 在已分配的 GPU 机器安装

将项目放在机器的本地磁盘，如 `/content/Qwen3VL_VA`，从项目根运行下面的命令。脚本用镜像已有的 `python3 -m pip` 在临时目录引导固定版本的 uv。若系统缺少可用的 CPython 3.12 或开发头文件 `Python.h`，uv 会下载独立的 CPython 3.12；系统自带的 Notebook 内核仍可继续使用。已在本地分别用系统 3.12.3 和模拟缺少可用 3.12 后实际下载的 3.12.16 复核，两条路径均解析到 199 个包。首次部署需要访问 PyPI、PyTorch、vLLM wheel 站点和 Hugging Face；自动获取 Python 时还需要访问 GitHub。[uv 的 Python 安装说明](https://docs.astral.sh/uv/guides/install-python/)

Google 公布的 GPU 镜像快照 `0cadcd7` 列出 Ubuntu 24.04.4、默认 Python 3.13.16、系统 nvcc 13.0、gcc/g++ 和 git。新分配实例的宿主驱动型号、可用显存和剩余磁盘空间要在该实例读取；部署脚本会打印这些信息。CUDA 13.2 对应的驱动分支为 R595，R580 起支持部分 CUDA 13.x 次版本兼容；PTX JIT 能力仍须在实际卡上验证。预编译 wheel 提供 vLLM 扩展，首次调用仍可能因算子 JIT 需要工具链和额外缓存空间。计划中的 Nsight Systems 时间线另行在实际 worker 上测试采集权限。[Colab GPU 镜像快照](https://github.com/googlecolab/backend-info/blob/0cadcd710afa324ca2a7541d6a1dca97a11ae2e2/os-info-gpu.txt) · [镜像系统软件包](https://github.com/googlecolab/backend-info/blob/0cadcd710afa324ca2a7541d6a1dca97a11ae2e2/apt-list-gpu.txt) · [CUDA 对应驱动](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html) · [CUDA 次版本兼容限制](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

```bash
bash scripts/fetch_vllm.sh
bash scripts/colab_bootstrap.sh
source .venv-gpu/activate-project
python scripts/smoke_baseline.py --group B
```

如解释器另有路径，设置 `QWEN_GPU_PYTHON=/path/to/python3.12`。脚本先检查硬件，再将依赖安装到 `.venv-gpu/`，执行包一致性检查、vLLM 原生扩展导入、Qwen 模型类导入和一次 BF16 矩阵乘法。若事先用 Colab CLI 挂载了 Drive，激活脚本将 `HF_HOME` 指向 `/content/drive/MyDrive/Qwen3VL_VA/huggingface`，供模型和处理器缓存跨会话复用。模型按 `configs/env_lock.yaml` 中的 revision 在冒烟命令首次运行时下载。运行后把终端环境和结果按 [实验计划](PLAN.md) 回收。

已对固定 revision 的 `model.safetensors` 发起匿名 HTTP HEAD 请求，返回 200；文件大小 4,255,140,312 字节，与模型文件清单一致。官方 LFS SHA-256 为 `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0`。此次仅核对下载端点与远端元数据，权重内容校验和加载留待实际下载后进行。若把缓存放到 Drive，需另查该账户的可用存储空间。[固定模型权重](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/model.safetensors)

## 后续修改 vLLM 的 Python 代码

在 M2 需要改 Python 路径时，先在独立工作副本的冻结提交上应用该组补丁，保留原始 A/B 环境的安装记录。下面命令从本项目根目录执行，适用于已经安装 GPU 运行依赖的工作副本。它使用同一份已校验 wheel 提供原生扩展和 Rust 二进制，Python 部分以 editable 方式指向 `upstream/vllm`。[冻结版官方的 Python-only 安装说明](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/docs/getting_started/installation/gpu.cuda.inc.md#python-only-build)

```bash
source .venv-gpu/activate-project
wheel_ref=$(awk '/^vllm @ / {print $3}' configs/requirements-gpu.txt)
wheel_path="$PWD/.venv-gpu/pinned-vllm.whl"
curl -fL --retry 3 "${wheel_ref%#*}" -o "$wheel_path"
printf '%s  %s\n' "${wheel_ref##*#sha256=}" "$wheel_path" | sha256sum -c - &&
    VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$wheel_path" \
    uv pip install --python "$VIRTUAL_ENV/bin/python" --torch-backend=cu132 --no-deps --editable upstream/vllm
python -c 'from pathlib import Path; from vllm.model_executor.models import qwen3_vl; path=Path(qwen3_vl.__file__).resolve(); print(path); assert path == Path("upstream/vllm/vllm/model_executor/models/qwen3_vl.py").resolve()'
```

editable 路径的安装与导入尚待在目标卡上验证。原生代码改动需要重新编译。记录基线运行时保留 `smoke_baseline.py` 的 A/B 源码校验，改动组另外登记补丁与加载的文件路径。
