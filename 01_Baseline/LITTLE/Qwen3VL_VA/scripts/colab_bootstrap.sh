#!/usr/bin/env bash
# Run inside the allocated Linux GPU machine, from a local-disk project copy.
set -euo pipefail

project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
case "${1:-}" in
    --help|-h)
        echo 'Usage: bash scripts/colab_bootstrap.sh [--resolve-only]'
        echo '--resolve-only checks the CPython 3.12 Linux wheel set without a GPU.'
        exit 0 ;;
    ''|--resolve-only) ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo 'Expected at most one argument.' >&2; exit 2; fi
unset PYTHONPATH PYTHONHOME
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "The GPU lock targets Linux x86_64." >&2
    exit 1
fi

resolve_only=${1:-}
if [[ -z $resolve_only ]]; then
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
    df -h "$project_dir"
    compute_cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0)
    if (( ${compute_cap%%.*} < 8 )); then
        echo "This BF16 experiment requires SM80 or newer; GPU 0 reports $compute_cap." >&2
        exit 1
    fi
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0)
    if (( ${driver%%.*} < 580 )); then
        echo "The cu132 wheel requires an R580+ driver for ordinary CUDA 13 minor compatibility; found $driver." >&2
        exit 1
    fi
fi

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
python3 -I -m pip install --disable-pip-version-check --no-deps --index-url https://pypi.org/simple \
    --target "$scratch/tools" 'uv==0.13.10'
uv="$scratch/tools/bin/uv"
python_exe=${QWEN_GPU_PYTHON:-python3.12}
# Triton can compile a launcher against Python.h on the target machine.
check_python() {
    "$1" -I - <<'PY'
import sys
import sysconfig
from pathlib import Path

version_ok = sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12)
header = Path(sysconfig.get_path("include")) / "Python.h"
sys.exit(0 if version_ok and header.is_file() else 1)
PY
}
if ! command -v "$python_exe" >/dev/null || ! check_python "$python_exe"; then
    if [[ -n ${QWEN_GPU_PYTHON:-} ]]; then
        echo "QWEN_GPU_PYTHON must point to CPython 3.12 with Python.h." >&2
        exit 1
    fi
    "$uv" python install 3.12
    python_exe=$("$uv" python find --managed-python 3.12)
fi
venv="$project_dir/.venv-gpu"
if [[ -n $resolve_only ]]; then
    venv="$scratch/venv"
fi
"$uv" venv --seed --default-index https://pypi.org/simple --allow-existing --python "$python_exe" "$venv"
check_python "$venv/bin/python"
install_args=(--python "$venv/bin/python" --default-index https://pypi.org/simple --torch-backend=cu132)
if [[ -n $resolve_only ]]; then
    "$uv" pip install "${install_args[@]}" --dry-run -r "$project_dir/configs/requirements-gpu.txt"
    exit
fi
install -m 755 "$uv" "$venv/bin/uv"
"$venv/bin/uv" pip install "${install_args[@]}" -r "$project_dir/configs/requirements-gpu.txt"
"$venv/bin/uv" pip install --python "$venv/bin/python" --no-build-isolation --no-deps --editable "$project_dir"
"$venv/bin/uv" pip check --python "$venv/bin/python"
"$venv/bin/python" - <<'PY'
from importlib.metadata import version

import torch
import torchvision
import vllm
import vllm._C_stable_libtorch
from vllm.model_executor.models import qwen3_vl

print("vLLM:", version("vllm"), vllm.__file__)
print("Qwen3-VL:", qwen3_vl.__file__)
print("torch / torchvision / CUDA:", torch.__version__, torchvision.__version__, torch.version.cuda)
print("transformers / triton:", version("transformers"), version("triton"))
if torch.version.cuda != "13.2" or not torch.cuda.is_available():
    raise SystemExit("The cu132 PyTorch build must see a CUDA device.")
device = torch.cuda.current_device()
print("GPU:", torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device))
if not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("The protocol requires native BF16.")
x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
assert (x @ x).sum().item() == 4096
print("CUDA BF16 matmul: PASS")
PY

activate="$venv/activate-project"
printf 'unset PYTHONPATH PYTHONHOME\nsource %q\n' "$venv/bin/activate" > "$activate"
if [[ -d /content/drive/MyDrive ]]; then
    hf_cache=/content/drive/MyDrive/Qwen3VL_VA/huggingface
    mkdir -p "$hf_cache"
    printf 'export HF_HOME=%q\n' "$hf_cache" >> "$activate"
fi
printf 'Activate this environment: source %q\n' "$activate"
