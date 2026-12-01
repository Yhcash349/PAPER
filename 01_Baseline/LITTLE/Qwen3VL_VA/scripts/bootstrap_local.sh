#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON_BIN:-python3.12}
unset PYTHONPATH PYTHONHOME

"$python_bin" -I - <<'PY'
import platform
import sys

if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 12)):
    raise SystemExit("本地 CPU 锁需要 Linux x86_64 和 CPython 3.12。")
PY
"$python_bin" -m venv "$root/.venv"
python_env="$root/.venv/bin/python"
"$python_env" -I -m pip install --disable-pip-version-check --index-url https://pypi.org/simple -r "$root/configs/requirements-cpu.lock"
"$python_env" -I -m pip install --disable-pip-version-check --no-build-isolation --no-deps -e "$root"
"$python_env" -I -m pip check
