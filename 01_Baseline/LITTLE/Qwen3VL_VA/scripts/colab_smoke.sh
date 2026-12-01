#!/usr/bin/env bash
# The live path uses an already running, explicitly named Colab session.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
session=''
if [[ $# == 1 && $1 == --check-local ]]; then
    groups=(A-eager A-graph B)
elif (( $# >= 2 )) && [[ $1 != -* ]]; then
    session=$1
    shift
    groups=("$@")
    for group in "${groups[@]}"; do
        case "$group" in A-eager|A-graph|B) ;; *) echo "未知组名 $group" >&2; exit 2 ;; esac
    done
else
    echo "用法: bash scripts/colab_smoke.sh --check-local 或 SESSION GROUP [GROUP ...]" >&2
    exit 2
fi

stage=$(mktemp -d -t qwen3vl-smoke-XXXXXXXX)
trap 'rm -r -- "$stage"' EXIT
job=${stage##*/}
bundle="$stage/$job.tgz"
tar -C "$project" --exclude='__pycache__' -czf "$bundle" pyproject.toml src/qwen3vl_postproc \
    configs/{env_lock.yaml,grids.yaml,requirements-gpu.txt} \
    scripts/{fetch_vllm.sh,colab_bootstrap.sh,smoke_baseline.py}

if [[ -z ${session:-} ]]; then
    tar -C "$stage" -xzf "$bundle"
    bash -n "$stage/scripts/colab_bootstrap.sh"
    for group in "${groups[@]}"; do
        "$project/.venv/bin/python" -E "$stage/scripts/smoke_baseline.py" --group "$group" --describe
    done
    exit
fi

cli=(colab --auth adc)
out="$project/results/l4_stage1/$job"
mkdir -p "$out"
"${cli[@]}" upload -s "$session" "$bundle" "content/$job.tgz"
"${cli[@]}" exec -s "$session" --timeout 600 --env "SMOKE_JOB=$job" \
    --env "SMOKE_GROUPS=${groups[*]}" <<'PY' 2>&1 | tee "$out/colab.log"
import os
import subprocess
from pathlib import Path

job = os.environ["SMOKE_JOB"]
work = Path("/content") / job
work.mkdir()
subprocess.run(["tar", "-xzf", f"/content/{job}.tgz", "-C", work], check=True)
subprocess.run(["bash", "scripts/fetch_vllm.sh"], cwd=work, check=True)
subprocess.run(["bash", "scripts/colab_bootstrap.sh"], cwd=work, check=True)
for group in os.environ["SMOKE_GROUPS"].split():
    subprocess.run([
        "bash", "-ec",
        'source .venv-gpu/activate-project; exec python -u scripts/smoke_baseline.py --group "$1" --result-json "$1.json"',
        "smoke", group,
    ], cwd=work, check=True)
PY
for group in "${groups[@]}"; do
    "${cli[@]}" download -s "$session" "content/$job/$group.json" "$out/$group.json"
    python3 - "$out/$group.json" "$group" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
if result["group"] != sys.argv[2] or not result["token_ids"] or not result["text"].strip():
    raise SystemExit("冒烟结果缺少预期的组名、生成 token 或答案文本")
print(result["group"], result["text"], result["token_ids"])
PY
done
echo "本机结果目录 $out"
