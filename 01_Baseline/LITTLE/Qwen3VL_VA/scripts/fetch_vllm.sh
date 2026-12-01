#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "$0")/.." && pwd)
if (( $# > 1 )) || [[ -n ${1:-} && $1 != --with-eval ]]; then
    echo "用法: bash scripts/fetch_vllm.sh [--with-eval]" >&2
    exit 2
fi

mkdir -p "$project_dir/upstream"
fetch_checkout() (
    name=$1
    remote=$2
    revision=$3
    source_dir="$project_dir/upstream/$name"
    if [[ ! -e "$source_dir" ]]; then
        temp_dir=$(mktemp -d "$project_dir/upstream/.$name-XXXXXXXX")
        trap 'rm -rf -- "$temp_dir"' EXIT
        git -C "$temp_dir" init -q
        git -C "$temp_dir" remote add origin "$remote"
        git -C "$temp_dir" fetch --depth=1 --no-tags origin "$revision"
        git -C "$temp_dir" switch --detach "$revision"
        mv -Tn -- "$temp_dir" "$source_dir"
    fi
    if [[ ! -d "$source_dir/.git" ]] || [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ]]; then
        echo "已有 $source_dir，请先核对其来源和 HEAD。自动恢复仅写入新目录。" >&2
        exit 1
    fi
    echo "$name $revision: $source_dir"
)

fetch_checkout vllm https://github.com/vllm-project/vllm.git 2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448
if [[ ${1:-} == --with-eval ]]; then
    fetch_checkout Qwen3-VL https://github.com/QwenLM/Qwen3-VL.git 96588727e44c78b25ba03ea03b8e12f7e64fd0da
    fetch_checkout Video-MME https://github.com/MME-Benchmarks/Video-MME.git 06c2315b892f88578f81d73205d07cf576f292b9
    fetch_checkout parse_answer https://github.com/thanku-all/parse_answer.git afd52cfe3dde5b3685e0d4f760c10c756860c758
fi
