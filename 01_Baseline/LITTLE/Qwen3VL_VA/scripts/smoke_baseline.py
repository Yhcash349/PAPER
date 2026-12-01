"""在固定视频上运行一次 Qwen3-VL 请求；--describe 只在 CPU 构造输入。"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]


def load_smoke_grid():
    return yaml.safe_load((PROJECT / "configs/grids.yaml").read_text())["smoke"]


def make_request(grid=None):
    if grid is None:
        grid = load_smoke_grid()
    count, height, width = grid["frames"], grid["height"], grid["width"]
    frames = np.zeros((count, height, width, 3), dtype=np.uint8)
    side = max(1, min(48, height // 2, width // 2))
    top = min(96, height - side)
    start = min(8, width - side)
    end = min(width - side, start + 12 * (count - 1))
    for frame, left in zip(frames, np.linspace(start, end, count, dtype=int)):
        frame[top : top + side, left : left + side, 0] = 255

    metadata = {
        "fps": 2.0,
        "duration": count / 2.0,
        "total_num_frames": len(frames),
        "frames_indices": list(range(len(frames))),
        "do_sample_frames": False,
    }
    prompt = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>"
        "Which direction does the red square move?<|im_end|>\n<|im_start|>assistant\n"
    )
    return {"prompt": prompt, "multi_modal_data": {"video": [(frames, metadata)]}}


def engine_args(group, model, grid):
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    if grid["concurrency"] != 1:
        raise ValueError("该入口每次发送一个视频请求，请将 smoke.concurrency 设为 1。")
    count, height, width = grid["frames"], grid["height"], grid["width"]
    # 锁定的 2B 模型在 video_preprocessor_config.json 中覆盖了两项像素阈值。
    processor = Qwen3VLVideoProcessor(size={"shortest_edge": 4096, "longest_edge": 25165824})
    patches = processor.get_num_of_video_patches(count, height, width)
    time_grids = (count + processor.temporal_patch_size - 1) // processor.temporal_patch_size
    return {
        "model": model["id"],
        "revision": model["revision"],
        "tokenizer_revision": model["tokenizer_revision"],
        "dtype": grid["dtype"],
        "tensor_parallel_size": grid["tensor_parallel_size"],
        "max_num_seqs": grid["concurrency"],
        "max_model_len": 4096,
        "enable_prefix_caching": False,
        "mm_processor_cache_gb": 0,
        "limit_mm_per_prompt": {
            "image": 0,
            "video": {"count": 1, "num_frames": count, "width": width, "height": height},
        },
        "video_pruning_method": "evs",
        "video_pruning_rate": grid["pruning_rate"] if group == "B" else 0.0,
        "compilation_config": {
            "cudagraph_mm_encoder": group == "A-graph",
            "encoder_cudagraph_max_vision_items_per_batch": 1,
            "encoder_cudagraph_max_frames_per_batch": time_grids,
            "encoder_cudagraph_token_budgets": [patches // processor.merge_size**2],
        },
    }


def verify_imported_sources(module_dir, commit):
    checkout = PROJECT / "upstream/vllm"
    for relative in ("model_executor/models/qwen3_vl.py", "multimodal/video_prune/evs.py"):
        expected = subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{commit}:vllm/{relative}"]
        )
        if (module_dir / relative).read_bytes() != expected:
            raise RuntimeError(f"导入的 {module_dir / relative} 与固定提交 {commit} 不一致")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=["A-eager", "A-graph", "B"])
    parser.add_argument("--describe", action="store_true", help="输出输入与配置摘要后退出")
    parser.add_argument("--result-json", type=Path, help="将本次生成的答案、token ID 和输入摘要保存为 JSON")
    args = parser.parse_args()
    lock = yaml.safe_load((PROJECT / "configs/env_lock.yaml").read_text())
    grid = load_smoke_grid()
    options = engine_args(args.group, lock["model"], grid)
    request = make_request(grid)
    frames, metadata = request["multi_modal_data"]["video"][0]
    summary = {
        "group": args.group,
        "commit": lock["vllm"]["commit"],
        "engine_args": options,
        "sampling": {"temperature": 0.0, "max_tokens": 32},
        "prompt": request["prompt"],
        "frames_sha256": hashlib.sha256(frames.tobytes()).hexdigest(),
        "frames_shape": frames.shape,
        "metadata": metadata,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.describe:
        return

    import vllm

    module_dir = Path(vllm.__file__).resolve().parent
    verify_imported_sources(module_dir, lock["vllm"]["commit"])
    print(f"vLLM {vllm.__version__} ({module_dir})", flush=True)
    llm = vllm.LLM(**options)
    outputs = llm.generate([request], vllm.SamplingParams(**summary["sampling"]))
    completion = outputs[0].outputs[0]
    if not completion.token_ids:
        raise RuntimeError("本次请求没有生成 token")
    answer = {"text": completion.text, "token_ids": completion.token_ids}
    if args.result_json:
        args.result_json.write_text(json.dumps({**summary, **answer}, ensure_ascii=False) + "\n")
    print(json.dumps(answer, ensure_ascii=False))


if __name__ == "__main__":
    main()
