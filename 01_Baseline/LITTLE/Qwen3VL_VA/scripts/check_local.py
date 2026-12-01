"""用基线视频检查 CPU 环境、固定的 Qwen processor 和上游 EVS。"""

import json
import runpy
from math import prod

import torch
import yaml
from transformers import AutoProcessor
from transformers.video_utils import VideoMetadata

from smoke_baseline import PROJECT, engine_args, load_smoke_grid, make_request, verify_imported_sources


def main():
    lock = yaml.safe_load((PROJECT / "configs/env_lock.yaml").read_text())
    model = lock["model"]
    source = PROJECT / "upstream/vllm/vllm"
    verify_imported_sources(source, lock["vllm"]["commit"])
    evs = runpy.run_path(str(source / "multimodal/video_prune/evs.py"))

    processor_dir = PROJECT / "data/processor" / model["processor_revision"]
    if processor_dir.is_dir():
        processor = AutoProcessor.from_pretrained(processor_dir, local_files_only=True)
    else:
        processor = AutoProcessor.from_pretrained(
            model["id"], revision=model["processor_revision"]
        )
    smoke = load_smoke_grid()
    options = engine_args("B", model, smoke)
    request = make_request(smoke)
    frames, metadata = request["multi_modal_data"]["video"][0]
    metadata = VideoMetadata(**{k: v for k, v in metadata.items() if k != "do_sample_frames"})
    inputs = processor(
        text=[request["prompt"]], videos=[frames], video_metadata=[metadata],
        do_sample_frames=False, return_tensors="pt",
    )
    grid = inputs["video_grid_thw"][0].tolist()
    merge_size = processor.video_processor.merge_size
    rows = prod(grid) // merge_size**2
    # 相同向量使非首格得分打平，固定提交会按原行号顺序选取。
    features = torch.ones(rows, 4)
    rate = options["video_pruning_rate"]
    mask = evs["compute_retention_mask"](features, tuple(grid), merge_size, rate)
    retained = mask.nonzero().flatten()
    graph = options["compilation_config"]
    assert grid[0] == graph["encoder_cudagraph_max_frames_per_batch"], grid
    assert [rows] == graph["encoder_cudagraph_token_budgets"], (grid, rows)
    expected = max(rows // grid[0], int(rows * (1 - rate)))
    assert torch.equal(retained, torch.arange(expected)), retained
    print(json.dumps({
        "processor": type(processor).__name__, "video_grid_thw": grid,
        "pixel_values_videos": list(inputs["pixel_values_videos"].shape),
        "visual_rows": rows, "upstream_evs_retained_on_synthetic_features": len(retained),
    }))


if __name__ == "__main__":
    main()
