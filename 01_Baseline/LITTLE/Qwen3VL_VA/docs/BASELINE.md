# Qwen3-VL 视频 baseline 从哪里开始

主基线采用 vLLM 官方提交 `2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448`。它已有完整的视频请求、EVS、DeepStack、位置处理和编码器 CUDA Graph 路径。单个视频从内存 RGB 帧及时间元数据进入处理器，再经视觉编码器、可选剪枝和语言模型生成答案。项目的 A-eager、A-graph、B 可以共用这个提交、同一个模型快照和同一份输入。[固定版本源码](https://github.com/vllm-project/vllm/tree/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448) · [模型快照](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)

## 可直接复用的上游代码

| 来源 | 已核实的入口 | 本项目用法 |
| --- | --- | --- |
| vLLM 冻结版 | `run_qwen3_vl` 给出视频占位符和 prompt；同文件将单个视频封装为 `[(video_array, metadata)]` | [本地冒烟入口](../scripts/smoke_baseline.py)沿用请求协议，将原例的 4B 换为固定 2B、单请求和 16 帧合成视频。[原例](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/examples/generate/multimodal/vision_language_offline.py#L1803) |
| QwenLM/Qwen3-VL | `evaluation/VideoMME/dataset_utils.py` 提供按时长读取问题及无字幕选择题构造；`run_videomme.py` 提供推理及评测 JSONL 的字段映射 | 质量评测阶段可复用题面与样本 ID，再按本项目冻结的帧索引喂入视频。原脚本的 `run_evaluation` 会初始化外部 judge；本地可先按固定选项解析并统计逐题一致率。[题面与样本](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/evaluation/VideoMME/dataset_utils.py#L89) · [评测入口](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/evaluation/VideoMME/run_videomme.py#L210) |
| Video-MME 作者仓库 | 官方数据发布说明与 `evaluation/output_test_template.json` 示例 | 沿用视频、题号、时长分组和结果字段。示例含尾随逗号，提交评测的结果应使用标准 JSON 序列化。[输出示例](https://github.com/MME-Benchmarks/Video-MME/blob/06c2315b892f88578f81d73205d07cf576f292b9/evaluation/output_test_template.json#L19) |
| thanku-all/parse_answer | Video-MME README 指向的独立计分器 `eval_your_results.py`，只依赖 Python 标准库 | 按视频和任务类别汇总。CLI 默认要求每个时长组恰有 300 段；30 段预实验需适配子集，并声明无法解析答案的分母口径。上游计数只纳入成功抽取选项字母的答案。[作者说明](https://github.com/MME-Benchmarks/Video-MME/blob/06c2315b892f88578f81d73205d07cf576f292b9/README.md#L139) · [固定计分脚本](https://github.com/thanku-all/parse_answer/blob/afd52cfe3dde5b3685e0d4f760c10c756860c758/eval_your_results.py#L151) |

## 固定版本的本地源码

`bash scripts/fetch_vllm.sh --with-eval` 从上述 GitHub 仓库恢复四份完整工作树。只做合成视频推理时使用原来的无参数命令即可。四份工作树均已逐库通过 `git fsck --full`、固定 HEAD 和干净工作树检查，跟踪项含普通文件和符号链接。四个提交的 Git 子模块条目及 Git LFS 指针数均为零。历史深度为一层。

| 本地目录 | 固定提交 | 跟踪项 |
| --- | --- | ---: |
| `upstream/vllm` | `2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448` | 9664 |
| `upstream/Qwen3-VL` | `96588727e44c78b25ba03ea03b8e12f7e64fd0da` | 154 |
| `upstream/Video-MME` | `06c2315b892f88578f81d73205d07cf576f292b9` | 13 |
| `upstream/parse_answer` | `afd52cfe3dde5b3685e0d4f760c10c756860c758` | 2 |

合成视频入口直接生成 RGB 帧。正式 Video-MME 评测另需测试集标注、`videos/<videoID>.mp4` 和冻结的子集抽帧清单；Qwen 适配器通过 `load_dataset(data_dir)["test"]` 读取标注。若独立使用原版 Qwen 评测入口，还需按其 `evaluation/VideoMME/requirements.txt` 准备 `datasets`、`pandas`、`qwen-vl-utils` 等，字幕路径另用 `decord` 与 `pysubs2`。项目当前 GPU 锁面向合成视频 baseline。仅查看计分器 CLI 可运行 `.venv/bin/python upstream/parse_answer/eval_your_results.py --help`。[数据发布](https://huggingface.co/datasets/lmms-lab/Video-MME) · [Qwen 适配器依赖](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/evaluation/VideoMME/requirements.txt)

冻结版 `compute_retention_mask` 使用稳定降序排序确定 EVS 入选集合。B 的 `_postprocess_video_embeds_evs` 用布尔掩码取视觉行，将每格计数转成 Python 列表，再调用 `_create_final_video_embeddings`。同一文件的 `get_encoder_cudagraph_config` 在启用剪枝时返回空模态列表。C 的改造需要保留原后处理的每视频返回契约。[EVS 选择器](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/multimodal/video_prune/evs.py#L38) · [编码器图](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2021) · [B 的拷贝和计数](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2254)

本次另外检查的上游 main 快照 `09cfb1a` 仍有剪枝关闭图的判断和逐格计数回读。PR #63291 中 16 帧、256×256、2B BF16 的 RTX 4090 记录来自作者在其他提交上做的调度回归实验，本项目只借用其输入规模。[main 图开关](https://github.com/vllm-project/vllm/blob/09cfb1a6033f453bbb666fe01eb94127b5965b32/vllm/model_executor/models/qwen3_vl.py#L2122) · [main 计数回读](https://github.com/vllm-project/vllm/blob/09cfb1a6033f453bbb666fe01eb94127b5965b32/vllm/model_executor/models/qwen3_vl.py#L2364) · [原始 4090 记录](https://github.com/vllm-project/vllm/pull/63291)

## 本机检查及实卡用法

从项目根执行。第一条命令在 `upstream/vllm` 恢复完整工作树，只取固定提交的一层历史。第二条按 [grids.yaml](../configs/grids.yaml) 的 `smoke` 配置构造帧、计算图预算，并在本地虚拟环境里输出模型 revision、参数、帧 SHA-256 和时间元数据。

```bash
bash scripts/fetch_vllm.sh
.venv/bin/python scripts/smoke_baseline.py --group B --describe
```

在装好固定 vLLM 的目标 GPU 虚拟环境中，每条命令分别创建一个引擎，对同一段向右移动的红方块视频生成最多 32 个 token。三次均采用 BF16、TP=1、并发 1、贪婪解码，关闭 prefix caching 与处理器缓存。脚本先校验实际导入的模型与 EVS 两份 Python 文件，再打印 vLLM 版本、导入路径、生成文本和 token ID。首次运行需要能读取锁定的模型权重。

```bash
python scripts/smoke_baseline.py --group A-eager
python scripts/smoke_baseline.py --group A-graph
python scripts/smoke_baseline.py --group B
```

A-eager 与 B 关闭编码器图，剪枝率分别为 0 与 0.75。A-graph 开启编码器图，为这档输入指定 512 个输出 token 的捕获预算。三组共享解码器设置。正式报告图命中时需从实际 worker 的管理器计数或 CUDA 时间线确认 replay；该脚本只读取一次请求完成后的结果，热态首 token 计时属于单独的流式客户端实验。[上游图统计](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/v1/worker/encoder_cudagraph.py#L899)

这组预算可从输入推导。模型每两帧组成一个时间格，每个空间 patch 边长 16，故 16 帧 256×256 的网格为 `[8, 16, 16]`。编码器按时间格构造 8 段注意力序列，需要 9 个累计边界，所以这里的 `encoder_cudagraph_max_frames_per_batch` 取 8。空间每 2×2 个 patch 合并，捕获所需输出预算是 `8 × 8 × 8 = 512`。[帧数与网格](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L1011) · [序列边界](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L803) · [输出预算](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/encoder_cudagraph_utils.py#L55)
