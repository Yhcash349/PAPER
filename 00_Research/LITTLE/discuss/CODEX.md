# 五个视觉推理选题的取舍与单卡验证方案

**建议先用一张 RTX 4090 验证方向二中的一个具体问题，把方向一的 CUDA Graph 当作必须超过的基线。** 对同一段视频、同一模型、同一批保留的视觉 token，能否缩短从视觉编码结束到语言模型可以读取输入之间的等待，进而缩短用户看到第一个答案 token 的时间（TTFT）？这个问题同时用得到实习中的 CUDA 调用分析、kernel 优化和 golden 输出比对，也有视频问答作为独立的视觉任务。建议先给它一次 **4–8 GPU 小时的可行性实验**。这是建议的租卡预算，性能收益尚待测量。

**拟题可写为《面向视频问答的视觉 token 剪枝后处理加速》**。以下评估对应 2026-11-19 版 `GPT.md`，首轮工作只依赖公开模型、代码和视频。

## 五个方向的取舍

| 原方向 | 在一张 24 GB 卡上先验证什么 | 论文成立的主要难点 | 优先级 |
|---|---|---|---|
| 二 · GPU 感知的视觉 token 剪枝 | 冻结 Qwen3-VL-2B 和剪枝规则，测保留索引、特征搬运、逐帧计数和位置构造的关键路径 | 必须在相同保留序列下胜过优化后的实现，并能解释收益在哪些视频规模出现 | **首选预实验** |
| 一 · 剪枝与 CUDA Graph 兼容 | 只 capture 视觉编码，原样在图外剪枝，再测进一步优化能多省多少 | 仅恢复一个框架功能，或仅胜过全 eager，独立成文偏弱 | **并入二，做强基线** |
| 三 · 动态分辨率窗口注意力 | Qwen2.5-VL-3B，测不同长宽比下的窗口元数据、首尾重排及现有 attention kernel | 上游已经跨层复用窗口顺序，剩余开销可能很小。重写 attention 的工期较高 | **主线止损后的第一备选** |
| 四 · 视觉编码器按形状混合精度 | 固定语言模型精度，测同一视觉层的真实 BF16、INT8 执行速度及文档识读精度 | 成熟工具已会按实测收益选精度。还需证明跨分辨率策略优于最佳静态配置 | **有可用 W8A8 后端再做** |
| 五 · 单卡视觉编码与语言解码并发 | 在一张卡上用两个独立请求制造可控重叠，测吞吐与逐 token 尾延迟 | 已有同卡调度论文和 side-stream 实现，低并发时可供重叠的工作也有限 | **留给后续系统章节** |

## 首选题为什么需要改写

一次 Qwen3-VL 视频请求先把视频编码成特征，再挑选要保留的视觉 token，按原顺序取出对应特征，将各帧特征与时间标记交错排列，最后送入语言模型。**剪枝发生在这条路径的视觉编码之后。** 因此，编码器看到多少输入、剪枝后总共保留多少 token、每个时间片具体保留哪些位置，是三个不同的问题。把剪枝后的序列统一 padding，并不能直接恢复编码器的图执行。[Qwen3-VL 编码器图配置](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2021) · [视频后处理](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2206)

令 `T` 为视频处理器产出的时间网格数，`P` 为每个时间片空间合并后的视觉 token 数，`q` 为剪掉的比例。在核查的 vLLM 提交中，EVS 总保留数是 `max(P, floor(T×P×(1−q)))`，VidCom² 是 `max(T, min(T×P, floor(T×P×(1−q))))`。本次在 CPU 上直接执行这两个源码计数函数。输入 `T=8、P=64`，当 `q=0.50 / 0.75 / 0.99` 时，EVS 分别返回 **256 / 128 / 64**，VidCom² 返回 **256 / 128 / 8**。网格和剪枝率固定，总保留数可以预先算出。画面内容改变的是索引和逐帧分配。时间标记与分隔符另计，`T` 也应从处理器读取，不能直接填视频原始帧数。[EVS 计数和选择代码](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/multimodal/video_prune/evs.py#L16) · [VidCom² 实现](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/multimodal/video_prune/vidcom2.py#L19) · [时间标记构造](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L1648)

**值得测的是输出布局和 CPU 等待。** 核查版本开启多模态剪枝时，Qwen3-VL 将 encoder graph 的适用模态设为空。源码解释，直接走图会绕过 eager 路径中的位置元数据和视频后处理。当前实现用布尔索引取出特征，并对 GPU 上的逐帧计数调用 `.tolist()` 交给 Python 构造布局。这里有可追踪的 host/device 依赖，但其对完整请求的影响仍未知。实验候选是沿用原选择规则，按已知总数预分配输出，以设备端逐帧计数和前缀和计算写入位置，让特征、原始位置和时间标记保持对应。先做 EVS 的等价实现，再用 VidCom² 的不同逐帧分配检验这一办法能否复用。[Qwen3-VL 后处理](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2206) · [EVS 原论文](https://arxiv.org/abs/2510.14624) · [VidCom²，EMNLP 2025](https://aclanthology.org/2025.emnlp-main.98/) · [作者的 Qwen2.5-VL 适配代码](https://github.com/xuyang-liu16/VidCom2/blob/main/token_compressor/vidcom2/models/qwen2_5_vl.py)

### 11 月的上游变化抬高了基线

源码固定于 vLLM 2026-11-19 的 `2986b5c`。11 月 8 日合入的两项改动已经让多个预算档共享图缓冲区，并让整批输入使用能容纳它的最小图，超过上限则走 eager。原建议的“多分几个桶、共享 buffer”已经进入上游。另有两个仍开放的 PR，分别处理剪枝配置下的**图像** encoder graph，以及按剪枝前长度计算 encoder 工作量。前者没有覆盖剪枝视频。复现实验应在同一提交上改动和对照，并保存 runner 与后端版本。[固定提交](https://github.com/vllm-project/vllm/commit/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448) · [共享图缓冲 #65084](https://github.com/vllm-project/vllm/pull/65084) · [整批 replay #65227](https://github.com/vllm-project/vllm/pull/65227) · [图像路径 #63954](https://github.com/vllm-project/vllm/pull/63954) · [预算修正 #63291](https://github.com/vllm-project/vllm/pull/63291)

正确性也会影响选题。11 月 18 日新开的 #68335 报告了部分大于 256 的整数位置在拼入 BF16 embedding 时发生舍入，并已提出精确打包方案。#68270 报告了视频命中 prefix cache 后，尾随文本的位置可能与冷请求不同。预实验主比较先关闭 prefix cache，以整数参考实现核对时间、空间坐标和尾随文本位置，另设一组缓存命中用例。若采用上游修复，所有对照共用相同补丁。单独修复这些错误已有直接先例。[位置精度 #68335](https://github.com/vllm-project/vllm/pull/68335) · [缓存命中位置 #68270](https://github.com/vllm-project/vllm/pull/68270)

论文竞争也已到算子层面。SparseVILA（ICCV 2025）公开了融合 softmax 和 attention 列归约的 Triton kernel，已在剪枝打分时避免写出完整 attention 矩阵。它适合与相同打分方式比较，EVS 的主计时仍应使用同一套余弦打分。EarlyTom（CVPR 2026）进一步在视觉编码器内部合并帧，作者报告的收益来自不同算法、模型和硬件。11 月 17 日的 PRUDENT 预印本已有代码，研究如何把预算重新分配给容易答错的图像请求。由此，首先检验**在相同视觉证据下，执行方式能贡献多少收益**，比再叠加一个近似 top-k 或预算预测器更容易得出可信结论。[SparseVILA 论文](https://openaccess.thecvf.com/content/ICCV2025/html/Khaki_SparseVILA_Decoupling_Visual_Sparsity_for_Efficient_VLM_Inference_ICCV_2025_paper.html) · [Flash-ColReduce](https://github.com/z-lab/flash-colreduce) · [EarlyTom 正式论文](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_EarlyTom_Early_Token_Compression_Completes_Fast_Video_Understanding_CVPR_2026_paper.html) · [EarlyTom 代码](https://github.com/viridisGreen/EarlyTom) · [PRUDENT 预印本](https://arxiv.org/abs/2611.22472) · [代码](https://github.com/LiZaiyuan0619/PRUDENT)

还有一个会影响选题边界的工业近邻。NVIDIA 的 EVS++ 已公开按 token 预算组合视频片段、管理流式会话和绝对时间戳的方案。其 Qwen3-VL 部分后处理通过预编译模块发布，从公开接口无法确认逐 token 搬运是否消除了主机同步。立题前应尽可能在共同支持的配置上补测其固定率 EVS，并记录版本、选择语义与输出差异。若无法对齐，只主张相对已核查的开源实现的改进。另有公开插件在视觉编码前按像素变化筛选 patch，作者报告这会改变后续帧的特征，适合作为质量与延迟的另一种取舍。[NVIDIA EVS++ 文档](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization/blob/81f34b9b60196836f46b818ff408bd39490c6469/docs/real-time-vlm.mdx#L1735) · [预编译模块](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization/tree/81f34b9b60196836f46b818ff408bd39490c6469/services/rtvi/rt-vlm/artifacts/vss-rt-vlm-3.3.0-26.07.4-x86-evs-cython/vllm/multimodal) · [编码前剪枝插件及其实验记录](https://github.com/sadbodhs/vlm_inference_optimization/blob/c9815a7e1d2c901b3b283de5c9a3a334e2b75e8a/PLAN.md#L776)

## 一张 4090 上的最小实验

**起点有外部实卡依据。** #63291 的提交者在单张 RTX 4090 24 GB 上，以 Qwen3-VL-2B-Instruct、BF16、TP=1、eager 和 0.75 剪枝率，对 8 段各含 16 帧、256×256 的合成视频完成真实权重生成。这一记录支持从该规模租用 4090 起步。公开问答准确率、大分辨率上限和本文拟议方法的加速仍待实测。本次工作环境显示为 GTX 1650 4 GB，只执行了上述 CPU 计数核对。[PR 实验记录](https://github.com/vllm-project/vllm/pull/63291) · [模型权重和处理器](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

**首次租卡的任务是决定是否值得写原型。** 先下载模型与一小组 Video-MME 短视频，冻结视频 ID、抽帧索引、提示、输出长度、模型 revision、vLLM SHA 和软件环境。从并发 1、16 帧、小分辨率起步，显存允许后一次只增加帧数或分辨率。记录处理器实际网格、剪枝前后 token 数和进程峰值显存，覆盖静态镜头与有明显运动的片段。先以合成视频重现公开配置，再计时真实视频。可从 `--video-pruning-rate 0.75 --video-pruning-method evs` 起步。用独立视频或关闭视觉结果缓存，确保重复测量时编码器实际执行。把首次编译、图 capture 和权重加载记为冷启动，另报热态。[vLLM 视频剪枝说明](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/docs/features/multimodal_inputs.md) · [Video-MME 数据与评测](https://github.com/MME-Benchmarks/Video-MME)

用 Nsight Systems 各录几条代表性请求，标出解码/预处理、视觉编码、选择与压紧、位置重建、LLM prefill 和首 token 发出。对固定输入再单独量无 profiler 的客户端 TTFT，分开记录直接传视频和复用已解码帧的时间。CUDA Events 测 GPU 段，主机等待与关键路径从时间线识别。**不要把重叠 kernel 的耗时加总成可省的 TTFT。** 若排除其他等待后，目标段只占真实 TTFT 的 3%，即使完全消除这一段，也至多减少约 3% 的延迟。再用 A 组的 encoder graph 节省量估算更强基线的 TTFT，避免用较慢的 eager 请求低估后处理占比。若多个常用网格的乐观上限仍低于投入门槛，便停止方向二，转测方向三。

### 哪些对照足以决定立题

| 对照 | 执行方式 | 要回答的问题 |
|---|---|---|
| A · 质量与延迟参照 | 完整视觉 token，视觉 encoder eager / graph 各跑一次 | 原模型的视觉质量，以及当前后端单独从 encoder graph 获益多少 |
| B · 现有剪枝实现 | EVS + eager 视觉编码 + 上游后处理 | 在固定剪枝率和缓存状态下，当前用户实际得到什么 |
| C · 最简单的兼容补丁 | 同一 EVS，只有视觉编码进图，图外沿用原样后处理 | 仅接通已有 graph 是否已经获得绝大部分收益 |
| D · 拟议实现 | C 加上设备端等价布局与压紧，另测 eager 编码 + 同一压紧 | 相对 C 的净收益，以及压紧能否独立起效 |

B 可直接做。C、D 需要原型，打开上游开关并不会自动产生 C。C 与 D 共用图预算、预热、视觉后端和 decoder 配置，记录图实际命中、回退次数和额外驻留显存。对 D 另加一个小对照，以相同 mask 比较原生 tensor 索引、库提供的 scan/gather 和自写实现，判断收益来自减少跨设备等待还是来自更快的 kernel。优先复用现有选择算法，把全局选择、计数和写出分开验证，避免强行把跨 block 依赖塞进一个 kernel。[上游图执行设计](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/docs/design/cuda_graphs_multimodal.md)

**正确性与视频质量。** 对同一组编码特征，逐项核对保留索引、同分时的选择顺序、逐帧计数、重排后的特征和整型位置。覆盖整帧无视觉 token、相邻帧极相似、镜头切换和尾随文本，再查真实视频的首 token logits 与答案一致率。A 与 B 给出剪枝本身的质量代价，C 与 D 给出等价实现是否额外影响答案。预实验可固定 30 段公开视频，正式评估扩到预先声明的 Video-MME 分组和 MVBench 时序任务，报告样本数、无字幕/带字幕协议和分组准确率。子集结果注明 ID，不引用为完整榜单分数。[Video-MME 作者评测](https://github.com/MME-Benchmarks/Video-MME) · [MVBench 数据与任务](https://huggingface.co/datasets/OpenGVLab/MVBench)

以下是**立题决策线**。建议在预先选定的至少两档常用网格上，分别比较 D 与 C。若 D 的热态 TTFT 中位数比 C 低 **5% 或更多**，按视频配对重采样得到的改善量 95% 置信区间排除零，P95 也没有明显退化，再扩大研究。重复多轮并交换运行顺序，报告毫秒、百分比、样本量和显存。若只有 C 胜过 B，适合交付框架补丁。若 D 的收益只出现在脱离整机的 microbenchmark，留下可复现的性能分析，停止扩写论文。5% 是本项目的投入取舍，会议没有这个录用标准。

**工期与卡数。** 首轮 4–8 GPU 小时用于测基线、找上限。若关键路径的可消除部分足以容纳目标收益，第一周实现 C 和等价性测试，第二周完成 D、两个网格的消融和真实视频计时。随后按实测每条耗时估算完整质量评估预算。第一张卡独立跑通，第二张 3090 只复测决定结论的配置，以检查收益能否跨硬件保留。只有 3090 时可直接从同一小网格起步，重新记录峰值显存和时间，不套用 4090 的结果。若峰值逼近 24 GB，先缩视觉预算、并发和最大上下文，同时记录图缓冲及 KV cache 的占用。第二张卡无需参与模型切分，无需训练模型。

## 另外三题各自要跨过哪道门槛

**方向三 · 窗口注意力。** 当前 Qwen2.5-VL 的 vLLM 代码在进入视觉 block 循环前用 `window_index` 排一次特征，层内按类型选择窗口或全局序列长度，离开循环并过 merger 后才用 `reverse_indices` 恢复顺序。原提案若按“每层往返重排”估算收益，会高估可优化空间。备选实验只需一张卡，固定 Qwen2.5-VL-3B，以相同 token 数的方图、长图和不同窗口边界占比测首尾重排、元数据和实际变长注意力（varlen attention）的耗时，并对照 vLLM 已启用的优化后端。若重排或边界处理占比可观，再尝试在 patch/merger 边界融合一次读写。用视觉特征误差和 DocVQA 验证位置与识读精度，论文同时报告端到端延迟。若时间由现有 GEMM/attention 占据，便不投入完整 fused attention 开发。[Qwen2.5-VL 技术报告](https://arxiv.org/abs/2502.13923) · [固定版本的视觉前向](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen2_5_vl.py#L1078) · [3B 模型](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)

**方向四 · 按形状混合精度。** RegCache（作者注明 ECCV 2026 录用）直接研究视觉编码器激活量化，论文包含 Qwen3-VL-2B、TensorRT INT8 和 A6000 实验，公开仓库的主要复现入口是 CLIP/ImageNet。NVIDIA Model Optimizer 已提供 Qwen3-VL 视觉侧 FP8 配方，其 ONNX Autotune 也会依据 TensorRT 实际加速决定是否保留量化配置。FP8 配方不能代替 3090 上的 INT8 实测。更值得测的问题是，小字和细节密集的高分辨率输入是否需要不同的精度分配，且这个规律能否迁移到校准集之外。先固定语言模型精度并分开校准集和测试集，比较 BF16、静态 W8A8、最佳静态混合配置和按形状切换，用 profiler 确认实际整数 kernel，同时计入转换、双套权重/engine 和峰值显存。报告 DocVQA 的 ANLS（基于字符编辑距离的答案相似度）与 TTFT。若单卡只能跑模拟量化，或最优静态配置覆盖各分辨率，暂缓本题。[RegCache 论文与录用信息](https://arxiv.org/abs/2510.04547) · [公开代码](https://github.com/spbob0418/RegCache) · [Model Optimizer 变更记录](https://github.com/NVIDIA/Model-Optimizer/blob/main/CHANGELOG.rst)

**方向五 · 单卡并发。** 一条请求的语言解码依赖自身的视觉输入。可供重叠的是请求 A 的解码和请求 B 的编码。SpaceServe（NeurIPS 2025）已研究同卡资源分配并公开代码。TensorRT-LLM 1.4.0rc4 已提供 `encoder_side_stream_max_ahead` 让后续请求提前编码，文档列出了与 encoder graph 的互斥及额外的显存成本。TriInfer（MLSys 2026）适合做论文对照，核查到的作者仓库提交只有 README 和许可证。只有未来确有多路相机或多用户负载时，才建议做这题，固定到达序列与 token 负载，对照串行、固定提前量和现有框架预取，比较同时满足 TTFT 与逐 token 延迟目标的请求数，再检查轻载与尾延迟。两条 stream 本身已经是公开能力。[SpaceServe 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/720e7ebc49c84252abc0754dddf80976-Abstract-Conference.html) · [作者代码](https://github.com/gofreelee/SpaceServe/blob/MultiGPUs/README.md) · [TensorRT-LLM 配置](https://nvidia.github.io/TensorRT-LLM/1.4.0rc4/llm-api/reference/MultimodalConfig.html) · [TriInfer 论文](https://proceedings.mlsys.org/paper_files/paper/2026/hash/f068c65585985c25c17f221390774ec7-Abstract-Conference.html) · [仓库快照](https://github.com/dongxianzhe/triinfer/tree/7c4e61c6658b1655bda7d7df64063adb0a07f991)

## 投稿与毕业时间倒排

| 常规论文渠道 | 官方日程与篇幅 | 适合本项目的条件 |
|---|---|---|
| **IEEE ICME 2027** | 2026-12-30 截稿，2027-03-24 通知，05-10 终稿及注册。最多 6 页含参考文献。[日期](https://2027.ieeeicme.org/about/important-dates) · [作者说明](https://2027.ieeeicme.org/authors/initial-author-instructions) | 距本次核查约六周。仅在 12 月上旬已有正确性、强基线和公开视频结果时考虑。常规和 special session 使用相同评审标准 |
| **IEEE ICIP 2027** | 2027-03-31 截稿，08-06 通知。最多 5 页正文加 1 页仅参考文献。[官方 CFP](https://2027.ieeeicip.org/wp-content/uploads/sites/8/2026/11/ICIP2027_Call_for_Papers.pdf) | **从零启动更适合按此准备**。征稿包含图像/视频理解与大网络压缩，适合一个窄机制加完整视觉实验。若毕业材料须在 8 月前提交，录用通知来不及 |

论文最有说服力的结果是一张**相同视频、相同保留序列、不同执行路径**的质量与 TTFT 对照表，再配一张解释 CPU 等待去向的时间线。只有算子加速或对一个框架开关的修复，支撑正式视觉会议的力度有限。以上渠道均有同行评审，现有证据不能估算录用概率。

**毕业可用性须回到个人培养方案。** 学院公开的 2023 级规定示例中，控制科学与工程、电子信息（自动化方向）的全日制学术型条款涉及导师认可、作者顺位及会议录用后注册。个人年级、学位类型和提交学位材料的月份在背景中没有给出。确定投稿前以对应版本核对论文类型、署名与单位、录用/注册凭证和最晚日期，尤其要看 2027 年 8 月是否来得及。公开条款有届别限制，不能据此保证 workshop、demo 或任一会议计入个人毕业成果。[学院按届别发布的成果要求](https://sais.sjtu.edu.cn/yjs_xgzc/1357.html)

大论文可以沿同一条证据链自然扩展。小论文先完成公开视频问答下的等价加速，随后再研究输入运动程度、视觉分辨率和服务延迟之间的关系。如果风电巡检项目启动，可复用同一套采样、位置核对和计时工具，检验运动镜头中短时出现的缺陷证据能否保留，并测巡检端的响应时间。现阶段只需公开模型和视频即可决定这个题是否值得投入。
