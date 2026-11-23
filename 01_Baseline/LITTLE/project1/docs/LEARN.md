# 从一段视频到第一个答案 token

假设你给模型一段视频，问“第二个路口的信号灯什么时候变绿？”连续几帧里，楼房和路面几乎相同，灯只占画面的一小块。模型可以少读重复的背景，但必须知道留下来的那块灯属于**哪个时刻、画面哪个位置**。本项目研究其中一个具体环节：视频已经编码完，哪些视觉特征值得保留也已经选好，怎样把这些特征正确而快速地交给语言模型？

## 一次视频问答里，时间花在哪里

| 按请求的实际顺序 | 数据变成什么 | 对首个答案的影响 |
|---|---|---|
| ① 解码视频、抽帧、切分图像 | 视频文件变成像素张量，以及时间和空间网格。一个时间格可以对应多张原始帧 | 这里决定了后面要编码多少内容 |
| ② 视觉编码器读取像素 | 图像块经过视觉网络，变成一行行特征向量。一行可以理解为某时某地的一块视觉证据，本文称其为视觉 token | 当前 EVS 要在这些特征上打分，这一步会先处理全部输入 |
| ③ EVS 选择并整理 | 将相邻时间格同一位置的特征做相似度比较，优先留下变化较大的行，首格全部保留。按视频原顺序取出选中行，再插入时间戳、视觉起止标记，附上位置 | 这里既有 GPU 计算，也有 CPU 等待。本项目关注这一段的后半部分 |
| ④ 语言模型读入问题和视觉证据 | 一次性处理输入序列（prefill），随后生成并返回答案的第一个文本 token | 从客户端发出请求到收到这个 token 的墙钟时间叫 **TTFT**，它包含前三步在关键路径上花费的时间 |

剪枝直接减少的是第④步要读的视觉行数，第②步已经发生。即使剪枝使语言模型更快，第③步新引入的索引、搬运和等待仍有成本。衡量收益时，先测用户少等了多少毫秒，再用算子计时解释差异。[EVS 原论文](https://arxiv.org/abs/2510.14624) · [vLLM 的 EVS 代码](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/multimodal/video_prune/evs.py#L38)

## 亲手排一次，就知道为什么会等 CPU

想象视频经过处理后有 3 个时间格，每格是 2×2 个位置，一共 12 行特征，原始行号从 0 到 11。剪掉一半，EVS 保留 6 行。下面的掩码是两段教学视频的例子，1 表示那一行被选中。两段的第一格都全留。

| 视频 | 三个时间格的掩码 | 压紧后的原始行号 | 各格保留数 | 纯视觉缓冲中的起点与终点 |
|---|---|---|---|---|
| A | `1111 / 0100 / 0001` | `[0,1,2,3,5,11]` | `[4,1,1]` | `[0,4,5,6]` |
| B | `1111 / 0000 / 0011` | `[0,1,2,3,10,11]` | `[4,0,2]` | `[0,4,4,6]` |

以 A 为例，第 11 行是时间格 2 的右下角。压紧后它搬到了新缓冲区第 5 行，但仍须携带原来的时空身份。以 B 为例，中间时间格的起点与终点都是 4，说明没有视觉特征要写，Qwen3-VL 仍为该格写入时间戳和视觉起止标记。最终送入语言模型的序列因此多于 6 行。Qwen 用多模态旋转位置编码（mRoPE）表达视觉行的时间和空间位置，实际数值还与文本起点有关。**已知要留六行，只解决了缓冲区有多大；还要解决每行写到哪里、原来属于哪里。** [Qwen3-VL 的逐格序列格式](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L1648)

这段 Python 只需 CPU。它从给定掩码算出上表，可用于核对未来 GPU 实现的输出顺序。

```python
from itertools import accumulate


def layout(mask_by_time):
    counts = [sum(flags) for flags in mask_by_time]
    offsets = list(accumulate(counts, initial=0))
    flat_mask = [keep for flags in mask_by_time for keep in flags]
    source_rows = [row for row, keep in enumerate(flat_mask) if keep]
    return source_rows, counts, offsets


video_a = [[1, 1, 1, 1], [0, 1, 0, 0], [0, 0, 0, 1]]
video_b = [[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 1, 1]]
assert layout(video_a) == ([0, 1, 2, 3, 5, 11], [4, 1, 1], [0, 4, 5, 6])
assert layout(video_b) == ([0, 1, 2, 3, 10, 11], [4, 0, 2], [0, 4, 4, 6])
```

现在对照上游代码。EVS 已经选出六个索引，按分数排名，然后将它们写成布尔掩码。Qwen3-VL 通过 `emb[retention_mask]` 按原始行序收集特征，用 `sum(...).tolist()` 把各格保留数交给 Python。在 GPU 完成计数前，CPU 无法取得这个列表。接下来 Python 用这个列表排时间标记，再把排好的 token ID 传回设备。另一个函数还会构造未剪枝序列的原始位置，随后取出保留行的位置。这里传回 CPU 的计数很少，**值得测的是等它返回会不会挡住下一步**。若 CPU 本来就有别的等待，移除这次回读也可能几乎省不到时间。[选中索引变掩码](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/multimodal/video_prune/evs.py#L75) · [计数回读](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2252) · [时间标记](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2300) · [位置构造](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2397)

## 论文和开源框架已经做到哪一步

| 已有工作 | 它解决了什么 | 对我们意味着什么 |
|---|---|---|
| EVS、VidCom²（后者发表于 EMNLP 2025） | EVS 按相邻时间格的视觉变化选行。VidCom² 根据帧的独特性分配预算，再保留代表性特征。两者都有可读实现 | 直接复用选择规则。先证明对 EVS 选定的行能做等价整理，有结果后再用 VidCom² 检查能否适配不同的逐格分配。[EVS 实现](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/multimodal/video_prune/evs.py#L38) · [VidCom² 论文](https://aclanthology.org/2025.emnlp-main.98/) · [作者代码](https://github.com/xuyang-liu16/VidCom2) |
| SparseVILA（ICCV 2025）、EarlyTom（CVPR 2026） | SparseVILA 已有面向剪枝打分的高效 GPU 算子。EarlyTom 更早在视觉编码器内合并帧，能减少编码工作，也改变后续层的输入 | 前人已研究真实硬件开销。我们要回答的是在**相同编码特征和保留序列**下，执行路径单独能带来什么。跨模型的论文加速比不能直接当成本机基准。[SparseVILA 论文](https://openaccess.thecvf.com/content/ICCV2025/html/Khaki_SparseVILA_Decoupling_Visual_Sparsity_for_Efficient_VLM_Inference_ICCV_2025_paper.html) · [算子代码](https://github.com/z-lab/flash-colreduce) · [EarlyTom 论文](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_EarlyTom_Early_Token_Compression_Completes_Fast_Video_Understanding_CVPR_2026_paper.html) · [作者代码](https://github.com/viridisGreen/EarlyTom) |
| vLLM 视觉编码器 CUDA Graph | CUDA Graph 可预先记录一串 GPU 操作，下次以较少的 CPU 提交动作重放。vLLM 已实现输入预算分档及图缓冲复用。在核查版本中，Qwen3-VL 的图路径绕过了剪枝与位置后处理，开启剪枝时框架关闭 encoder graph | 必须手工接出“编码进图、剪枝仍走旧路径”的对照。只有先测它，才能把图的收益与新布局的收益分开。[固定源码及关闭原因](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2021) · [上游图执行设计](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/docs/design/cuda_graphs_multimodal.md) |
| NVIDIA EVS++ | 已有按 token 预算组合连续片段、流式会话和绝对时间戳。Qwen3-VL 的部分底层功能以预编译模块发布 | 这是需要说明的直接近邻。可比配置上测固定剪枝率，公开接口无法判定的内部同步细节标为未知。[官方说明](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization/blob/81f34b9b60196836f46b818ff408bd39490c6469/docs/real-time-vlm.mdx#L1735) |

## 我们的工作具体体现在哪里

**目前已完成的是定位和验算。** 已把初始设想落实到可点击的源码位置，区分出了总长度、逐格数量和原始坐标三个量，核对了固定网格下的保留数，并在 CPU 上运行了本页示例。对首格全留、其余八行任选两行的全部 28 种掩码，也核对了原始行序、逐格数量和偏移。这个小测试只验证布局推导。这些证据足以设计实验。本项目的 CUDA 补丁、GPU 时间线、问答分数和延迟收益仍待产出。

| 接下来要交付的工作 | 你实际要做什么 | 什么证据说明这一步做完了 |
|---|---|---|
| 1 · 可复现的瓶颈测量 | 用单张 4090、冻结的 2B 权重和相同抽帧建立无剪枝、现有 EVS 两条路径。区分视频解码、视觉编码、布局整理、语言模型 prefill | 一份能重放的输入清单，一张标出 GPU 等待点的 Nsight Systems 时间线，以及无 profiler 的客户端 TTFT 分布 |
| 2 · 两个廉价对照 | 让视觉编码器进图，图外原样后处理。再复用 EVS 已选的索引，按原始行号排序，用库函数取特征，仍保留原来的时间标记构造 | 同视频逐项比对，分别量出只开图和只换索引能省的时间。库实现若已足够快，也值得记录 |
| 3 · 拟议的设备端布局 | 提前准备由抽帧时间决定的标记。在 GPU 上算各格保留数及前缀和，据此把特征、标记和原始位置写入正确行。模型启用额外视觉特征（DeepStack）时也要逐行对齐 | 与原实现比对保留索引、顺序、标记、整数时空位置和特征值。把提前准备和数据传输的时间计回完整请求 |
| 4 · 视频任务与收益边界 | 在公开问答上验证同一视频与提示的输出，覆盖静态与运动镜头、整格被剪掉、同分选择、长位置和缓存命中，比较两档网格 | 报告逐视频配对的 TTFT、P95、显存和答题准确率。质量差异分别追溯到原剪枝、图执行或新布局，再决定能写进论文的结论。[视频数据与评测](https://github.com/MME-Benchmarks/Video-MME) · [时序任务 MVBench](https://huggingface.co/datasets/OpenGVLab/MVBench) |

**第一天最值得带回来的数字**是，用户总共等了多少毫秒，其中有多少毫秒确实被逐格计数和布局挡住。举例说，如果沿用原后处理的图执行版本首 token 用了 100 ms，其中 4 ms 是可消除且没有与别处重叠的布局时间，即使把这 4 ms 加速两倍，也只省 2 ms。这是算例。真实结论要靠租卡测量，测得窗口很小就可以及时换题。首轮预算、立题标准和唯一的近期备选见[研究方向决议](../../../../00_Research/LITTLE/FINAL.md)。
