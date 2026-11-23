# 面向“一发论文”的 CV + AI Infra 低成本研究方向调研报告

## 执行摘要

我把“继承高水平论文的方法，在更具体、更窄、更容易做完的问题上形成增量创新”理解为：**不去和顶会工作正面竞争一个全新的算法，而是找一个已经被高水平论文证明有效的 principle，再迁移到尚未被充分工程化、硬件化或系统化的问题上**。这条路线适合你的约束，但有一个底线：不能只是把 A 论文代码搬到 B 模型；至少要新增一种**新的计算约束、系统瓶颈、硬件映射或模型结构特性**，并通过 end-to-end 实验说明为什么原方法不能直接解决。

截至 **2026 年 11 月 19 日**，我认为最值得你优先验证的五个方向如下。这里的排序不是“学术想象空间”排序，而是按**毕业可行性 + 真实创新空间 + 4090 可做 + CUDA/Profiling 技能复用**综合排序。

| 排名 | 方向 | 核心迁移关系 | 单卡可行性 | 创新性 | 实现性 | 我估计的“一发论文”可行性 |
|---|---|---|---:|---:|---:|---:|
| **Top 1** | **动态视觉 Token Pruning × CUDA Graph 协同优化** | CUDA Graph / shape bucketing → 动态 Video/VLM pruning | 很高 | **8.3/10** | **9.0/10** | **8.5/10** |
| **Top 2** | **GPU-aware Visual Token Pruning + Fused Compaction Kernel** | DynamicViT / SparseVLM / VisionZip → hardware-aware pruning | 很高 | **7.8/10** | **9.1/10** | **8.2/10** |
| 3 | **Qwen2.5-VL Vision Encoder 专用 Fused Window-Attention Kernel** | FlashAttention/NATTEN → dynamic-resolution VLM ViT | 很高 | 7.2/10 | 8.7/10 | 7.5/10 |
| 4 | **视觉编码器 Shape-aware Mixed-Precision Quantization** | SmoothQuant/AWQ/MBQ → dynamic-resolution ViT | 高 | 6.8/10 | 8.2/10 | 7.0/10 |
| 5 | **单 GPU Encoder–Decoder 异构流水与调度** | SpaceServe/TriInfer → 消费级 GPU 小规模 VLM serving | 中等 | 7.1/10 | 6.2/10 | 6.5/10 |

这五个方向里，**我最推荐前两个，而且优先级差异明显**。最值得做的是“动态 pruning 和 CUDA Graph 原本互相冲突，如何把二者变成协同优化”。这不是我凭空构造的 gap：目前 vLLM 官方 multimodal implementation 已经支持 video token pruning，同时也支持 vision encoder CUDA Graph，但官方文档明确说明，**开启 video pruning 时 encoder CUDA Graph 会被关闭，因为 pruning 后 token 数量是 data-dependent，无法直接复用静态 graph**。citeturn103209search6turn323444search2 这恰好形成一个非常具体、可测、可实现而且截止 2026 年仍真实存在的系统问题。

第二推荐的是视觉 Token pruning 的 **GPU-aware 实现**。SparseVLM、VisionZip、FasterVLM 等工作已经把“哪些 Token 可以删”做得相当拥挤，但大量工作主要优化 FLOPs/token 数量；SparseVLM 自己就报告了 FLOPs 减少和 CUDA latency 之间并非一一对应。citeturn103209search5 因此，一个更适合你的切口不是再发明 scoring function，而是研究 **pruning 的实际 GPU execution cost：score → top-k → index/gather → pack → variable-length attention**，并通过 fused kernel 和硬件友好的 token budget 让“理论 FLOPs 降低”真正转化成 wall-clock 加速。

一个关键判断是：**不要把“视觉 Token pruning 本身”当论文主创新。** 2025 年以后这一方向已经非常拥挤：SparseVLM 已进入 ICML 2025，VisionZip 是 CVPR 2025，DyCoke 是 CVPR 2025，FrameFusion、AIM 和相关 pruning 工作则进一步进入 ICCV 2025。citeturn103209search5turn750035search0turn103209search0turn103209search2turn103209search4 你的机会更偏向 **algorithm–system co-design**。

## 五个方向的整体判断与研究边界

建议的研究逻辑可以概括成：

```mermaid
flowchart LR
    A[成熟高水平方法] --> B[找到具体模型的新计算特征]
    B --> C[Profiling 找真实瓶颈]
    C --> D[算法约束调整]
    D --> E[CUDA/Triton/TileLang Kernel]
    E --> F[Runtime / CUDA Graph / Scheduler]
    F --> G[End-to-End VLM Benchmark]
```

对你而言，比较理想的小论文不是“提出一个比别人高 0.3 分的新 token scoring”，而是：

> **已有方法在理论上减少计算 → 但在真实 GPU 上没有充分兑现 → 找到原因 → 设计 hardware-friendly 版本 → Kernel + Runtime 联合优化 → 在 VLM 任务上证明精度基本不变且 TTFT/Latency/Memory 有稳定收益。**

这种叙事和你日常做 CUDA API、Kernel、Nsight Systems/Nsight Compute、推理框架和 GPU ISA 分析的工作高度一致。

资源估计统一按 **RTX 4090 24 GB + 64 GB 主机内存**计算。Qwen2.5-VL 官方提供 3B/7B 模型，Vision Transformer 使用 dynamic resolution 与 window attention，因此 3B 版本非常适合作为单卡主实验对象；7B 可用于补充验证。citeturn221802academia7turn221802search0

## 方向一：Pruning-Compatible CUDA Graph——让动态视觉 Token 压缩重新获得 CUDA Graph 加速

**一句话概述：把 CUDA Graph 的静态 shape/bucket 思路迁移到动态 Video/VLM Token Pruning，使 pruning 与 graph replay 不再互斥。**

这是五个方向里我最推荐的。

当前 vLLM 已经开始为 Vision Encoder 提供 CUDA Graph：它会针对多个 token budget 预 capture graph，在运行时选择能容纳请求的最小 budget；官方说明它的主要目标就是减少小 batch Vision Encoder 的 CPU kernel-launch overhead。citeturn323444search1turn323444search2 但与此同时，vLLM 的 Video Token Pruning 文档明确说明：开启 EVS/VidCom2 后，由于剩余 Token 数由输入决定，**encoder CUDA graph 被自动关闭**。citeturn103209search6turn323444search2

这已经不是“可能存在的问题”，而是一个官方实现中明确存在的工程断点。

**高水平方法来源。** 第一类是 CUDA Graph/shape-bucketing 的系统思想，vLLM 当前的 Vision Encoder CUDA Graph 实现已经采用 token-budget graph capture 和共享 buffer，说明“多个 shape bucket 共存”本身在工业推理框架中是有效路径。citeturn323444search1 第二类是 Video Token Compression。DyCoke（CVPR 2025）通过 temporal compression 和动态 KV reduction 加速 Video LLM；FrameFusion（ICCV 2025）利用相邻帧 token similarity 进行 merge/prune；EVS 则直接利用视频时间冗余删除静态 patch。citeturn103209search0turn103209search2turn103209academia9

关键链接：

| 类型 | 工作 |
|---|---|
| 高水平视觉方法 | [DyCoke, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Tao_DyCoke_Dynamic_Compression_of_Tokens_for_Fast_Video_Large_Language_CVPR_2025_paper.html) |
| 高水平视觉方法 | [FrameFusion, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Fu_FrameFusion_Combining_Similarity_and_Importance_for_Video_Token_Reduction_on_ICCV_2025_paper.html) |
| 系统基础 | [vLLM Vision Encoder CUDA Graph](https://docs.vllm.ai/en/stable/design/cuda_graphs_multimodal/) |
| 直接应用/GAP | [vLLM Multimodal Video Token Pruning](https://docs.vllm.ai/en/latest/features/multimodal_inputs/) |

### 可以真正写进论文的增量

不是“给 pruning 加 CUDA Graph”，而应该定义成 **Graph-Compatible Dynamic Sparsification**。核心机制建议做三层。

第一层是 **budget-constrained pruning**。例如原本某张视频经过 pruning 后剩余 1374 tokens，不直接产生 1374 这个任意 shape，而是映射到预定义集合：

\[
B=\{512,768,1024,1536,2048,3072,\ldots\}.
\]

Pruning 算法必须满足 `retained_tokens ≤ nearest_bucket`，并通过质量模型决定 bucket。

第二层是 **bucket-aware token packing**。把 `score → select → gather → padding/packing` 融成一个 Triton/TileLang kernel，并输出固定的 graph-compatible tensor。

第三层才是 **CUDA Graph replay**。预 capture 每个 token bucket 的 vision/projector 或 vision→LLM prefill 子图。

创新边界非常清楚：**算法部分决定“保留什么以及保留多少”，系统部分决定“保留下来的动态结果如何映射成有限静态 execution shapes”**。如果最终只是手工设置几个固定 pruning ratio，就不够；最好加入一个低成本的 input-aware budget selector。

同类查重方面，这个 gap 到 2026-11-19 仍然相当明确。vLLM 已经分别实现 pruning 和 encoder CUDA Graph，但二者目前显式互斥。citeturn103209search6turn323444search2 TensorRT-LLM 也已经发展 encoder CUDA graph 和 encoder side-stream 等 multimodal 优化，因此“仅加入 CUDA Graph”没有新意。citeturn345732search2 真正可以占据的点是 **dynamic sparsity × static graph execution**。

Baseline 推荐 Qwen2.5-VL-3B；视频方面用 Qwen3-VL/vLLM 已支持的 EVS 更方便做系统实验。Qwen2.5-VL 本身具有 dynamic resolution/window attention，非常适合测试不同视觉 token 数。citeturn221802academia7 Benchmark 可从短视频开始，用 MVBench/Video-MME；若只做图像，也可用 TextVQA、DocVQA、AI2D。最终指标必须至少包括 **TTFT、Vision Encoder latency、Prefill latency、CUDA kernel launch 数、GPU active time、Peak Memory 和任务准确率**。

Kernel/Runtime 工作量预计包括：一个 fused prune/pack kernel，一个 bucket manager，一套 CUDA Graph capture/replay 修改，以及 vLLM 或独立 PyTorch runtime integration。无需训练模型。

单 4090 的开发验证足够。3B 模型 BF16 主实验预计显存约在十几 GB 到 20 GB 量级，具体取决于 token 数、framework 与 cache，因此应以实测为准；这里不给出虚假的固定数值。一次 1000～3000 sample 的推理 benchmark 大概率是小时级而不是天级工作，真正时间主要花在系统开发而非 GPU 训练。

**止损门槛：**如果在 batch=1、视觉 token 1K～8K 范围内，关闭 Graph 与 bucket graph 的 TTFT 差异平均不到 **5%**；或者 bucket padding 带来的 GPU compute overhead 抵消了 launch saving，就不要继续扩展成完整系统。第二个止损点是：如果只能在极小图像上有收益，而典型高分辨率输入没有收益，就降级为普通工程优化，不作为论文主线。

投稿上，我会优先考虑 **ICME / ICIP / ICPR / ACM MM workshop / CVPR/ICCV workshop / 国内 CCF-B/C 档系统或视觉 venue**，而不是一开始冲 MLSys。方法完整、实验充分时再尝试更高。我的评分是：**创新性 8.3、实现性 9.0、发表概率 8.5**。

### 四周执行计划

第一周只做 profiling。跑 Qwen2.5-VL/Qwen3-VL，分别测 no-pruning、EVS pruning、CUDA Graph，确认 pruning 使 Graph disabled 后的 launch overhead。交付物应是一张 Nsight Systems timeline、一张 token-length distribution 图，以及一个拆解 TTFT 的表格。

第二周实现 fixed-budget pruning。先不追求复杂算法，只做 `{512,1024,2048,4096}` 四档，并确保输出 tensor shape 固定。交付物是 accuracy-vs-token-budget 与 latency-vs-budget 曲线。

第三周实现 fused `score/select/pack` kernel 和 graph capture/replay，至少比较 PyTorch `topk + gather`、Triton kernel 和 CUDA Graph 三个版本。

第四周补 Video-MME/MVBench 或图像 benchmark，做 ablation：bucket granularity、padding overhead、pruning ratio、batch size、image/video token length，再整理论文图表。

**24 小时验证实验：**直接 fork vLLM，先不写动态算法。准备 4 个固定 token budgets，对 100～300 个 video/image 请求分别跑 eager 和 graph replay；人为将 pruning 结果 padding 到最近 bucket。若“Graph + padding”在至少两个常见 token 区间获得 **>8～10% encoder/TTFT 收益**，这个方向就值得继续。如果连这个理想化版本都没有收益，应立即放弃。

**推荐优先级：S。**

## 方向二：GPU-aware Visual Token Pruning——从“少 Token”升级到“GPU 真正更快”

**一句话概述：继承 DynamicViT、SparseVLM、VisionZip 的 Token reduction 思想，但把目标从 FLOPs/Token 数转向真实 GPU latency，并专门优化 pruning/compaction 开销。**

DynamicViT 在 NeurIPS 2021 已经证明动态 Token sparsification 可以在 ViT 中取得真实吞吐提升；其方法通过逐层预测 token importance，并动态去掉冗余 token。citeturn750035search4 后续 VLM pruning 发展非常快：SparseVLM 已进入 ICML 2025，并报告在 LLaVA 上降低 54% FLOPs、37% CUDA latency，同时保持约 97% 原始精度；VisionZip 则成为 CVPR 2025 的代表性 training-free token compression 方法。citeturn103209search5turn750035search0

这反而留下了一个适合 Infra 的问题：

> **为什么 token/FLOPs 减少 50%，真实 latency 往往只下降 20～40%，甚至某些小 batch 下几乎没收益？**

原因值得通过 Profiling 真正量化，而不是猜测：Top-K、sort、index、gather/scatter、non-contiguous memory、动态 shape 以及小 kernel launch 都可能形成额外开销。最终论文需要用 Nsight 数据证明主要瓶颈。

关键链接：

| 类型 | 工作 |
|---|---|
| 高水平基础 | [DynamicViT, NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/747d3443e319a22747fbb873e8b2f9f2-Abstract.html) |
| 高水平 VLM | [SparseVLM, ICML 2025](https://proceedings.mlr.press/v267/zhang25s.html) |
| 高水平 VLM | [VisionZip, CVPR 2025 GitHub](https://github.com/dvlab-research/VisionZip) |
| 可迁移承载方法 | [FasterVLM](https://arxiv.org/abs/2412.01818) |
| 官方代码 | [SparseVLM GitHub](https://github.com/Gumpest/SparseVLMs) |

具体方法建议叫 **Hardware-Aware Token Compaction**，不要再设计复杂 attention score。直接选一种已有 scoring，例如 CLS attention 或 similarity score，然后创新放在下面三个地方。

首先，限制 token 数为 Tensor-Core/attention-kernel 友好的粒度，例如 64/128 token multiples，而不是 arbitrary Top-K。其次，把 `importance calculation + threshold + prefix sum/index generation + compact` 尽可能 fusion。最后，允许少量“算法妥协”：比如不追求 exact global Top-K，而使用 tile-local Top-K + global quota，这样避免昂贵全局 sorting。

这里的高水平迁移关系非常漂亮：**FlashAttention 的核心教训不是“写一个快 attention”，而是 IO complexity 必须和算法共同设计。** FlashAttention 通过 tiling 减少 HBM 访问，而 FlashAttention-2 进一步优化 thread-block/warp work partition。citeturn750035academia11turn750035academia12 你可以把同样的 IO-aware 思路迁到 visual token compaction。

查重风险比方向一高，因为 visual token pruning 已很拥挤。FasterVLM、VisionZip、SparseVLM、AIM、ICVS 等都在做 selection/merging。citeturn750035academia10turn750035search0turn103209search4turn750035search2 因此论文中绝不能说“我们提出新的 pruning 方法”。你的区分点应该是：**他们优化信息选择，我们优化 sparse result 到 dense GPU execution 的映射，并系统分析 FLOPs–latency gap。**

Baseline 推荐 **Qwen2.5-VL-3B、LLaVA-1.5-7B**，前者更现代，后者方便和大量 pruning 工作对比。任务选 TextVQA、POPE、GQA、MME 中的 2～4 个即可，不需要十几个 benchmark。SparseVLM、VisionZip 等已有开源实现可以直接复现。citeturn103209search5turn750035search0

Kernel 至少做三版：PyTorch `topk/index_select` baseline、Triton/TileLang fused compaction、hardware-aware approximate selection。指标除了 TTFT/latency，还必须报告 kernel execution time、global memory throughput、L2 behavior、launch count、effective retained tokens 和 task score。

资源上几乎不需要训练；4090 单卡完全够做主实验。真正 GPU 成本通常是 benchmark evaluation，预计几十 GPU-hours 级别即可形成完整实验，而不是训练模型数百小时。

止损条件建议非常具体：如果 profiling 后发现整个 pruning pipeline 占 end-to-end latency **<3%**，或者 fused compaction 即使达到理论极限也只能改善总延迟 <5%，立即放弃。另一个止损条件是：hardware-friendly token rounding 导致任务指标相对原 pruning 方法掉 **>2～3 个百分点**，说明算法妥协过大。

投稿渠道和方向一类似，系统型 workshop/ICME/ICIP/ACM MM 类 venue 很合适。评分：**创新性 7.8、实现性 9.1、发表概率 8.2**。

### 四周执行计划

第一周复现 VisionZip/SparseVLM，重点不看 accuracy，先 Profile `scoring → topk → gather → LLM prefill`。交付物是一张 breakdown 图，回答 pruning overhead 到底在哪。

第二周写 Triton/TileLang compaction kernel，对 512～8192 tokens、hidden size 1024～4096 做 microbenchmark，并得到 Roofline/带宽分析。

第三周加入 bucketed/top-k approximation，接回 Qwen2.5-VL-3B，比较相同 retained-token ratio 下的 TTFT 和任务指标。

第四周完成两个模型、两个 GPU input regime、三四个 benchmark，并做 kernel ablation。

**24 小时快速实验：**只拿 VisionZip 或 FasterVLM 一套代码，用 `torch.profiler + Nsight Systems` 测 100 个不同分辨率输入，把 pruning 所有 `topk/gather/index` CUDA 时间加起来，再把这些操作替成一个简单 Triton compact kernel。如果 pruning-related kernels 本身占 TTFT 超过 **5～10%**，而融合能明显压缩，就继续；否则不要沉没成本。

**推荐优先级：S-。**

## 方向三：Qwen2.5-VL Dynamic-Resolution Vision Encoder 的 Fused Window-Attention Kernel

**一句话概述：把 FlashAttention/NATTEN 的 IO-aware tiled attention 方法迁移到 Qwen2.5-VL 特有的 dynamic resolution、window permutation 与 vision RoPE 执行链。**

Qwen2.5-VL 的 ViT 并非普通 ViT。官方技术报告说明它采用 native dynamic resolution 和 Window Attention，以降低高分辨率视觉输入的计算成本。citeturn221802academia7 Hugging Face 实现中可以看到 window index、vision position IDs、window sequence lengths 和 PatchMerger 等额外数据变换；其 Vision Transformer 还混合 window attention 与部分 full-attention blocks。citeturn221802search1

高水平方法可以直接继承 FlashAttention 和 NATTEN。FlashAttention/FA2 的关键是 IO-aware tiling 和 warp/threadblock work partition；NATTEN（CVPR 2023）则专门为局部视觉 attention 实现了 C++/CUDA kernels，并报告相对 Swin Window Attention 更快、更省内存。citeturn750035academia11turn750035academia12turn221802search6

关键链接：

| 类型 | 工作 |
|---|---|
| 高水平系统算法 | [FlashAttention](https://arxiv.org/abs/2205.14135) |
| 高水平系统算法 | [FlashAttention-2](https://arxiv.org/abs/2307.08691) |
| 高水平视觉 Kernel | [NATTEN / NAT, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Hassani_Neighborhood_Attention_Transformer_CVPR_2023_paper.html) |
| 承载模型 | [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923) |
| 官方实现 | [Qwen2.5-VL GitHub](https://github.com/QwenLM-corp/Qwen2.5-VL) |

最简单但还算像论文的方法是融合：

`window reorder → QKV/RoPE preparation → local attention → inverse reorder`

中的部分 memory-bound stage，避免多个 materialized intermediate tensors。更激进一点可以设计 **variable-window packed attention**，把不同 dynamic-resolution images 的 window 合并到一个 packed tensor 中执行。

创新边界一定要守住：Qwen 官方已经直接支持 FlashAttention-2。citeturn221802search2 AMD 也已经公开过 Qwen-VL production optimization，包括替换视觉 attention kernel 和做 kernel fusion。citeturn842345search5 因此，“给 Qwen2.5-VL 用 FlashAttention”完全不构成论文。你必须优化 **Qwen 特有的数据布局/Window/MRoPE/动态 shape**。

Baseline 是 Hugging Face SDPA、FlashAttention-2 和尽可能可用的 vLLM/TensorRT implementation。指标以 Vision Encoder latency、TTFT、HBM traffic、kernel launches 和端到端吞吐为主；算法无变化时无需大量 accuracy 实验，只需验证数值误差和几个 VQA benchmark。

4090 是很好的开发卡。该方向几乎没有训练成本，但 Kernel debugging 可能吃时间。

止损门槛：若 attention 已占 Vision Encoder 时间不到 30%，或者 FlashAttention-2 后 window/reorder overhead 总共 <5%，就不要继续。若 end-to-end TTFT 最终只能提升 3% 左右，也不值得作为主论文。

投稿可考虑 systems-for-ML workshop、ICME/ICIP/HPCC 类 venue。评分：**创新性 7.2、实现性 8.7、发表概率 7.5**。

**推荐优先级：A。**

## 方向四：Shape-Aware Mixed-Precision Quantization for VLM Vision Encoder

**一句话概述：把 SmoothQuant/AWQ/MBQ 的量化方法迁移到 dynamic-resolution Vision Encoder，并用真实 GPU latency 建立 layer/shape-aware bit-width 策略。**

SmoothQuant（ICML 2023）通过将 activation quantization 的困难迁移到权重，实现硬件友好的 W8A8 推理；AWQ（MLSys 2024 Best Paper）利用 activation statistics 保护少量 salient weights，并配合高效 low-bit kernel。citeturn381378search0turn381378search1turn381378search3

VLM 量化本身已经不新。MBQ（CVPR 2025）专门研究 modality-balanced VLM quantization，并实现 W3A16 GPU kernel；MASQuant 和 VLM-PTQ 又在 CVPR 2026 进一步推进 multimodal quantization。citeturn966902search1turn966902search0turn966902search6 因此纯粹“对 Qwen2.5-VL 做 AWQ”基本已经没有论文空间。

但可以换成一个更系统的研究问题：

> **动态图像分辨率改变 ViT GEMM shape 和 attention/MLP latency，那么量化策略是否也应该随 shape 与 layer 类型变化？**

例如 full-attention layer 保 BF16，window-attention/MLP 用 INT8；或者 small-token regime 用 BF16，因为 quant/dequant overhead 大于 GEMM saving，而 large-token regime 切 INT8。算法目标不是最小 quantization error，而是：

\[
\min \operatorname{Latency}(b_l,N)
\quad \text{s.t.}\quad
\Delta Accuracy < \epsilon .
\]

关键链接：

| 类型 | 工作 |
|---|---|
| 高水平基础 | [SmoothQuant, ICML 2023](https://proceedings.mlr.press/v202/xiao23c.html) |
| 高水平基础 | [AWQ, MLSys 2024](https://proceedings.mlsys.org/paper_files/paper/2024/hash/42a452cbafa9dd64e9ba4aa95cc1ef21-Abstract-Conference.html) |
| VLM SoTA 参考 | [MBQ, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Li_MBQ_Modality-Balanced_Quantization_for_Large_Vision-Language_Models_CVPR_2025_paper.html) |
| 最新查重风险 | [MASQuant, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Hu_MASQuant_Modality-Aware_Smoothing_Quantization_for_Multimodal_Large_Language_Models_CVPR_2026_paper.html) |
| 代码 | [AWQ GitHub](https://github.com/mit-han-lab/llm-awq) |

具体实现可以先只量化 Vision Tower，不碰 LLM，这样工作量非常可控。用 TensorRT/CUTLASS/Triton INT8 GEMM 或已有 INT8 backend，外加一个 shape→precision lookup table。

但这一方向的最大风险也是最明确的：**赛道很挤**。甚至 2026 年已经出现专门研究 VLM quantization best practices 的工作。citeturn966902academia7 所以一定不能把量化算法作为主创新，而应该强调 **runtime shape awareness + real hardware latency optimization**。

数据集用 TextVQA、DocVQA、AI2D，模型 Qwen2.5-VL-3B/7B。指标：Accuracy、Vision latency、TTFT、Peak Memory、model weight memory、Tensor Core utilization。

无需训练；校准数据几百到几千张足够。资源成本低。

止损条件：如果 INT8 Vision Tower 在 RTX 4090 上相对 BF16 提升不到 10%，或者 quant/dequant overhead 吃掉全部收益，应直接停止；4090 的 BF16/FP16 Tensor Core 本身已经很强，因此这不是理论上必然获益的方向。

评分：**创新性 6.8、实现性 8.2、发表概率 7.0**。

**推荐优先级：B+。**

## 方向五：消费级单 GPU 上的 Vision Encode–LLM Decode 异构并发调度

**一句话概述：继承 SpaceServe/TriInfer 的“不同 inference stage 使用不同 GPU 资源”思想，但缩小到单 RTX 4090，用 CUDA stream 与 profiling-driven admission control 做轻量 VLM serving。**

这是五个里面最“系统论文”的方向，但也是开发工作量最大的。

SpaceServe（NeurIPS 2025）指出 Multimodal Encoder 通常更偏 compute-intensive，而 autoregressive decoder 更偏 memory-bound，并通过 GPU spatial multiplexing 让 encoder 和 decoder 并行使用 GPU 资源。citeturn345732search0turn345732search7 TriInfer（MLSys 2026）则进一步将 MLLM inference 拆成 Encode、Prefill、Decode 三阶段并做 stage-level scheduling。citeturn345732search1

这些论文多数面向服务器级 GPU 和高并发 serving。可以将思想降维到：

> **一张 RTX 4090 上，同时处理请求 A 的 decode 与请求 B 的 Vision Encode。**

关键链接：

| 类型 | 工作 |
|---|---|
| 高水平系统论文 | [SpaceServe, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/720e7ebc49c84252abc0754dddf80976-Abstract-Conference.html) |
| 高水平系统论文 | [TriInfer, MLSys 2026](https://proceedings.mlsys.org/paper_files/paper/2026/hash/f068c65585985c25c17f221390774ec7-Abstract-Conference.html) |
| 现有系统 | [TensorRT-LLM multimodal support](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/models/supported-models.md) |
| 承载应用 | [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) |

最简单的实现是两个 CUDA streams：main stream 执行 decoder，请求队列中下一个样本的 vision encoder 放 side stream。根据 Nsight profiling 建立简单 admission condition，例如 decoder kernel 处于 bandwidth-bound 时才允许 encoder compute kernel overlap。

理论依据有现实支持：TensorRT-LLM 目前已经提供 multimodal encoder side-stream prefetch，可让 pending request 的 encoder work 与 main stream overlap。citeturn345732search2 这也意味着：**单纯做 side stream 已经没有创新性。** 论文必须进一步做 Qwen dynamic-resolution aware scheduling，例如根据 vision token 数预测 interference，并动态决定 `overlap / serialize`。

SpaceServe 已做复杂 SM partition，因此你不要尝试复现整个 SpaceServe。你的版本应该极度缩小：**消费卡、单 GPU、2～8 并发、无需修改 GPU runtime**。

Baseline 用串行 HF/vLLM、naive two-stream、你的 predictor-aware scheduler。测试真实或合成 multimodal request traces。指标是 request throughput、mean/P95 TTFT、TPOT、GPU utilization、SM occupancy、HBM bandwidth 和 fairness。

资源上仍然单 4090 可做，但工程时间预计是前四个方向的 1.5～2 倍，主要花在 runtime integration 和正确性。

止损门槛：如果两个 stream 并发后单请求 decode TPOT 恶化超过 15%，且总 throughput 提升不到 15%，就放弃。另一个重大风险是 4090 上 concurrent kernels 的资源争抢过强，无法获得稳定 overlap。

评分：**创新性 7.1、实现性 6.2、发表概率 6.5**。

**推荐优先级：B。**

## 最终推荐与决策建议

如果目标真的是“**尽快做出一篇真实、有实验、有一点系统创新的小论文**”，我建议你不要同时推进五条线。

**第一选择是方向一：Pruning-Compatible CUDA Graph。** 它目前有一个非常少见的优势：**官方框架直接留下了一句几乎等于 research problem statement 的限制——video pruning 会使 encoder CUDA graph 失效。** citeturn103209search6turn323444search2 你可以非常自然地写出论文故事：

> Dynamic video token pruning reduces computation, while CUDA Graph eliminates launch overhead. Existing systems cannot use them simultaneously because pruning produces input-dependent shapes. We introduce graph-compatible visual sparsification…

这个问题足够小，4 周能判断成败；又不是单纯改模型；而且和 CUDA、Kernel、Runtime、Profiling 全部有关。

**第二选择是方向二：GPU-aware Visual Token Pruning。** 它更稳，因为就算最终算法创新很小，你仍然可以得到一套完整的 Kernel optimization + profiling + VLM benchmark 工作。但它的缺点是 pruning 文献已经非常密集，因此论文 framing 必须避开“新的 pruning algorithm”，而强调 **real-GPU efficiency and hardware-aware compaction**。SparseVLM 自己给出的 FLOPs 与 CUDA latency 差异就是很好的研究动机。citeturn103209search5

我会把实际决策做成一个非常简单的周末实验：

1. 在 RTX 4090 上跑 Qwen2.5/Qwen3-VL，Nsight Systems 拆 TTFT。
2. 测 `no prune / prune / CUDA Graph / prune + 人工 bucket + CUDA Graph`。
3. 同时测 pruning 内部 `topk + gather + compact` 占多少时间。
4. 如果 **bucket Graph 提升明显**，直接做方向一。
5. 如果 Graph 收益弱但 pruning data-movement 很重，转方向二。
6. 如果两者都弱，再 Profile Vision Encoder 的 window reorder/attention；如果它显著占时，再转方向三。

这样最多用一个周末，你就能在前三个方向之间作出**基于真实 4090 Profiling 的选择，而不是继续纸面选题**。

从“毕业成功率 × 技术含量 × 和实习协同程度”看，我给出的最终优先级是：

**方向一 > 方向二 > 方向三 > 方向四 > 方向五。**

其中，**方向一最像一篇小而完整的 AI Infra × CV 论文；方向二最稳；方向三最适合纯 Kernel 技能积累；方向四容易做但查重压力最大；方向五最像系统研究，但不适合作为你现在的第一篇论文。**