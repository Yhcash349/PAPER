# 小论文研究方向决议

**确定 Project 1 的方向为《面向视频问答的视觉 token 剪枝后处理优化》**。在单张 24 GB 显卡上运行 Qwen3-VL-2B-Instruct，沿用 EVS 的选择结果，固定同一段视频和全部保留的视觉信息，检验改变特征和位置的整理方式能否让用户更早收到第一个答案 token。主指标是热态首 token 延迟（TTFT）。项目可以开工，是否具备足够的论文贡献，由下述两次实测决定。

这条线把视频问答、CUDA 调用分析和逐项正确性验证放在同一个实验中。首轮用公开权重和视频即可，无需训练或等待巡检小车。当前已完成文献与源码核查、固定长度的 CPU 验算和实验设计。立项时 `project1` 只有空的 `docs/` 目录，尚无本项目的 GPU 基线、优化原型或加速结果。[研究约束](prompt.md) · [开发者背景说明](../../01_Baseline/LITTLE/project1/docs/LEARN.md)

## 四份意见如何影响决议

| 讨论稿 | 采纳的判断 | 对立项的具体影响 |
|---|---|---|
| [CC.md](discuss/CC.md) | 将剪枝后处理列为首选，把“只恢复 encoder graph”设为必须比较的实现。动态分辨率 ViT 排第二，帧间复用留给后续 | 采用这个顺序。首轮只开发一个方向。切换 ViT 可沿用测量工具，但要换模型、输入和质量任务 |
| [GPT.md](discuss/GPT.md) | 将视觉 token 压缩、CUDA Graph 和端到端延迟联系起来，列出了窗口注意力、量化和服务调度等替代题 | 将前两题合并。固定网格和剪枝率时，EVS 的总保留数已知，故不以“给未知总长度分桶”、改打分函数或近似 top-k 立题。稿中的发表评分没有实测或录用统计支撑 |
| [GEM.md](discuss/GEM.md) | 先找瓶颈，再写算子，同时验视觉质量、算子耗时和完整请求延迟 | 采用这套顺序。其 20% 至 30% 模块占比门槛换成“能从用户等待中真正去掉多少毫秒”。模块总耗时可能包含重叠执行和无法省掉的计算 |
| [CODEX.md](discuss/CODEX.md) | 固定源码版本，区分总长度和逐帧分配，给出了 A/B/C/D 对照、位置错误用例与实卡依据 | 沿用四组，额外加入定长索引的纯库实现。自写 kernel 的价值要与现成算子在同一条视频请求上对比 |

## 选题的技术边界

Qwen3-VL 先编码视频，EVS 再挑视觉特征。给定时间网格数 `T`、每格空间合并后的视觉 token 数 `P` 和剪枝率 `q`，总保留数为 `max(P, floor(T × P × (1 − q)))`。哪些行被选中、各时间格分到几行仍由画面决定。固定版本的 vLLM 用布尔掩码取特征，再把 GPU 上的逐格计数用 `.tolist()` 读回 Python，与各格时间戳及视觉边界混排。编码器的图执行路径会绕过这段后处理，所以该版本开启剪枝时关闭 encoder graph。**源码证明存在 CPU 等待的依赖，等待是否值得优化要看时间线。** [EVS 选择逻辑](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/multimodal/video_prune/evs.py#L75) · [图路径的关闭条件](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2021) · [计数回读与位置整理](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2252)

**拟验证的贡献**是把已知的时间标记模板与内容决定的逐格计数分开处理。在输入准备阶段取得每格的时间戳 token，在 GPU 上由保留索引计算各格的输出起点，把特征及其原始位置写到语言模型需要的行。这样有机会减少一次“GPU 算计数 → CPU 排布局 → GPU 读取布局”的往返。首版允许后处理在图外运行。11 月上游已经合入图缓冲共享和整批 replay，开放的图像 PR 也已覆盖一部分兼容性工作。NVIDIA EVS++ 已有片段级打包和绝对时间戳，部分内部操作仅发布预编译模块。论文应清楚限定比较的版本与语义，不能仅凭某个上游开关推断学术新颖性。[缓冲共享](https://github.com/vllm-project/vllm/pull/65084) · [整批 replay](https://github.com/vllm-project/vllm/pull/65227) · [图像路径 PR](https://github.com/vllm-project/vllm/pull/63954) · [NVIDIA EVS++](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization/blob/81f34b9b60196836f46b818ff408bd39490c6469/docs/real-time-vlm.mdx#L1735)

## 用一次租卡和一个原型决定是否成文

**第一次只做 A、B 和时间线，建议预算 4–8 GPU 小时。** 用单张 RTX 4090，冻结 vLLM 提交 `2986b5c`、模型权重版本、BF16、并发 1、采样帧、提示和缓存状态。先用公开 PR 的规模冒烟测试，再固定约 30 段 Video-MME 短视频，用两个常见输入网格测热态。PR 作者曾在单 4090 上以 16 帧、256×256 的合成视频、0.75 剪枝率完成生成，可作为起步配置。只有 3090 时可从同一小输入开始，重新测显存与耗时。第二张卡只需在有结果后做复验。[单卡运行记录](https://github.com/vllm-project/vllm/pull/63291) · [公开模型](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [Video-MME](https://github.com/MME-Benchmarks/Video-MME)

| 组别 | 固定的比较方式 | 能回答什么 |
|---|---|---|
| A · 完整视觉输入 | 无剪枝，视觉编码分别用 eager 和 graph | 原模型答题质量，以及单独使用编码器图能省多少时间 |
| B · 现有剪枝路径 | EVS、eager 编码、原样后处理 | 当前请求花在哪里，剪枝自身带来多少质量变化 |
| C · 最简单的兼容实现 | 同一 EVS，仅视觉编码进图，在图外调用原后处理 | B 到 C 给出“恢复图执行”的独立收益。C 需接入原型 |
| D · 设备端布局 | C 的编码器与选择规则，改为设备端整理索引、时间标记和位置 | C 到 D 给出后处理的净收益。另跑 eager 加同一后处理，检验收益对 graph 的依赖 |

**第一次决策看上限。** 用无 profiler 的客户端时钟计 TTFT，用 Nsight Systems 看哪些 CPU 等待确实挡住了首 token。保持 decoder 配置一致，隔离冷启动、视频解码和缓存命中。A 组的编码器节省量只用于估算 C 的时间，之后以真实 C 为准。若两档网格中可消除的关键路径都不足 TTFT 的约 5%，在这里止损。如果估计误差跨过门槛，先复测或实现最小 C，不值得据此直接开发 D。

**第二次决策看净收益与正确性。** 在 C 上先用现成算子排序 EVS 已选的 `K` 个原始索引，再 `index_select`，其余后处理原样保留。这能排除仅替换布尔索引就足够快的情况。对同一份视觉特征逐项核对保留顺序、整数位置、时间标记和后续文本位置，再检查真实问答。正确性修复应共用于各组，另测空时间格、同分输入、较大坐标和缓存命中。正式报告按视频配对计算延迟改善的 95% 置信区间，并列 P50/P95、峰值显存、Video-MME 及 MVBench 质量。建议仅当两档代表网格上 D 比 C 的热态 TTFT 中位数下降约 5% 或更多、改善区间排除零、P95 无明显退化，并且相对纯库对照仍有可解释的增益、视觉结果通过核对时，才投入完整论文。5% 是本项目的投入标准。[位置精度问题](https://github.com/vllm-project/vllm/pull/68335) · [缓存命中位置问题](https://github.com/vllm-project/vllm/pull/68270) · [MVBench](https://huggingface.co/datasets/OpenGVLab/MVBench)

## 如果上限太低，转到哪里

唯一的近期备选是 **Qwen2.5-VL-3B 动态分辨率视觉编码器的布局开销**。固定视觉 token 数，比较方图与长图，单独测窗口元数据、进入 block 前的重排和 merger 后的逆排，再看 DocVQA 质量与 TTFT。核查版本跨层沿用窗口顺序，按“每层重排”计算会高估收益。只有该模型自己的时间线给出足够开销才写 kernel。帧间复用留作大论文扩展，CVPR 2026 的 STC-Cacher 已实现静态 token 复用和动态 token 重算。未来若有巡检视频，应检验移动相机、细小短时目标能否保留。[Qwen2.5-VL 视觉前向](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen2_5_vl.py#L1078) · [STC 论文与代码](https://github.com/lern-to-write/STC)

量化要额外证明整数后端和跨分辨率质量，单卡并发要有两个以上独立请求才有重叠机会，VLA 实时控制还要联调仿真或真机。这些任务都比当前视频问答多引入一组验证条件。GEM 提出的通用算子开发可作为找到热点后的手段，不单独立题。[视觉编码器量化 RegCache](https://arxiv.org/abs/2510.04547) · [TensorRT-LLM 单卡预取配置](https://nvidia.github.io/TensorRT-LLM/1.4.0rc4/llm-api/reference/MultimodalConfig.html)

按 2026-11-19 的正式 CFP，从零启动宜以 **ICIP 2027** 倒排，2027-03-31 截稿、08-06 通知，篇幅为最多 **5 页技术正文加 1 页仅参考文献**，纠正 CC 的“4+1”。如果个人毕业材料早于 8 月，这个录用窗口就赶不上。ICME 2027 于 2026-12-30 截稿、2027-03-24 通知，仅在 12 月上旬已有完整结果时考虑。最终以本人年级、学位类型、导师认可和所需录用或注册凭证为准。[ICIP 官方 CFP](https://2027.ieeeicip.org/call-for-papers/) · [ICME 官方日程](https://2027.ieeeicme.org/about/important-dates) · [学院按届别发布的要求示例](https://sais.sjtu.edu.cn/yjs_xgzc/1357.html)

## 大论文扩展：在一种国产 GPU 上验证同一套后处理（2026-11-23）

建议纳入大论文规划，小论文仍按前述单卡实验独立推进。第二章实验可追问：消除逐帧计数的主机往返，在不同后端上都有效吗？剩下的耗时主要由索引访存、额外的中间张量，还是算子提交决定？这里的“整套迁移”指同一条视频问答路径能完成输入、剪枝、特征与位置整理并产生答案；模型和 EVS 使用已有实现，自研范围集中在剪枝后处理。若只能回放后处理输入，则成果只称模块适配。

先实现可读的 PyTorch 参考版，固定真实请求导出的特征、保留索引、时间戳和位置，留下两端可复用的正确性样例（含某一时间格没有保留行）。再实现不把计数读回 Python 的纯库版本；只有时间线仍显示可消除的开销时，才选一处尝试 TileLang，例如把特征和位置按相同索引写入最终布局。厂商后端若不支持所需操作，可保留纯库版，或用厂商原生算子对照。TileLang 是实现选择，不是立项前提。[固定版本的 vLLM 参考实现](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py) · [TileLang 后端表](https://github.com/tile-ai/tilelang#supported-backends) · [沐曦后端安装与验证](https://github.com/tile-ai/tilelang-metax/blob/dev/docs/get_started/Installation_maca.md)

两种硬件分别测参考版、纯库优化版和热点算子版；完整请求还需与各自可用的成熟实现比较，NVIDIA 保留前述 C 组。固定输入、精度、剪枝率、并发、预热与计时边界，记录卡型和软件版本。后处理单测先逐项核对输出，报告耗时；整机跑通后另报热态 TTFT 的 P50/P95 与问答质量。国产优化版与 4090 参考版直接比较可回答特定部署问题；它不能取代同卡消融或双方优化版之间的比较。若只降低局部耗时，报告局部收益和端到端瓶颈，不外推整机表现。

启动条件：确认具体卡型、可用的 PyTorch/编译器版本、稳定实卡机时及可公开范围。先让目标卡用参考实现答完一段公开视频，再投入后端调优。若只有模拟器，可先做正确性验证；若没有稳定实卡或可报告的性能数据，这一章保留为备选，不拖延小论文。当前没有本项目的跨卡性能结果。
