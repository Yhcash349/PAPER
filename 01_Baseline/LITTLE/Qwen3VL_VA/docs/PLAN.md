# Qwen3-VL 视频问答视觉 Token 剪枝后处理优化：实验与执行计划（小论文阶段）

> **目标读者**：后续接手本项目的 AI Coding Agent 与项目研究者。  
> **上游决议依据**：[FINAL.md](../../../../00_Research/LITTLE/FINAL.md) · [prompt.md](../../../../00_Research/LITTLE/prompt.md) · [CODEX.md](../../../../00_Research/LITTLE/discuss/CODEX.md) · [CC.md](../../../../00_Research/LITTLE/discuss/CC.md)  
> **工作目录**：`/home/yhc23/PROJECT/PAPER/01_Baseline/LITTLE/Qwen3VL_VA`  
> **当前阶段**：**仅限硕士小论文阶段**（以 IEEE ICIP 2027「5 页正文 + 1 页参考文献」体量与严谨度为标准；国产 GPU 迁移与视频帧间特征复用属大论文后续规划，**本阶段严禁铺开**，仅保持代码模块边界清晰）。

---

**2026-11-30 审阅：有条件启动，先做低成本证伪。** [同行工作、工作量及成文条件](REVIEW_2026-11-30.md) · [每次操作前必读的项目约束](../../AGENTS.md) · [开发者教材](LEARN.md)。本页是执行方案，目录和指标都是待交付项。

## 一、核心目标与 AI Agent 执行铁律

### 1. 一句话任务定义
在单张 24 GB Ada Lovelace 架构 GPU（`sm_89`）上运行 `Qwen/Qwen3-VL-2B-Instruct`（BF16，并发=1），冻结 `vLLM` 提交 `2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448`（简称 `2986b5c`）与 EVS 剪枝选择规则。在**同一段视频、保留的视觉特征集合与顺序完全不变**的前提下，将剪枝后处理中的「逐时间格计数 `.tolist()` 回读 CPU + Python 侧时间戳/边界交错排布 + 位置编码裁剪」改造为**消除这一处计数回读的设备端布局构造**，同时恢复视觉编码器的 **CUDA Graph** 执行，验证能否显著降低视频问答的**热态首 Token 延迟（Hot TTFT）**。

### 2. AI Agent 七条执行铁律（必读红线）
1. **严格冻结基线版本**：所有代码修改、补丁和性能对比必须基于 `vLLM` commit `2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448`，模型权重固定 `Qwen/Qwen3-VL-2B-Instruct` 同一 revision SHA，严禁混用不同时期的上游分支做对比。
2. **计时与 Profiling 严格物理隔离**：客户端墙钟 TTFT / CUDA Event 分段计时必须在**完全关闭 `nsys` / `ncu` / PyTorch Profiler** 的热态下采集；`nsys` 仅用于提取时间线、定位 CPU-GPU 同步阻塞点与关键路径。
3. **关键路径原则（禁止伪算账）**：评估优化空间时，只计算**挡在首 Token 发出关键路径上、未被异步重叠掩盖的可消除时间**，严禁把多个并行/重叠 Kernel 的耗时简单相加当作预期 TTFT 收益。
4. **正确性 Golden 对拍先行**：任何原型（C / C+ / D）接入端到端计时前，必须先通过固定输入张量的逐项数值与整数位置对拍（含空时间格 `count=0`、同分平局、`pos > 256` 精度、尾随文本位置）。
5. **先纯库对照，后自写 Kernel**：先做仅替换特征索引、仍回读计数的 `C+`；过 Gate 1 再做消除目标计数回读的 `D-torch`。仅当 `nsys` 时间线证明纯库设备端实现仍存在可观的 Kernel Launch 碎片或多余显存读写时，才用 Triton / TileLang 编写融合写出 Kernel（`D-fused`），绝不为了写 Kernel 而写 Kernel。
6. **Colab 计算单元防泄漏**：阶段一使用 `google-colab-cli` 调用 L4 时，每次实验结束或遇到长时阻塞前，必须先将结果同步至挂载的 Google Drive 或下载回本地 `results/`，随后立即执行 `colab stop` 并用 `colab sessions` 确认远端实例已销毁。
7. **尊重止损门禁（Gate 1 / Gate 2）**：若实测数据触发本文档第六节的止损条件，AI Agent 不得强行调参粉饰或盲目扩写 Kernel，必须立即整理可复现证据向用户汇报，并按第八节备选协议等待切换指令。

---

## 二、技术问题边界与设备端优化原理

### 1. 核查固定的源码坐标与上游背景

| 模块 / 问题 | 具体位置与核查结论 | 对本实验的约束 |
|---|---|---|
| **EVS 保留总数与选择** | [`vllm/multimodal/video_prune/evs.py#L16-L85`](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/multimodal/video_prune/evs.py#L16) | 给定时间格数 $T$、每格合并后空间 token 数 $P$、剪枝率 $q$，总保留数 $K = \max(P, \lfloor T \cdot P \cdot (1-q) \rfloor)$ **在编码前即静态已知**；首格全留，其余按相邻时间格余弦相异度选出后写成布尔掩码 `retention_mask` |
| **VidCom² 选择规则（通用性对照）** | [`vllm/multimodal/video_prune/vidcom2.py#L19`](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/multimodal/video_prune/vidcom2.py#L19) | 总保留数 $K = \max(T, \min(T \cdot P, \lfloor T \cdot P \cdot (1-q) \rfloor))$，逐格分配规律与 EVS 不同；仅在主线 EVS 跑通后用于验证后处理机制通用性 |
| **Encoder CUDA Graph 关闭逻辑** | [`vllm/model_executor/models/qwen3_vl.py#L2021`](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2021) | 开启视频剪枝时 Qwen3-VL 禁用 encoder graph，原因是图路径会绕过 eager 路径中的位置元数据与视频剪枝后处理 |
| **CPU 同步与后处理瓶颈点** | [`qwen3_vl.py#L1648`](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L1648) · [`#L2206-L2415`](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen3_vl.py#L2206) | ① 用布尔掩码 `emb[retention_mask]` 收集特征（含 DeepStack 多层特征）；② 对逐格保留计数调用 `.tolist()` 触发 **GPU→CPU 同步等待**；③ Python 排布各格时间戳与 `<\|vision_start\|>`/`<\|vision_end\|>` 标记再传回 GPU；④ 构造未剪枝全量 mRoPE 位置再裁剪 |
| **已知上游近期变动** | 图缓冲共享 [`#65084`](https://github.com/vllm-project/vllm/pull/65084)、整批 replay [`#65227`](https://github.com/vllm-project/vllm/pull/65227)、图像剪枝图兼容 [`#63954`](https://github.com/vllm-project/vllm/pull/63954)、预算修正与单卡 4090 记录 [`#63291`](https://github.com/vllm-project/vllm/pull/63291) | 分桶共享 buffer 已在上游合入，**禁止将「按未知总长度分桶 padding」作为创新点**；论文贡献必须锚定在「固定语义下的设备端无同步布局与图兼容执行」 |
| **上游位置问题记录** | BF16 位置编码大整数（`>256`）舍入 [`#68335`](https://github.com/vllm-project/vllm/pull/68335)；剪枝视频后的文本位置（包括缓存命中路径） [`#68270`](https://github.com/vllm-project/vllm/pull/68270) | 主实验统一**关闭 Prefix Cache**，以整数参考实现核对 3D mRoPE 位置与尾随文本位置；`#68270` 已于 11-20 合并但冻结版不自动包含，`#68335` 此次核查仍开放；若打正确性补丁，**A/B/C/C+/D 各组必须共用同一修复**；另设独立用例单测缓存命中 |
| **工业近邻边界** | [NVIDIA EVS++](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization/blob/81f34b9b60196836f46b818ff408bd39490c6469/docs/real-time-vlm.mdx#L1735) | 部分底层为预编译 Cython 模块，公开接口无法确认内部同步细节；论文中如实说明比较边界，仅对已核查的开源实现主张加速收益 |

### 2. 拟实现的设备端无同步布局机制（Group D 核心设计）

在 Qwen3-VL 视频序列中，即便某一时间格 $t \in \{0, \dots, T-1\}$ 的保留视觉行数为 $c_t = 0$，模型仍会为该时间格输出固定的前置标记（时间戳文本 token + `<|vision_start|>`，记长度为 $L_{\text{pre}, t}$）和后置标记（`<|vision_end|>`，记长度为 $L_{\text{post}, t}$）。令 $L_{\text{meta}, t} = L_{\text{pre}, t} + L_{\text{post}, t}$：

1. **输入准备阶段（CPU 侧，无同步）**：
   - 视频抽帧确定后，$(T, P, q)$、保留视觉总数 $K$、各格元数据 token ID 及其前缀和 $\text{prefix\_meta}[t] = \sum_{j=0}^{t-1} L_{\text{meta}, j}$ 均完全确定。
   - 单个视频替换段的总长度（不含系统提示、问题或其他媒体）静态固定为：
     $$L_{\text{total}} = K + \sum_{t=0}^{T-1} L_{\text{meta}, t}$$
   - 可预先准备好全部元数据 token（在请求计时范围内，或各组共用并披露缓存命中；也可直接在 GPU 上一次性查词表 embedding）。

2. **设备端执行阶段（GPU 侧，零 `.tolist()` 往返）**：
   - **Step 1（Encoder CUDA Graph 内）**：视觉编码器在固定预算图内完成前向，输出完整视觉特征 `visual_embeds` $[T \cdot P, D]$（及 `deepstack_visual_embeds`）。
   - **Step 2（选择与升序索引）**：复用 EVS 打分选出 $K$ 个保留位置，在 GPU 上按原始行号升序排列得到 $r_0 < r_1 < \dots < r_{K-1} \in [0, T \cdot P)$。
   - **Step 3（闭式目标槽位计算）**：对第 $k \in [0, K)$ 个保留视觉行，其所属时间格为 $t_k = \lfloor r_k / P \rfloor$，格内空间序号为 $p_k = r_k \bmod P$。由于 $r_k$ 严格升序，排在它前面的保留视觉行恰好有 $k$ 个，因此它在长度 $L_{\text{total}}$ 的最终交错缓冲区中的写入位置可直接由闭式公式算出（天然兼容 $c_t = 0$ 的空时间格）：
     $$\text{dst\_vis}[k] = k + \text{prefix\_meta}[t_k] + L_{\text{pre}, t_k}$$
   - **Step 4（元数据槽位与整数 mRoPE 位置写入）**：
     - 对 $t_k$ 做长度为 $T$（通常 $T \le 64$）的设备端计数与前缀和 $\text{prefix\_vis}[t] = \sum_{j=0}^{t-1} c_j$，则时间格 $t$ 的前置标记起点为 $\text{prefix\_vis}[t] + \text{prefix\_meta}[t]$，后置标记起点为 $\text{prefix\_vis}[t+1] + \text{prefix\_meta}[t] + L_{\text{pre}, t}$。
     - 槽位只回答“写到第几行”，不等于 mRoPE 坐标。先复刻未剪枝序列的整数位置模板（含时间标记/边界）；按同一索引选择原视觉坐标，保留非视觉行的原坐标，并产生两列标志。以参考模板作为首版；直接生成位置的闭式式子要另作等价证明。跨 runner 打包/解包后再次核对整数、尾随文本及位置 delta。仅在写出前使用整数，不能解决后续与 BF16 特征拼接时的舍入。
     - 若启用 DeepStack，使用同一套 $(r_k, \text{dst\_vis}[k])$ 对齐所有附加视觉层特征。

> **返回契约**：冻结版返回逐视频的张量 tuple；每项末五列含三轴位置与两个标志，由后续 runner 取回。上面的总长度是单个视频替换段，processor 的占位分配不是 EVS 的真实逐格计数。以源码和实际 runner 路径验证。

> **实现注意**：在动手修改 `vllm` 前（见 M0 阶段），Agent 必须先核查 `qwen3_vl.py` 在 `2986b5c` 提交中 `embed_multimodal` / `get_input_embeddings` / `get_mrope_input_positions` 的精确接口契约（即模型向 runner 返回的是分段多模态张量列表还是合并后的连续张量），确保设备端构造的数据结构与 vLLM V1 runner 的多模态合并协议零拷贝或最小改动对接。

---

## 三、实验对照矩阵（A / B / C / C+ / D）

为严防「把恢复 CUDA Graph 的框架收益冒充新方法收益」以及「用低效布尔掩码衬托自定义算子」，所有实验严格执行以下对照设计：

| 组别代号 | 视觉剪枝 | 视觉编码执行 | 后处理与位置构造实现 | 核心科学问题 / 消融作用 |
|---|---|---|---|---|
| **A-eager** | 无剪枝 ($q=0$) | Eager | 上游原始无剪枝路径 | 完整视觉输入下的问答质量基准与 Eager 延迟基线 |
| **A-graph** | 无剪枝 ($q=0$) | **CUDA Graph** | 上游原始无剪枝路径 | 单独测量当前硬件与软件栈下 Encoder CUDA Graph 的原生收益 |
| **B（现状基线）** | EVS ($q=0.75$) | Eager | 上游原样（布尔掩码 + `.tolist()` + Python 混排） | 当前开源框架用户在开启剪枝时的真实 TTFT、时间线瓶颈与剪枝自身的质量变化 |
| **C（最小兼容基线）** | EVS ($q=0.75$) | **CUDA Graph** | 图外调用**上游原样后处理** | `B → C` 剥离「仅恢复 Encoder CUDA Graph」的独立收益；**C 是衡量新方法净收益的强基线** |
| **C+（纯库索引对照）** | EVS ($q=0.75$) | **CUDA Graph** | 将布尔掩码替换为 `sort(topk_idx)` + `index_select`，其余 `.tolist()` 与时间戳构造原样保留 | `C → C+` 检验是否仅消除布尔掩码（`nonzero` 隐式同步/慢索引）就已拿走绝大部分收益 |
| **D-graph（拟议完整版）** | EVS ($q=0.75$) | **CUDA Graph** | 设备端无 `.tolist()` 布局构造（先做 `D-torch` 纯库版；有热点再增补 `D-fused` Triton/TileLang 版） | `C → D-graph` 与 `C+ → D-graph` 给出**设备端无同步布局的真实净收益**（决定论文能否成立的核心指标） |
| **D-eager（解耦消融）** | EVS ($q=0.75$) | Eager | 与 `D-graph` 相同的设备端无同步布局构造 | `B → D-eager` 检验设备端后处理优化在不开启 CUDA Graph 时是否依然独立有效 |
| **D-VidCom²（可选扩展）** | VidCom² | **CUDA Graph** | 将同一设备端布局模块复用于 VidCom² 选择结果 | 仅在 `D-graph` 跨过 Gate 2 后补做，证明后处理优化不绑定单一打分规则 |

*注：剪枝率起步固定 $q = 0.75$，主实验跑通后补充 $q \in \{0.50, 0.75, 0.85\}$ 敏感性曲线。*

---

## 四、单卡策略与环境

首选 L4 额度做兼容性冒烟，4090 做正式决策。二者同为 Ada、计算能力 8.9；驱动、算子选择、可用显存、宿主 CPU 与实际时延仍需分别记录。不按带宽比折算 TTFT，也不保证同数值行为、调试时间或某种卡型可分配。只有 3090 时可在该卡独立重走两档实验，注明 Ampere、单列结果，不当作 4090 实测。单卡并发 1，无需训练。
  
启动前查 [Google 官方 CLI](https://github.com/googlecolab/google-colab-cli) 和本机 `colab version`、各命令 `--help`；`colab auth` 是 VM 内 GCP 服务授权，不是检查本机登录的必要命令。记录环境、权重和 tokenizer SHA、vLLM 补丁、PyTorch/Transformers/CUDA/驱动、attention 后端、runner 版本、GPU 及宿主。预编译 wheel 要与提交及 ABI 相容，运行时核对实际 import 的文件。本项目的脚本和目录在 M0 前只是计划；不提前启动实例。获取已授权资源后先探型号/显存，做一次 NVTX + CUDA trace 冒烟，权限不足记录缺失项，不把空 trace 当作没有同步。每次会话打包回收结果，确认能打开后停止本项目的命名会话，用 `colab sessions` 核对。L4 缺额时可直接用已获得的目标卡做最小冒烟。

操作速查（供要开实卡的 M1 使用，本轮审阅不执行）：`colab new -s qwen3vl-l4 --gpu L4` 请求实例，`colab status -s qwen3vl-l4` 查实际分配；`colab drivemount -s qwen3vl-l4` 挂载持久目录。用 `colab upload` / `download` 的本机帮助确认源、目标及会话，保存环境锁和 trace。用 `colab stop -s qwen3vl-l4` 释放后再列会话。通过一条真实请求验证 `nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none` 是否覆盖执行 GPU 的 worker；记录进程/stream ID，勿误采到只有客户端的时间线。

## 五、工程目录结构规范

后续所有开发、补丁、测试与实验产物统一存放在 `/home/yhc23/PROJECT/PAPER/01_Baseline/LITTLE/Qwen3VL_VA` 下，严格遵循以下目录约定：

```text
/home/yhc23/PROJECT/PAPER/01_Baseline/LITTLE/Qwen3VL_VA/
├── docs/
│   ├── PLAN.md                  # 执行计划
│   ├── LEARN.md                 # 从输入张量到首 token 的教材
│   ├── REVIEW_2026-11-30.md      # 近期论文、开源实现与投入审阅
│   ├── CODE_AUDIT.md            # M0 产出的 vLLM 2986b5c 关键函数与张量契约审计笔记
│   └── EXPERIMENT_LOG.md        # 每次实卡运行的版本、配置、门禁结论与异常记录
├── configs/
│   ├── env_lock.yaml            # 冻结的 vLLM commit、模型 revision、PyTorch/CUDA/Triton 版本
│   ├── grids.yaml               # 固定的输入网格档位（Smoke 档、Grid-S、Grid-M/L）与剪枝率配置
│   └── video_mme_subset30.json  # 预实验固定的 30 段 Video-MME 视频 ID、帧采样索引、镜头运动标签与 Prompt
├── patches/
│   ├── group_c_enc_graph.patch  # 组 C：仅接通剪枝配置下的 Encoder CUDA Graph，图外保留原后处理
│   ├── group_c_plus_idx.patch   # 组 C+：替换布尔掩码为排序索引 + index_select
│   ├── group_d_device.patch     # 组 D：设备端无 .tolist() 布局、时间戳交错与整数 mRoPE 构造
│   └── common_bugfix.patch      # 若启用 #68335 位置精度修复，所有对比组共用的公共补丁
├── src/
│   └── qwen3vl_postproc/
│       ├── __init__.py
│       ├── cpu_reference.py     # 纯 Python/CPU 黄金参考实现（推导保留行、计数、偏移与 3D 整数位置）
│       ├── device_layout_torch.py # D-torch：纯 PyTorch 设备端闭式槽位计算与写入实现
│       ├── device_layout_fused.py # D-fused（按需）：Triton / TileLang 融合特征+位置+元数据写出算子
│       └── nvtx_hooks.py        # 非侵入式 NVTX 分段打点与 CUDA Event 计时器模块
├── tests/
│   ├── test_layout_cpu.py       # CPU 穷举与边界单测（28 种掩码、空时间格、同分、长序列坐标）
│   └── test_golden_gpu.py       # GPU 端 B vs C vs C+ vs D 逐项张量、整数位置与首 token logits 对拍
├── scripts/
│   ├── colab_bootstrap.sh       # 阶段一 Colab L4 环境恢复与 Drive 软链初始化脚本
│   ├── rent4090_bootstrap.sh    # 阶段二 RTX 4090 租卡环境一键部署脚本
│   ├── prepare_videos.py        # 下载并冻结合成冒烟视频与 Video-MME 30 段已解码帧缓存
│   ├── run_ttft_bench.py        # 无 Profiler 纯净热态 TTFT、分段 CUDA Event 与峰值显存采集脚本
│   ├── run_nsys_profile.sh      # 标准 nsys 采集与 SQLite 关键路径自动解析脚本
│   ├── run_qa_eval.py           # Video-MME 与 MVBench 问答准确率与答案一致率评测脚本
│   └── analyze_paired_ci.py     # 配对差值中位数、95% Bootstrap CI、P50/P95 与汇总表格生成脚本
├── data/                        # 本地轻量元数据/小样本测试帧（大体积权重与视频放远端缓存，写进 .gitignore）
└── results/
    ├── l4_stage1/               # 阶段一 Colab L4 正确性报告、摸底计时 JSONL 与 nsys 摘要
    └── rtx4090_stage2/          # 阶段二 RTX 4090 Gate 1/2 正式计时、配对统计与精度评测结果
```

---

## 六、分阶段可执行里程碑与 Gate 裁决线

后续 AI Agent 按 `M0 → M1 → M2 → M3 (Gate 1) → M4 (Gate 2) → M5` 顺序推进，每完成一个里程碑更新 `docs/EXPERIMENT_LOG.md`。

```mermaid
flowchart TD
    M0["M0: 本地代码审计与 CPU 单测<br/>(无需 GPU)"] --> M1["M1: Colab CLI (L4) 环境固化<br/>+ 冒烟测试 + A/B 摸底时间线"]
    M1 --> M2["M2: 最小 C 与固定输入对拍；C+ 若便宜则提前"]
    M2 --> M3["M3: 4090 两档 A/B/C，热态 TTFT 与时间线"]
    M3 --> G1{"Gate 1: 可消除的关键路径上限是否值得做 D？"}
    G1 -- "两档明确太小" --> PIVOT["归档证据，向用户汇报备选"]
    G1 -- "边界或只有一档过线" --> RECHECK["复测并说明适用范围"]
    RECHECK --> G1
    G1 -- "两档有空间" --> M4["M4: C+、D-torch 与对拍；再正式计时"]
    M4 --> G2{"Gate 2: 两档网格 D 较 C 热态 TTFT<br/>中位数降 >=5%、95% CI 排除 0、<br/>优于 C+ 且视觉质量一致?"}
    G2 -- "未达标 (如仅 C 有效)" --> DELIVER_PATCH["整理框架级补丁与性能分析报告<br/>停止按该点扩写小论文"]
    G2 -- "全部达标" --> M5["M5: 整理论文证据，按需补第二选择器或卡<br/>定稿图表并撰写 ICIP 2027 论文"]
```

---

### Milestone M0：本地源码审计与纯 CPU 黄金参考验证（0 GPU 成本，本地直接执行）

1. **拉取参考源码并编写审计文档**：
   - 获取 `vLLM` 指定提交 `2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448` 的相关文件（可 `git clone --filter=blob:none --no-checkout` 仅检出 `vllm/multimodal/video_prune/`、`vllm/model_executor/models/qwen3_vl.py`、`vllm/model_executor/models/qwen2_5_vl.py` 及测试文件，节省磁盘与网络）。
   - 逐行核对以下链路并写入 `docs/CODE_AUDIT.md`：
     - 编码器图捕获入口及 `qwen3_vl.py#L2021` 禁用剪枝的具体判断条件；
     - `evs.py` 返回的索引/掩码形状与排序语义；
     - `qwen3_vl.py#L2206-L2415` 中 `visual_embeds`、`deepstack_visual_embeds`、时间戳 token、`mRoPE` 位置的完整输入输出张量签名；
     - `#68335`（BF16 位置打包舍入）与 `#68270`（Prefix Cache 位置）在 `2986b5c` 中的实际代码表现。
2. **编写 CPU 参考实现与单元测试**：
   - 实现 `src/qwen3vl_postproc/cpu_reference.py` 与 `src/qwen3vl_postproc/device_layout_torch.py`（先在本地 CPU / PyTorch 上运行）。
   - 在 `tests/test_layout_cpu.py` 中覆盖：
     - T=3、P=4、K=6，首格全留、其余八行任选两行的全部 28 种掩码组合；
     - 单个及连续多个时间格保留数为 `0`（空时间格仍输出时间戳与起止标记）；
     - 相同余弦得分（tie-breaking）下的确定性选择顺序；
     - 时间与空间坐标超过 `256`（如 `pos = 513, 1025, 2049`）时的精确整数保留测试（对比 BF16 强转会丢失最低有效位的错误行为）。
   - 参考版从逐格循环直接拼接，不与候选共用目标槽位公式；核查 encoder 输出的索引顺序、位置五列跨 dtype 传递与 runner 消费。
3. **M0 准出判据**：`pytest tests/test_layout_cpu.py` 100% 通过，`docs/CODE_AUDIT.md` 明确给出 C、C+、D 三个补丁需要改动的精确函数名与行号。

---

### Milestone M1：阶段一 · Colab CLI (L4) 环境固化、冒烟与基线摸底

1. **打通 Colab CLI + Google Drive 可复现环境**：
   - 按第四节官方 CLI 流程启动 `qwen3vl-l4` 会话，编写并验证 `scripts/colab_bootstrap.sh`。
   - 下载并缓存 `Qwen/Qwen3-VL-2B-Instruct` 权重（记录精确 `commit_hash` 写入 `configs/env_lock.yaml`）。
2. **合成视频冒烟与显存探底**：
   - 复现 PR `#63291` 起步配置：**并发=1、BF16、TP=1、16 帧、256×256 合成视频、`--video-pruning-method evs --video-pruning-rate 0.75`**，确认无剪枝（A）与 EVS（B）均能正常输出文本。
   - 探测 24 GB 显存在开启 Encoder CUDA Graph 与 KV Cache 时的安全上限，在 `configs/grids.yaml` 中锁定**两档代表性输入网格**（建议：`Grid-S` 为小网格如 16 帧低/中分辨率，`Grid-M` 为中大网格如 32 帧或更高空间分辨率，要求峰值显存留有至少 2 GB 安全余量；4090 仍须独立探测）。
3. **冻结 30 段 Video-MME 短视频子集**：
   - 选取约 30 段公开 Video-MME 短视频（同时覆盖**静态对话/固定机位镜头**与**频繁切镜/剧烈运动镜头**），预先抽帧并持久化到 Google Drive，隔离后续测试中的磁盘 I/O 与视频解码波动。
4. **L4 初步 A/B 计时与 `nsys` 时间线**：
   - 在 L4 上采集 `A-eager`、`A-graph`、`B` 的无 Profiler 热态 TTFT，并对代表性静态/运动视频各录一条带 NVTX 标记的 `nsys` 时间线。
   - **可选旁注（仅复用已有 trace，不做备选实验）**：在 `nsys` 报告中同步记录 Vision Encoder 内部非 GEMM/Attention 布局占比与静态/运动片段特征差异（供备选方向归档，耗时不超过 15 分钟）。
5. **M1 准出判据**：`results/l4_stage1/` 下生成可复现的输入清单、峰值显存表、首张标注了计数读回所在区间及有无可见等待的时间线摘要（不预设瓶颈），且远端 Colab 会话已安全 `stop`。

---

### Milestone M2：最小图兼容参考 C

只把视觉编码放入 graph，拿每项有效输出在图外走原版后处理；逐项核对 B/C 输出、图命中/回退、padding 的有效范围、图输出缓冲寿命和峰值显存。如果图不能忠实重放剪枝前的特征，先查 runner 接口，不以改开关代替验证。用冻结的同一份编码器输出分离布局错误与 graph/eager 的数值差异。C+ 若能小改可提前，否则留给 M4；不把完整 D 或融合 kernel 作为首次 4090 测量前置。准出：最小可重放请求、C 的语义验证、实测到图命中和可复跑脚本。

### Milestone M3：阶段二 · 租用单卡 RTX 4090 首次实测与 Gate 1 裁决（预算 2–4 GPU 小时）

最小 C 与对应测试就绪后，租用单张 **RTX 4090 (24 GB)**（优先选择 CPU 单核性能正常、支持 `nsys` 的独享实例）：

1. **一键拉起与预热校验（约 30 分钟）**：
   - 运行 `scripts/rent4090_bootstrap.sh`，拉取固定模型与 30 段视频帧缓存，校验 `env_lock.yaml`。
2. **采集 Gate 1 核心证据（约 1.5–2.5 小时）**：
   - 在 `Grid-S` 与 `Grid-M` 两档网格上，关闭 Profiler 测量 `A-eager`、`A-graph`、`B`、`C` 的热态客户端 TTFT 与 CUDA Event 分段耗时。
   - 用 `nsys` 录制 `B` 与 `C` 在两档网格下的时间线，精确量化在 `C`（Encoder 已进 CUDA Graph）之后，**剪枝选择后处理 + `.tolist()` 同步 + 位置与时间戳构造在关键路径上实际阻挡首 Token 的毫秒数 $\Delta t_{\text{crit}}^{4090}$**。
3. **执行 Gate 1 立题裁决**：
   - **通过条件**：在两档代表网格上，$\Delta t_{\text{crit}}^{4090} / \text{TTFT}_{\text{hot}}(C) \ge \sim 5\%$。该量是结合依赖关系估的**上限**，不是把整段同步 API 的持续时间算作收益；仍需完成的编码/打分不能扣掉。上限难分、误差跨线或只有一档可能过线：先复测 C/C+ 或做最小回放，保留“仅某种规模可能受益”的结论，不能自动过关。
   - **止损**：两档可消除上限均明确低于约 5%，归档并报告，不继续 D；只提出备选，不自动换题占用剩余机时。

---

### Milestone M4：阶段二 · RTX 4090 正式实验、消融与 Gate 2 成文裁决（预算 4–6 GPU 小时）

通过 Gate 1 后先完成及验证 C+、D-torch，再正式计时；可在 L4 调试，结论在目标卡上取得。C+ 复用上游稳定降序 argsort 的前 K 行，按原行号升序后 index_select，仅换特征取法，保留计数回读、原标记与位置路径。D-eager 与 D-graph 共用同一布局。D-fused 只有在纯库版时间线显示剩余 launch 或中间搬运确实可观时才开发；没有带宽计数器时，显存流量标为模型估算。
   
   **再挑战一次 D 的必要性**：回放时加一个 D-simple：先建带原始位置的未剪枝交错模板，保留所有标记行，在视觉槽放同一 EVS 掩码，按已知长度压紧、对齐特征与位置。若锁定的 PyTorch/CUDA 支持 `nonzero_static(mask, size=L)`，离线核对真计数等于 L 后取索引；不支持可用等价定长索引。计入建模板、索引和峰值显存。它不等于 C+（C+ 仍让 CPU 排标记）。若便宜回放已追平专用 D，接入整段请求对比；若无法接入，写清缺少的证据。若两者等效，只报告设备端布局的工程收益，不认领专用公式的额外收益。

   **D 接入前的准出物**：重放同一份特征和选择结果，保留行、时间戳 ID、空时间格两侧的标记、五列位置与标志、DeepStack、尾随文本位置逐项对拍；纯搬运特征逐值一致。端到端另测同一视频的 eager/graph 编码误差、EVS 入选行、贪婪答案；若入选不同，不能归因为布局加速或宣称同语义。单测 BF16 长坐标、缓存命中与 chunk 边界。必要的正确性修复各组共享；找不到无损接口则缩小声明并报告。标注布局边界逐段查主机等待；[PyTorch 同步调试开关](https://docs.pytorch.org/docs/stable/generated/torch.cuda.set_sync_debug_mode.html)只作线索，不能证明全链路零同步。

1. **全矩阵配对延迟与显存评测**：
   - 对 30 段固定视频 × 两档网格（`Grid-S`, `Grid-M`），交错轮换运行顺序（如 `A-eager → A-graph → B → C → C+ → D-graph → D-eager` 正逆序多轮交替，消除 GPU 温升频漂偏差），每条配置预热 $\ge 5$ 次后正式采集 $\ge 10$ 轮热态 TTFT。
   - 补充剪枝率 $q \in \{0.50, 0.75, 0.85\}$ 敏感性实验；若时间充裕，加测 `D-VidCom²` 对照。
   - 单独录制 `C` vs `C+` vs `D-graph` 的干净 `nsys` 对比时间线，用于绘制论文核心机制图（「CPU 等待去哪了」）。
2. **公开视频问答质量评测**：
   - 在预先声明的 **Video-MME 分组子集**（注明视频 ID 列表与无字幕协议）及 **MVBench 时序理解任务** 上评测 `A`、`B`、`C`、`D-graph` 的准确率与逐题答案一致率，验证 `A → B` 为原算法剪枝固有变化，而 `B → C → D-graph` 等价执行不引入额外质量退化。
3. **执行 Gate 2 成文裁决**：
   - 先按每个视频、网格、配置取重复请求的中位数，再以同一视频的 C 与 D 算配对毫秒差及相对改善；两档分报，预先约定以每视频相对改善的中位数作 5% 的口径。尾延迟容忍带在看 D 前依据基线重复运行的波动登记。调用 `scripts/analyze_paired_ci.py` 按视频（不是按单次请求）配对重采样（Paired Bootstrap，10,000 次）计算延迟改善。**仅当同时满足以下五条标准时，正式进入完整小论文撰写**：
     1. 两档代表网格上，`D-graph` 相比强基线 `C` 的热态 TTFT 中位数下降 **$\ge 5\%$**；
     2. 按视频配对计算的 `C - D-graph` 延迟改善量 **95% 置信区间严格排除零**；
     3. 尾延迟 **P95 无明显退化**，峰值显存不突破单卡 24 GB 预算；
     4. `D-graph` 相比纯库排序索引对照 `C+` 仍具有可由时间线清晰解释的净收益（证明消除 `.tolist()` 与布局往返本身的价值，而非仅靠替换布尔掩码）；
     5. 视觉张量对拍与 Video-MME / MVBench 问答准确率核对通过。
   - **未达标处理**：若仅 `C` 显著快于 `B` 而 `D-graph` 与 `C` / `C+` 无显著差异，则将其整理为开源框架 PR 补丁与扎实的性能剖析技术报告，不强行包装为学术论文方法；视剩余窗口评估备选题。

---

### Milestone M5：跨卡补充对照与 ICIP 2027 小论文定稿

Gate 2 达标后：
1. **可选：L4 同口径干净对照（机时另估）**：在 L4 上跑同一套 `B / C / C+ / D-graph` 配对脚本，形成「L4 (300 GB/s, 72W) vs RTX 4090 (1,008 GB/s, 450W)」同架构跨带宽收益对比表。
2. **投稿前硬性合规核查**：
   - 核对本人年级、培养方案及学院最新毕业成果提交截止日期，确认 **IEEE ICIP 2027**（**2027-03-31 截稿，2027-08-06 录用通知**，最多 5 页技术正文 + 1 页仅参考文献）是否满足毕业审核时间节点；若要求早于 2027 年 8 月拿到录用凭证，须提前与导师确认替代目标期刊或会议。
3. **论文图表（前三项为主，可选扩展另列）**：
   - **表 1（主表）**：同一视频下 `A / B / C / C+ / D-eager / D-graph`（仅剪枝组固定保留序列）的热态 TTFT（P50 / P95 / 配对改善 95% CI）、峰值显存与 Video-MME / MVBench 准确率对照表；
   - **图 1（机制与时间线对比图）**：把 C 与 D-graph 的编码器、读回/布局、runner 位置处理及 prefill 放在同一时间尺度；标出实际消失、保留或新增的间隙；
   - **图 2（消融与规模敏感性图）**：不同时间格数 $T$、空间网格 $P$、剪枝率 $q$ 及静态/运动视频分组下的分段耗时拆解；
   - **可选表 2（做了哪项就报告哪项，不将跨卡差异归因于单一带宽因素）**：RTX 4090 vs NVIDIA L4 同架构跨带宽表现，以及 EVS vs VidCom² 适配结果。

---

## 七、标准测量协议与防偏差检查单

后续 AI Agent 在编写 `run_ttft_bench.py` 和汇报任何性能数字时，必须逐项勾选以下检查单：

- [ ] **双口径计时并列报告**：
  - `Hot_TTFT_from_frames`（主指标）：输入已解码在内存中的视频帧张量 + 文本 Prompt，从请求提交到客户端观察到首个生成 token 的客户端无 Profiler 墙钟时间（过滤流式协议的 role/空 chunk，不能把请求完成回调自动当作首 token；若 API 只给完成时间则改标指标）；
  - `E2E_TTFT_from_video`（参考指标）：从原始视频文件输入到首个 token 产出的完整耗时，如实交代端到端占比。
- [ ] **冷热状态严格剥离**：权重加载、Triton/TileLang JIT 编译、CUDA Graph 首次 Capture 全部计入冷启动日志，**严禁混入热态 P50/P95 统计**；每个输入网格在正式计时前至少执行 5 次同形状预热。
- [ ] **缓存状态显式控制**：用冻结版本实际支持的禁用选项关闭 prefix caching（启动时查 `vllm serve --help`，核对生效配置）；区分处理器缓存和编码器输出复用，记录各层命中情况，以每次请求确实发生视觉前向及布局的 trace/计数为证，确保每次测量真实走完视觉编码与剪枝后处理全链路；缓存命中单独建表测试。
- [ ] **固定解码生成配置**：测 TTFT 时固定 `temperature=0.0`、`max_tokens=1`（验证输出文本时设固定 `max_tokens=32/64`），`batch_size=1`（并发=1）。
- [ ] **禁止把子集分数当全榜分数引用**：预实验 30 段视频及正式实验若采用声明的 Video-MME / MVBench 子集，必须在图表标题与正文中明确标注样本数、分组筛选条件与视频 ID 列表链接。

---

## 八、止损与唯一近期备选切换协议（Pivot Plan）

若在 **M3（Gate 1）** 或 **M4（Gate 2）** 确认 Qwen3-VL 视频剪枝后处理在 RTX 4090 上的净收益不足 `5%`，**只向用户建议、确认切换后才执行的近期备选方向**为：

### 备选课题：Qwen2.5-VL-3B 动态分辨率视觉编码器的布局与重排开销优化
1. **复用基础设施**：直接复用本仓库已搭好的 Colab CLI (L4) + RTX 4090 环境、`nvtx_hooks.py`、`nsys` 自动解析脚本与配对统计工具，对新模型重新核查依赖、输入和质量指标。
2. **核查起点（严禁高估）**：在固定版本 [`vllm/model_executor/models/qwen2_5_vl.py#L1078`](https://github.com/vllm-project/vllm/blob/2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448/vllm/model_executor/models/qwen2_5_vl.py#L1078) 中，上游仅在进入视觉 block 循环前用 `window_index` 重排一次、出 PatchMerger 后用 `reverse_indices` 逆排一次（**并非每层往返重排**）。
3. **排雷实验（2 GPU 小时内完成）**：
   - 固定 `Qwen/Qwen2.5-VL-3B-Instruct` 与总视觉 token 数，对比**方形图 vs 极端长宽比图**以及不同窗口边界占比；
   - 单独拆分测量：窗口元数据构造、进入 block 前重排、变长窗口注意力（varlen attention）与出 merger 后逆排的真实耗时；
   - **止损线**：仅当重排 + 窗口元数据 + PatchMerger 边界访存在 TTFT 中占比 $\ge 5\%$ 时，才使用 TileLang / Triton 开发边界融合算子，并以视觉特征数值误差与 **DocVQA**（ANLS 指标）验证无损加速；若耗时几乎全被已高度优化的 GEMM / FlashAttention 占据，则立即停止算子开发并向用户汇报。

---

## 九、后续 AI Agent 接手后的第一步行动指令

当下一个 AI Agent 读取本 `PLAN.md` 开始工作时，**请勿直接启动 GPU 会话**，当用户请求启动实验时，按以下顺序执行 **Milestone M0**：

1. 检查本地目录 `/home/yhc23/PROJECT/PAPER/01_Baseline/LITTLE/Qwen3VL_VA`，初始化第五节规定的子目录骨架（`configs/`, `patches/`, `src/qwen3vl_postproc/`, `tests/`, `scripts/`, `results/`）。
2. 按需检出 `vLLM` 提交 `2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448` 的 `evs.py` 与 `qwen3_vl.py` 核心源码，完成调用链与张量契约审计，写入 `docs/CODE_AUDIT.md`。
3. 编写 `src/qwen3vl_postproc/cpu_reference.py`、`src/qwen3vl_postproc/device_layout_torch.py` 与 `tests/test_layout_cpu.py`，在本地跑通全部 CPU 单元测试。
4. 先读取已有的资源授权、额度及 CLI 登录状态；满足条件后进入 **Milestone M1** 启动 L4 实例。
