# 环境与实验记录

## 2026-11-30 · 本地工程与 baseline 准备

本轮建立目录、冻结源码和模型版本、安装 WSL 工具及 CPU 依赖，并准备单卡环境。基线代码位于 `upstream/vllm`，当前是干净的 detached HEAD `2986b5cb092cb0f1a1fafcb1f031b2a59b1d7448`。模型、processor 和 tokenizer 共用 `89644892e4d85e24eaac8bacfd4f463576704203`。本机仅缓存官方模型仓库的 9 个配置与词表文件，每个文件已对照该 revision 的 Git blob ID 检查。[版本清单](../configs/env_lock.yaml) · [上游项目与入口](BASELINE.md)

| 验证项 | 复现命令 | 本轮观测 |
| --- | --- | --- |
| WSL 本地环境 | `bash scripts/bootstrap_local.sh`；`.venv/bin/python -I -m pip check` | CPython 3.12.3，45 个依赖固定，包兼容性检查通过。PyTorch 2.14.0+cpu、TorchVision 0.29.2+cpu、Transformers 5.23.0。 |
| 同一视频输入 | 分别执行 `.venv/bin/python -E scripts/smoke_baseline.py --group A-eager --describe`，将组名换成 `A-graph`、`B` 重复 | 16 帧、256×256、2 fps，三组帧 SHA-256 均为 `e1df88a966b396e6d034f8d2c712b424be0ca2d54c4f4bbe2e0653115b13e1c7`。 |
| processor 与选择器 | `.venv/bin/python -E scripts/check_local.py` | 固定的 Qwen processor 输出 `video_grid_thw=[8,16,16]`、像素 patch 张量 `[2048,1536]`。合并后共 512 行；向冻结的 EVS 输入 512 行相同的合成特征，`q=0.75` 时稳定选出原行号 0–127。 |
| GPU 环境解析 | `bash scripts/colab_bootstrap.sh --resolve-only` | Linux x86_64、CPython 3.12，199 个 GPU 运行包可解析。官方 cu132 vLLM wheel 的 SHA-256 与锁一致，模型与 EVS 两个 Python 文件与源码逐字节一致。[GPU 环境记录](GPU_ENV.md) |
| Colab CLI | `colab version`；`gcloud --version`；`colab --auth adc sessions` | 普通登录 shell 可找到 Colab 0.8.0 与 Google Cloud SDK 594.0.1。检查时尚无本机 Google ADC，查询返回 `DefaultCredentialsError`。本人授权入口为 `bash scripts/colab_login.sh`。[使用说明](COLAB.md) |

本机 GPU 为 GTX 1650、SM 7.5、4096 MiB，WSL 报告驱动 610.88。本轮未启动远端实例。上述 CPU 检查覆盖视频预处理与独立 EVS 函数；完整 M0 源码审计、逐格参考与边界对拍尚待完成。A/B 的 GPU 回答、encoder graph 实际命中、峰值显存与热态 TTFT 均待实卡测量。

首次浏览器授权返回的范围仅含 `openid` 和 `userinfo.email`，gcloud 在保存凭据前因 `Scope has changed` 中止。本机检查时标准 ADC 文件尚未生成。登录脚本已补充 Colab 与 Cloud 两项勾选提示，账号连通性待本人重新授权后由脚本查询会话验证。

再次授权后，gcloud 已保存 ADC。随后在 WSL 单独运行 `colab --auth adc sessions` 与 `colab --auth adc usage`，两条命令均成功。复核时活跃实例为 0，余额为 200.00 个计算单元，消耗速率为 0.00/小时。gcloud 提示尚未设置 Google Cloud 配额项目；以上两项查询均已正常返回。

## 2026-12-01 · 外部基线源码与 Colab 部署复核

`bash scripts/fetch_vllm.sh --with-eval` 已恢复四份固定源码；各库 `git fsck --full`、HEAD 和干净工作树检查均通过。Video-MME 作者仓库提供格式模板，实际计分脚本位于独立的 `parse_answer` 仓库，现已一并检出。固定提交、源码规模及 30 段子集的计分约束见 [基线清单](BASELINE.md)。

本机执行 `bash scripts/colab_smoke.sh --check-local`，打包后在临时目录重新解包，A-eager、A-graph、B 三组均构造出同一帧 SHA-256。独立运行 `.venv/bin/python -E scripts/check_local.py` 得到 `[8,16,16]`、512 行和 128 行保留结果。本地系统 Python 3.12 和自动获取独立 Python 3.12 两条路径均解析到同一份 199 包 GPU 锁。固定权重的匿名 HEAD 响应为 HTTP 200，文件清单给出 4,255,140,312 字节。[安装环境证据](GPU_ENV.md)

WSL 已备好向指定活动会话上传部署包并回收结果的入口。实卡运行需要核对下载后的结果 JSON 中的组名、生成 token 和答案。此次免费复核期间查询到 0 个活动实例、余额 200.00、速率 0.00/小时；没有 Colab GPU 生成结果或 graph replay 观测。正式质量子集、计时与 profiler 尚待后续阶段。[Colab 冒烟入口](COLAB.md)
