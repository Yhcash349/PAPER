# 从 WSL 连接 Google Colab

本项目在 WSL 终端运行官方 `google-colab-cli==0.8.0`。命令名是 `colab`，入口在 `~/.local/bin/colab`。它有独立的 Python 3.12 工具环境，切换项目虚拟环境后仍可调用。[官方 CLI](https://github.com/googlecolab/google-colab-cli) · [PyPI 发行版](https://pypi.org/project/google-colab-cli/0.8.0/)

## 首次授权与日常检查

当前 WSL 环境使用 Google Application Default Credentials（ADC）保存授权，供多次 CLI 调用共用。在**自己的 WSL 终端**进入项目根目录，执行以下脚本。

```bash
bash scripts/colab_login.sh
```

用本机浏览器打开终端给出的 Google 登录网址，选择持有 Colab 额度的账号。将网页返回的一次性验证码粘回同一终端；授权结果只保存在本机。脚本会随即调用 `colab --auth adc sessions` 查询远端会话。从第二次起，直接使用下面的命令即可。它们分别查看版本、活动会话和计算单元余额，均不创建实例。[Google ADC 登录命令](https://docs.cloud.google.com/sdk/gcloud/reference/auth/application-default/login)

如果终端提示 `Scope has changed`，且返回的列表只有 `userinfo.email` 和 `openid`，说明 Google 只授予了账号身份权限。重新运行脚本并打开新链接，在权限选择页勾选 Google Colab 和 Google Cloud 两项，再点「继续」。将这一次的新验证码粘回当前终端。脚本输出会话列表或 `No active sessions found on server.` 即表示查询成功。[Google 逐项授权说明](https://developers.google.com/identity/protocols/oauth2/resources/granular-permissions)

```bash
colab version
colab --auth adc sessions
colab --auth adc usage
```

## M1 已获机时授权后的会话操作

在这台 WSL 上给项目计划里的远端命令加全局参数 `--auth adc`。例如，`colab --auth adc new -s qwen3vl-l4 --gpu L4` 申请实例，随后用 `colab --auth adc status -s qwen3vl-l4` 核对实际型号。`colab --auth adc drivemount -s qwen3vl-l4` 会另行请求挂载 Drive 的授权。实验结束时，先下载或同步结果并确认能够打开，再运行 `colab --auth adc stop -s qwen3vl-l4`，最后用 `colab --auth adc sessions` 核实该命名会话已释放。[官方会话与文件操作说明](https://github.com/googlecolab/google-colab-cli#command-index)

在本机项目根目录运行 `bash scripts/colab_smoke.sh --check-local` 可以先验证用于上传的包。脚本打包源码、环境锁与请求入口，在临时目录解包，分别构造三组请求。此模式只使用已安装的本机 CPU 环境。

在**已分配并核对为 L4 的命名会话**上，以下命令从 WSL 上传同样的包，在远端本地磁盘恢复冻结源码、安装 GPU 环境，发出一条 B 组视频请求。也可以在会话名后依次给出 `A-eager A-graph B`，三组共用一次环境安装，各组分别启动引擎。首次运行会从 Hugging Face 获取约 4.26 GB 的固定权重。

```bash
bash scripts/colab_smoke.sh qwen3vl-l4 B
```

脚本把运行日志以及含组名、帧校验值、答案和生成 token ID 的 JSON 保存到本机 `results/l4_stage1/qwen3vl-smoke-*/`，下载后会检查答案及 token ID。执行结束后按上面的命令释放会话。遇到安装或请求失败时先查看本机日志并及时释放。A-graph 实际是否命中需另外核对 worker 的图统计或时间线。

## 在新 WSL 环境恢复 CLI

以下安装命令用于有 Python 3.12 与 `venv` 的 Linux 用户环境。`~/.local/bin` 需要在登录 shell 的 `PATH` 中。

```bash
python3.12 -m venv ~/.local/share/venvs/google-colab-cli
~/.local/share/venvs/google-colab-cli/bin/python -m pip install google-colab-cli==0.8.0
mkdir -p ~/.local/bin
ln -s ~/.local/share/venvs/google-colab-cli/bin/colab ~/.local/bin/colab
colab version
```

ADC 方式还需要 Google Cloud CLI。本机使用官方 Linux x86_64 归档 594.0.1，SHA-256 为 `c6fdba4cb1551b0da7c1d744eb0dfaf68b59861238d6a6b5ef6bad1ba596b567`。解压目录为 `~/.local/share/google-cloud-sdk`，`~/.local/bin/gcloud` 链接到其中的 `bin/gcloud`。迁移后用 `gcloud --version` 检查，再在自己的终端运行首次授权脚本。[官方安装文档](https://docs.cloud.google.com/sdk/docs/install-sdk) · [归档与对应校验值](https://docs.cloud.google.com/sdk/docs/downloads-versioned-archives)
