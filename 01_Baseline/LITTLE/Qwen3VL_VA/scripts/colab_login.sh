#!/usr/bin/env bash
set -euo pipefail

# Run interactively in WSL. The verification code belongs in this terminal.
echo '选择 Google 账号后，在权限页确认并勾选 Google Colab 和 Google Cloud 两项，再点「继续」。请把本次新验证码只粘回当前终端。'
gcloud auth application-default login --no-launch-browser \
    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
colab --auth adc sessions
