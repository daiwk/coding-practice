#!/usr/bin/env bash
# 可选首参转交核心 setup（默认 auto），失败即停止；VENV_DIR 相对仓库根。
# 随后联网安装 hf 可选依赖和 editable 项目，不在这里下载模型或开始训练。
set -euo pipefail
cd "$(dirname "$0")/.."
# 共用核心环境中的已验证torch，避免新环境默认下载另一套CUDA依赖。
bash scripts/setup.sh "${1:-auto}"
"${VENV_DIR:-.venv}/bin/python" -m pip install --no-build-isolation -e '.[hf]'
