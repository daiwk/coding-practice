#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# 共用核心环境中的已验证torch，避免新环境默认下载另一套CUDA依赖。
bash scripts/setup.sh "${1:-auto}"
"${VENV_DIR:-.venv}/bin/python" -m pip install --no-build-isolation -e '.[hf]'
