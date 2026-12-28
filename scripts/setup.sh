#!/usr/bin/env bash
# 输入为可选 auto/cpu/cuda/reuse；失败立即退出。所有相对目录先切到仓库根再解释。
# 会创建/更新 VENV_DIR、联网安装包，并将环境报告写到 ENVIRONMENT_REPORT；
# reuse 仅不改装 torch，后面的构建依赖与 editable 安装仍会发生，不是只读检查。
set -euo pipefail
cd "$(dirname "$0")/.."

# auto：优先复用已有合适版本；否则根据 NVIDIA GPU 选择 CPU/CUDA wheel。
# cpu/cuda：在隔离环境中安装指定构建；reuse：只复用，不改装 PyTorch。
mode="${1:-auto}"
base_python="${PYTHON_BIN:-python3}"
venv_dir="${VENV_DIR:-.venv}"
case "$mode" in auto|cpu|cuda|reuse) ;; *)
  echo "用法: bash scripts/setup.sh [auto|cpu|cuda|reuse]" >&2; exit 2 ;;
esac
"$base_python" -c 'import sys; assert sys.version_info >= (3,10), "需要 Python >= 3.10"'

# 只检查实际解释器，不根据目录名或 nvidia-smi 的 CUDA 文案猜测 torch 版本。
has_torch=false
if "$base_python" - <<'PY'
try:
    import torch
except ImportError:
    raise SystemExit(1)
version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
raise SystemExit(0 if (2, 5) <= version < (3, 0) else 1)
PY
then has_torch=true; fi
if [ "$mode" = auto ]; then
  # 此处只选安装方案；发现 nvidia-smi 不等于已证明 torch 能用 GPU，安装后再检查。
  if "$has_torch"; then
    mode=reuse
  elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    mode=cuda
  else
    mode=cpu
  fi
fi
if [ "$mode" = reuse ]; then
  if ! "$has_torch"; then
    echo "当前解释器没有兼容PyTorch，请选择cpu或cuda安装模式" >&2; exit 2
  fi
  # 继承 base_python 的 site-packages 才能复用已验证 torch；不是复制它的 wheel。
  "$base_python" -m venv --system-site-packages "$venv_dir"
else
  # 默认构建覆盖 Python 3.10–3.12；更新Python/GPU时可显式指定版本和wheel仓库。
  torch_version="${TORCH_VERSION:-2.5.1}"
  if [ -z "${TORCH_VERSION:-}" ]; then
    "$base_python" -c 'import sys; assert sys.version_info < (3,13), "Python 3.13+ 请设置 TORCH_VERSION 和匹配的 TORCH_INDEX_URL"'
  fi
  "$base_python" -m venv "$venv_dir"
  if [ "$mode" = cpu ]; then
    torch_index="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
  else
    torch_index="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
  fi
fi
python="$venv_dir/bin/python"
# 普通依赖沿用用户自己的 pip 镜像配置，不绑定本机内部包仓库。
"$python" -m pip install 'setuptools>=68' wheel
if [ "$mode" != reuse ]; then
  "$python" -m pip install "torch==$torch_version" --index-url "$torch_index" \
    --timeout "${PIP_TIMEOUT:-60}" --retries "${PIP_RETRIES:-2}"
fi
"$python" -m pip install --no-build-isolation -e .
if [ "$mode" = cuda ]; then
  "$python" -c 'import torch; assert torch.cuda.is_available(), "CUDA构建已安装但GPU不可用，请检查驱动或选择cpu模式"'
fi
"$python" -m llm_lab.doctor --output "${ENVIRONMENT_REPORT:-outputs/environment.json}"
