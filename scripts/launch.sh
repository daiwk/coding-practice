#!/usr/bin/env bash
# 首参为启动策略，余下参数用 Bash 数组原样传给 llm_lab.train，不 eval 拼接字符串。
# 相对 VENV_DIR、配置和 outputs 路径均在仓库根解释；会启动训练并写 checkpoint/日志。
set -euo pipefail
cd "$(dirname "$0")/.."
strategy="${1:-auto}"
if [ "$#" -gt 0 ]; then shift; fi
case "$strategy" in
  auto|single|ddp|fsdp) ;;
  *) echo "用法: bash scripts/launch.sh auto|single|ddp|fsdp [train 参数]" >&2; exit 2 ;;
esac
python="${VENV_DIR:-.venv}/bin/python"
if [ ! -x "$python" ]; then
  echo "先运行 bash scripts/setup.sh" >&2
  exit 2
fi
args=("$@")
device="${DEVICE:-auto}"
has_device=false
# CLI --device 优先于 DEVICE 环境变量；其余参数原样传入训练程序。
for ((i=0; i<${#args[@]}; i++)); do
  case "${args[$i]}" in
    --device)
      if ((i+1 >= ${#args[@]})); then echo "--device缺少值" >&2; exit 2; fi
      device="${args[$((i+1))]}"; has_device=true ;;
    --device=*) device="${args[$i]#--device=}"; has_device=true ;;
  esac
done
if ! "$has_device"; then args+=(--device "$device"); fi
# torch 的可见设备数会遵守 CUDA_VISIBLE_DEVICES；无需知道物理GPU编号。
visible="$("$python" -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')"
if [ "$device" = cpu ]; then visible=0; fi
if [ -n "${NPROC_PER_NODE:-}" ]; then
  # 显式进程数优先；否则单进程策略为 1，可见 GPU 一卡一进程，CPU ddp 默认 2。
  nproc="$NPROC_PER_NODE"
elif [ "$strategy" = single ]; then
  nproc=1
elif [ "$visible" -gt 0 ]; then
  nproc="$visible"
elif [ "$strategy" = ddp ]; then
  nproc=2
else
  nproc=1
fi
if ! [[ "$nproc" =~ ^[1-9][0-9]*$ ]]; then
  echo "NPROC_PER_NODE必须是正整数" >&2; exit 2
fi
if [ "$strategy" = auto ]; then
  # auto 仅据进程数选 single/ddp，不自动启用 FSDP；后面的断言排除设备不匹配。
  if [ "$nproc" -gt 1 ]; then strategy=ddp; else strategy=single; fi
fi
if [ "$strategy" = single ] && [ "$nproc" -ne 1 ]; then
  echo "single只能启动1个进程，请设置NPROC_PER_NODE=1或使用auto/ddp" >&2; exit 2
fi
if [ "$strategy" = fsdp ] && [ "$visible" -eq 0 ]; then
  echo "FSDP需要CUDA GPU；CPU多进程请用ddp --device cpu" >&2; exit 2
fi
if [ "$visible" -gt 0 ] && [ "$nproc" -gt "$visible" ]; then
  echo "请求$nproc个进程，但只看得到$visible张GPU" >&2; exit 2
fi
if [[ "$device" == cuda* ]] && [ "$visible" -eq 0 ]; then
  echo "CUDA GPU不可用；检查安装/驱动，或选择--device cpu" >&2; exit 2
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# OMP_NUM_THREADS 设置每进程的 OpenMP 线程数；NCCL_DEBUG 只控制通信日志级别。
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
if [ "$strategy" = single ]; then
  "$python" -m llm_lab.train --strategy single --output outputs/single "${args[@]}"
else
  # --standalone配置单机会合端口；每个worker由LOCAL_RANK选择自己的卡。
  "$python" -m torch.distributed.run --standalone --nproc_per_node="$nproc" \
    -m llm_lab.train --strategy "$strategy" --output "outputs/$strategy" "${args[@]}"
fi
