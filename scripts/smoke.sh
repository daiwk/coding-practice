#!/usr/bin/env bash
# 使用仓库根的现有 venv，首参优先于 DEVICE；不安装依赖，任何一步非零即停止。
# 会在 outputs/ 下写多组模型与 JSON；固定目录可能覆盖旧结果，不能当只读烟测。
set -euo pipefail
cd "$(dirname "$0")/.."
source "${VENV_DIR:-.venv}/bin/activate"
device="${1:-${DEVICE:-auto}}"
python -m llm_lab.checks
python -m llm_lab.attention --device "$device" --output outputs/attention-check.json
python -m llm_lab.train --device "$device" --config configs/smoke.json --output outputs/smoke-single
# serving 读取刚生成的模型；DPO/LoRA 读取随后 SFT 的模型，不能任意调换顺序。
python -m llm_lab.serving --device "$device" --checkpoint outputs/smoke-single/model.pt --output outputs/serving.json
python -m llm_lab.posttrain --device "$device" --method sft --steps 30 --output outputs/sft
python -m llm_lab.posttrain --device "$device" --method dpo --init outputs/sft/model.pt --steps 20 --output outputs/dpo
python -m llm_lab.posttrain --device "$device" --method lora --init outputs/sft/model.pt --steps 10 --output outputs/lora
python -m llm_lab.posttrain --device "$device" --method ppo --steps 30 --output outputs/ppo
python -m llm_lab.posttrain --device "$device" --method grpo --steps 30 --output outputs/grpo
python -m llm_lab.moe --device "$device"
python -m llm_lab.retrieval --task evaluate --output outputs/retrieval.json
python -m llm_lab.retrieval --task rag
python -m llm_lab.retrieval --task agent
for task in scaling reward evaluation recommendation updates; do
  python -m llm_lab.diagnostics --task "$task"
done
