import json
import random
from pathlib import Path

import torch


def seed_all(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)


def device_for(name="auto"):
    """默认优先CUDA，未安装GPU运行时或无GPU时回到CPU。"""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用；先运行 python -m llm_lab.doctor，或使用 --device cpu")
    return torch.device(name)


def synchronize(device):
    # CPU算子同步完成；CUDA默认异步，基准计时需要显式等待设备完成。
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def report(value, output=None):
    print(json.dumps(value, ensure_ascii=False, indent=2))
    if output:
        save_json(output, value)
