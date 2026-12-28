import json
import random
from pathlib import Path

import torch


def seed_all(seed=42):
    """用整数seed重设Python与PyTorch全局RNG，并把CPU计算线程数设为4，返回None。

    CUDA可用时也设所有CUDA RNG的种子；会影响后续调用，不是隔离的局部随机源，
    也不启用确定性算子或保证不同硬件的逐位结果一致。CLI在生成教学输入前调用。
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)


def device_for(name="auto"):
    """把设备字符串转为torch.device，不分配模型或张量。

    name='auto'时优先CUDA否则CPU；'cpu'、'cuda:0'等交给torch.device解析。
    显式要求CUDA但CUDA不可用时抛RuntimeError，不静默退回CPU；非法设备名
    由PyTorch报错。返回的是设备描述对象，不是设备是否可用的布尔值。
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用；先运行 python -m llm_lab.doctor，或使用 --device cpu")
    return torch.device(name)


def synchronize(device):
    """device为torch.device；CUDA时阻塞到其已提交工作完成，CPU不操作，返回None。"""
    # CPU算子同步完成；CUDA默认异步，基准计时需要显式等待设备完成。
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_json(path, value):
    """把可JSON序列化的value缩进写到路径path，创建缺失父目录，返回None。

    path可为字符串或Path；中文不转ASCII，末尾加换行。若同名文件已存在会覆盖，
    不追加、不做原子替换；序列化或文件系统错误原样抛出，不吞异常。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def report(value, output=None):
    """将可JSON序列化的value打印一次；output给非空路径时另写同一份JSON，返回None。

    输出文件沿用save_json的建目录/覆盖语义；output=None只打印，不创建文件。
    """
    print(json.dumps(value, ensure_ascii=False, indent=2))
    if output:
        save_json(output, value)
