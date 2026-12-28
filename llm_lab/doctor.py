import argparse
import platform
import shutil
import subprocess
import sys

import torch

from .common import report


def main():
    """读取--output后检查Python/PyTorch/可见GPU，打印环境JSON，正常返回None。

    无函数参数，CLI默认不写盘；给--output则按report语义创建/覆盖文件。
    输出含版本字符串、cuda_available布尔、gpus列表；每个GPU条目含id、名称、
    memory_gib与bf16_matmul布尔。若有可见GPU，会在每张卡分配BF16的[32,32]
    全1矩阵并做一次乘法（每元素应为32）；不支持BF16的设备可能直接报错，
    不是仅靠版本字符串推断可用性。发现nvidia-smi时还运行topo -m，将标准输出
    或失败stderr放入topology；无GPU时gpus=[]，不进行GPU矩阵测试。
    """
    p = argparse.ArgumentParser()
    p.add_argument("--output")
    a = p.parse_args()
    value = {"python": sys.version.split()[0], "platform": platform.platform(),
             "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
             "cuda_available": torch.cuda.is_available(), "gpus": []}
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        with torch.cuda.device(i):
            # [32,32]@[32,32]内积累加32个1，all归约成标量后.item()同步取回。
            x = torch.ones(32, 32, device=f"cuda:{i}", dtype=torch.bfloat16)
            ok = bool((x @ x == 32).all().item())
        value["gpus"].append({"id": i, "name": prop.name,
                              "memory_gib": prop.total_memory / 2**30, "bf16_matmul": ok})
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True)
        value["topology"] = result.stdout if result.returncode == 0 else result.stderr
    report(value, a.output)


if __name__ == "__main__":
    main()
