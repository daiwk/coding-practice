import argparse
import platform
import shutil
import subprocess
import sys

import torch

from .common import report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output")
    a = p.parse_args()
    value = {"python": sys.version.split()[0], "platform": platform.platform(),
             "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
             "cuda_available": torch.cuda.is_available(), "gpus": []}
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        with torch.cuda.device(i):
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
