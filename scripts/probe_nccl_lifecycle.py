"""定位 NCCL eager初始化/FSDP首次前向的退出警告；仅诊断，不过滤stderr。

使用torchrun --nproc-per-node=2启动；需获配空闲GPU。--eager重现旧路径，
默认延迟建组是项目采用的公开兼容路径；不访问PyTorch私有组/通信器API。
"""
import argparse
import gc
import os

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


def main():
    """CLI配置 -> None：CUDA x[2,4]、Linear/FSDP y[2,4]，finally销毁组。

    collective只做all_reduce；wrap只包装；forward含首次前向；backward再反传。
    --release-model额外先del/gc用于排除仅Python模型引用未释放的解释。
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("collective", "wrap", "forward", "backward"), default="forward")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--release-model", action="store_true")
    a = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", **({"device_id": device} if a.eager else {}))
    try:
        x = torch.ones(2, 4, device=device)
        if a.stage == "collective":
            dist.all_reduce(x)
            assert (x == dist.get_world_size()).all()
        else:
            model = FSDP(torch.nn.Linear(4, 4).to(device), device_id=device, use_orig_params=True)
            if a.stage in ("forward", "backward"):
                y = model(x)
                if a.stage == "backward":
                    y.sum().backward()
                if a.release_model:
                    del y
            if a.release_model:
                del model
                gc.collect()
    finally:
        dist.destroy_process_group()
    print(f"local_rank={rank}, stage={a.stage}, eager={a.eager}, initialized={dist.is_initialized()}", flush=True)


if __name__ == "__main__":
    main()
