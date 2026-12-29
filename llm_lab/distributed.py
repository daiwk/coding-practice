"""识别 torchrun 的进程信息，统一 CPU/Gloo 与 CUDA/NCCL 的初始化。"""
from dataclasses import dataclass
import os

import torch
import torch.distributed as dist

from .common import device_for


@dataclass(frozen=True)
class Runtime:
    """初始化后的只读进程身份；不保存模型、张量分片或通信句柄。

    device 是本进程运算设备；rank 是全局默认组编号，local_rank 只在本机编号；
    world_size 是默认组进程总数，backend 为 None 表示 single，否则是后端名。
    例如两机各4卡时第二机首进程可为 rank=4/local_rank=0，二者不可混用。
    """
    device: torch.device
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    backend: str | None = None

    @property
    def distributed(self):
        """返回 bool：是否选择了通信后端；world_size=1 的 DDP 也可为 True。"""
        return self.backend is not None


def initialize(strategy="single", device_name="auto", backend="auto"):
    """返回 Runtime，并在 ddp/fsdp 模式建立所有后续 collective 共用的默认组。

    strategy 为 single/ddp/fsdp，device_name 为 cpu/cuda/auto 等设备字符串，
    backend 为 auto/gloo/nccl。single 不建组；分布式从 torchrun 环境取
    RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT，CUDA 另按 LOCAL_RANK 绑卡。
    auto 对 CPU 选 Gloo、对 CUDA 选 NCCL；FSDP 在本项目必须用 CUDA。
    环境缺失、设备越界或后端不支持时抛 ValueError，建组错误由 PyTorch 抛出。
    不负责退出清理：调用者须在 finally 中 cleanup()。
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if strategy == "single":
        if world > 1:
            raise ValueError("torchrun 多进程须选择 --strategy ddp 或 fsdp")
        device = device_for(device_name)
        if device.type == "cuda":
            # device_for("auto")给出无编号的cuda，set_device需要显式逻辑编号。
            device = torch.device("cuda", 0 if device.index is None else device.index)
            torch.cuda.set_device(device)
        return Runtime(device)

    # 进程之间必须使用同一地址/端口会合；启动脚本会自动配置单机 rendezvous。
    required = ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    if any(key not in os.environ for key in required):
        raise ValueError("ddp/fsdp 请使用 bash scripts/launch.sh 或 python -m torch.distributed.run 启动")

    requested = device_for(device_name)
    if requested.type == "cuda":
        # LOCAL_RANK 是 CUDA_VISIBLE_DEVICES 过滤后的逻辑编号，不是物理 GPU ID。
        if requested.index is not None and world > 1:
            raise ValueError("多卡使用 --device cuda，通过 CUDA_VISIBLE_DEVICES 选择物理GPU")
        index = requested.index if world == 1 and requested.index is not None else local_rank
        if index >= torch.cuda.device_count():
            raise ValueError(f"GPU逻辑编号={index} 超出可见GPU数 {torch.cuda.device_count()}")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    else:
        device = requested
    if strategy == "fsdp" and device.type != "cuda":
        raise ValueError("本项目的 FSDP 需要 CUDA GPU；CPU 多进程使用 DDP/Gloo")
    chosen = ("nccl" if device.type == "cuda" else "gloo") if backend == "auto" else backend
    if chosen == "nccl" and (device.type != "cuda" or not dist.is_nccl_available()):
        raise ValueError("NCCL 需要支持 NCCL 的 CUDA PyTorch；CPU 请使用 --backend gloo")
    if chosen == "gloo" and not dist.is_gloo_available():
        raise ValueError("当前 PyTorch 未编译 Gloo 后端")

    # set_device 已绑好 local_rank；由首个 CUDA collective 延迟建通信器。
    # 部分 PyTorch 2.9.1 构建在 device_id 提前建组后，FSDP 生命周期结束仍
    # 报 NCCLUtils 未销毁通信器；保留公开 API 的延迟路径，不屏蔽警告。
    dist.init_process_group(chosen)
    return Runtime(device, rank, local_rank, world, chosen)


def cleanup():
    """销毁本进程默认组及注册子组，幂等；正常/异常finally共用，无额外barrier。

    不在异常路径加 collective（其他rank可能已经失败）；进程硬崩溃/网络挂死
    不可能由Python finally保证恢复。所有rank仍需运行自己的finally。
    """
    if dist.is_initialized():
        dist.destroy_process_group()
