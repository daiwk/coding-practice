"""B5：实测 NCCL 集合通信，并对照列并行 + 行并行 FFN 的前向结果。"""
import argparse
import os
import time

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .common import report, seed_all


def main():
    """torchrun 启动的 GPU/NCCL CLI，全部 rank 用默认进程组验证并计时，返回 None。

    --mib 是每 rank 输入消息的 MiB，--repeats 为稳态重复次数；先5次预热。
    验证 [1] 标量求和、[4P] 梯度式求和分片为 [4] 再拼回，以及 FFN 前向；
    P=world_size。rank0 打印/可选写 JSON，tp_max_error 检查数值而非梯度。
    algorithm_GB_per_second 用输入字节/最慢rank秒数；ring_equivalent_bus 再乘
    2(P-1)/P，不是实测物理链路额定值。须可用 CUDA/NCCL，不提供CPU回退；
    --help 在初始化前退出；无论验证/计时是否成功，已建组后都会 finally 清理。
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mib", type=int, default=16)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--output")
    a = p.parse_args()
    if a.mib <= 0 or a.repeats <= 0:
        p.error("mib/repeats > 0")
    local = int(os.environ.get("LOCAL_RANK", "0"))
    # torchrun的LOCAL_RANK只用于绑定本机GPU；RANK标识通信组中的全局副本。
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        seed_all(42)
        summed = torch.tensor([rank + 1.0], device=device)
        # all-reduce让每个rank都拿到完整求和结果。
        dist.all_reduce(summed)
        assert summed.item() == world * (world + 1) / 2
        whole = torch.arange(world * 4, device=device, dtype=torch.float32)
        shard = torch.empty(4, device=device)
        # reduce-scatter先求和再均匀分片；all-gather重新拼成完整向量。
        # 每卡的 whole 都是同一个 [4P]，所以归约是 whole*P，不是取平均。
        # RS 后 rank r 只拿 [4r:4r+4]；AG 的 P 个 [4] 按 rank 顺序拼回 [4P]。
        dist.reduce_scatter_tensor(shard, whole)
        gathered = [torch.empty_like(shard) for _ in range(world)]
        dist.all_gather(gathered, shard)
        torch.testing.assert_close(torch.cat(gathered), whole * world)
        # 同一组初始张量。真实大模型不会在每卡保留下面的完整 W。
        x = torch.randn(16, 64, device=device)
        hidden = world * 32
        w1, w2 = torch.randn(64, hidden, device=device), torch.randn(hidden, 64, device=device)
        sl = slice(rank * 32, (rank + 1) * 32)
        # W1按输出通道列切，W2按对应输入通道行切；局部FFN最后只需求和。
        # x[16,64] @ W1片[64,32] -> [16,32]，SiLU逐元素不需要跨卡；
        # 再乘 W2片[32,64] -> [16,64]。AR 汇总不同隐藏通道的贡献，不除P。
        partial = F.silu(x @ w1[:, sl]) @ w2[sl]
        dist.all_reduce(partial)
        reference = F.silu(x @ w1) @ w2
        torch.testing.assert_close(partial, reference, atol=2e-4, rtol=2e-4)
        data = torch.zeros(a.mib * 2**20 // 4, device=device)
        for _ in range(5):
            dist.all_reduce(data)
        dist.barrier()
        # 统一开始时间，取最慢rank的耗时，避免只测rank0就高估带宽。
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(a.repeats):
            dist.all_reduce(data)
        torch.cuda.synchronize()
        seconds = torch.tensor((time.perf_counter() - start) / a.repeats, device=device)
        dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
        if rank == 0:
            bandwidth = data.numel() * data.element_size() / seconds.item() / 1e9
            report({"world_size": world, "all_reduce": "passed",
                    "reduce_scatter_all_gather": "passed", "tp_ffn_forward": "passed",
                    "tp_max_error": (partial - reference).abs().max().item(),
                    "message_mib": a.mib, "all_reduce_ms": seconds.item() * 1000,
                    "algorithm_GB_per_second": bandwidth,
                    "ring_equivalent_bus_GB_per_second": bandwidth * 2 * (world - 1) / world,
                    "scope": "TP 教学版仅验证前向；带宽是本次消息大小实测，非链路额定值"}, a.output)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
