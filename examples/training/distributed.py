"""两个 CPU/Gloo 进程的真实通信；仅用小张量验证布局，不测 NCCL 带宽。"""
import argparse
from datetime import timedelta
import json
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from .kernels import dense_attention


def gather(x, world):
    parts = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(parts, x.contiguous())
    return torch.cat(parts, dim=0)


def collective_semantics(rank, world):
    """RS 保留归约结果的本地片；AG 只是拼接，不能替代求和。"""
    x = torch.arange(4, dtype=torch.float64) + rank
    all_sum = x.clone()
    dist.all_reduce(all_sum)
    shard = torch.empty(4 // world, dtype=x.dtype)
    dist.reduce_scatter_tensor(shard, x)
    restored = gather(shard, world)
    torch.testing.assert_close(restored, all_sum)
    assert all_sum.tolist() == [1, 3, 5, 7]
    # 每个源发往每个目的的数都不同，避免全零输入掩盖 AllToAll 次序错误。
    send = torch.tensor([rank * 10 + dst for dst in range(world)])
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    assert recv.tolist() == [src * 10 + rank for src in range(world)]
    return {"all_reduce": all_sum.tolist(), "reduce_scatter_local": shard.tolist(),
            "all_to_all_local": recv.tolist(),
            "ring_sent_bytes_per_rank": 2 * (world - 1) / world * x.numel() * x.element_size()}


def tensor_parallel(rank, world):
    """列切 W1[H,2H]，行切 W2[2H,H]。输出和输入梯度是部分和，要 AR。

    这里完整权重仅作为测试 fixture；真实 TP 不在每卡保留全量参考。
    dist 不参与 autograd，显式传入输出梯度，并手动合并 dX。
    """
    torch.manual_seed(17)
    x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
    dy = torch.randn(3, 4, dtype=torch.float64)
    ref = F.silu(x @ w1) @ w2
    ref.backward(dy)
    width = 8 // world
    sl = slice(rank * width, (rank + 1) * width)
    xx = x.detach().clone().requires_grad_()
    a = w1.detach()[:, sl].clone().requires_grad_()
    b = w2.detach()[sl].clone().requires_grad_()
    local = F.silu(xx @ a) @ b
    actual = local.detach().clone()
    dist.all_reduce(actual)
    torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-12)
    local.backward(dy)
    dist.all_reduce(xx.grad)
    torch.testing.assert_close(xx.grad, x.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(a.grad, w1.grad[:, sl], atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(b.grad, w2.grad[sl], atol=1e-12, rtol=1e-12)
    # 反例：局部输出形状虽正确，却缺另一半通道贡献。
    assert not torch.allclose(local, ref)
    return {"forward_max_error": float((actual - ref.detach()).abs().max()),
            "dx_max_error": float((xx.grad - x.grad).abs().max()), "weight_gradients": "passed"}


def sequence_parallel(rank, world):
    """SP 沿 token 切，LN 在完整 hidden 上算；跨通道的线性层前 AG。

    每卡算线性层的输入通道部分和，RS 同时归约并恢复 token 分片。
    这个小组合展示布局往返，不声称实现了完整 Megatron Transformer。
    """
    torch.manual_seed(19)
    x = torch.randn(6, 4, dtype=torch.float64)
    w = torch.randn(4, 4, dtype=torch.float64)
    local = x.chunk(world, dim=0)[rank].contiguous()
    norm = F.layer_norm(local, (4,))
    full = gather(norm, world)
    torch.testing.assert_close(full, F.layer_norm(x, (4,)))
    h = slice(rank * 2, (rank + 1) * 2)
    partial = (full[:, h] @ w[h]).contiguous()
    result = torch.empty_like(local)
    dist.reduce_scatter_tensor(result, partial)
    expected = (F.layer_norm(x, (4,)) @ w).chunk(world, dim=0)[rank]
    torch.testing.assert_close(result, expected)
    wrong = torch.cat([F.layer_norm(z, (2,)) for z in local.chunk(2, dim=-1)], dim=-1)
    assert not torch.allclose(norm, wrong)
    return {"local_shape": list(local.shape), "local_activation_bytes": local.numel() * 8,
            "replicated_activation_bytes": x.numel() * 8, "layout_roundtrip": "passed"}


def context_ring(rank, world):
    """Q 留在本 rank；KV 经真实 P2P 环传。每行维护同刻度 m/l/u。

    计算使用全局因果位置。连续分块使 rank0 的许多远端块全不可见，
    不能对这种块计算 exp(-inf-(-inf))。这也是必要的边界测试。
    """
    torch.manual_seed(23)
    q, k, v = [torch.randn(6, 4, dtype=torch.float64) for _ in range(3)]
    size = 6 // world
    local_q = q.chunk(world)[rank]
    kv = torch.stack([k.chunk(world)[rank], v.chunk(world)[rank]]).contiguous()
    m = torch.full((size,), -torch.inf, dtype=q.dtype)
    l, u = torch.zeros(size, dtype=q.dtype), torch.zeros_like(local_q)
    visible_pairs = 0
    for step in range(world):
        owner = (rank - step) % world
        scores = local_q @ kv[0].T / 2  # sqrt(head_dim=4)
        visible = (torch.arange(size) + rank * size)[:, None] >= (torch.arange(size) + owner * size)[None, :]
        visible_pairs += int(visible.sum())
        scores = scores.masked_fill(~visible, -torch.inf)
        new_m = torch.maximum(m, scores.max(dim=-1).values)
        safe = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
        alpha = torch.where(torch.isfinite(m), (m - safe).exp(), torch.zeros_like(m))
        p = (scores - safe[:, None]).exp()
        l, u = alpha * l + p.sum(-1), alpha[:, None] * u + p @ kv[1]
        m = new_m
        if step < world - 1:
            incoming = torch.empty_like(kv)
            requests = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, kv, (rank + 1) % world),
                dist.P2POp(dist.irecv, incoming, (rank - 1) % world)])
            for request in requests:
                request.wait()
            kv = incoming
    result = u / l[:, None]
    ref = dense_attention(q, k, v, causal=True).chunk(world)[rank]
    torch.testing.assert_close(result, ref, rtol=1e-12, atol=1e-12)
    return {"visited_kv_blocks": world, "visible_pairs": visible_pairs,
            "max_error": float((result - ref).abs().max()), "scope": "真实 CPU 环通信，不测 GPU 重叠"}


def expert_dispatch(rank, world):
    """Top-2 dropless：按目的 rank 排包 -> 变长 A2A -> 专家 -> 逆交换 -> 加权合并。

    专家 e 归 e//2 所有。包携带 token 下标和专家号；返回时保留原包次序，
    才能按 token index_add。多路由不是拼接，而是同 token 的贡献求和。
    """
    torch.manual_seed(29)
    all_x = torch.randn(world, 4, 4, dtype=torch.float64)
    weights = torch.randn(4, 4, 4, dtype=torch.float64)
    # 有意倾斜到 expert0，同时保证两个源的消息尺寸不同。
    routes = [torch.tensor([[0, 1], [0, 2], [0, 1], [0, 3]]),
              torch.tensor([[2, 3], [0, 2], [2, 3], [1, 2]])][rank]
    gates = torch.tensor([.75, .25], dtype=torch.float64)
    records, counts = [], []
    for dst in range(world):
        count = 0
        for token in range(4):
            for choice in range(2):
                expert = int(routes[token, choice])
                if expert // 2 == dst:
                    records.append(torch.cat([all_x[rank, token], torch.tensor([token, expert, gates[choice]], dtype=torch.float64)]))
                    count += 1
        counts.append(count)
    send = torch.stack(records)
    send_counts = torch.tensor(counts)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    incoming_counts = recv_counts.tolist()
    received = torch.empty(sum(incoming_counts), 7, dtype=torch.float64)
    dist.all_to_all_single(received, send, incoming_counts, counts)
    expert_ids = received[:, 5].long()
    assert ((expert_ids // 2) == rank).all()
    outputs = torch.stack([row[:4] @ weights[int(row[5])] for row in received])
    returned = torch.empty(len(send), 4, dtype=torch.float64)
    # 原先接收的源分段直接变成返回目的分段，split sizes 要对调。
    dist.all_to_all_single(returned, outputs, counts, incoming_counts)
    result = torch.zeros(4, 4, dtype=torch.float64)
    result.index_add_(0, send[:, 4].long(), returned * send[:, 6:7])
    ref = torch.stack([sum(gates[c] * (all_x[rank, t] @ weights[routes[t, c]]) for c in range(2)) for t in range(4)])
    torch.testing.assert_close(result, ref, atol=1e-12, rtol=1e-12)
    local_counts = torch.bincount(expert_ids, minlength=4)
    dist.all_reduce(local_counts)
    assert local_counts.sum().item() == 16
    return {"expert_assignments": local_counts.tolist(), "sent_splits": counts,
            "remote_input_bytes": counts[1-rank] * 4 * 8,
            "max_error": float((result - ref).abs().max()), "dropped_assignments": 0}


def sharded_adam(rank, world):
    """全分片语义的手写实验，不调用/冒充 FSDP：AG 参数、RS 梯度、分片 Adam。

    rank0 两个样本、rank1 四个样本。先归约 loss 的和，再除全局元素数，
    否则简单平均两个 local mean 会把小 batch 样本加倍加权。
    """
    torch.manual_seed(31)
    x, target = torch.randn(6, 4, dtype=torch.float64), torch.randn(6, 2, dtype=torch.float64)
    initial = torch.randn(4, 2, dtype=torch.float64)
    ref = initial.clone().requires_grad_()
    full_optimizer = torch.optim.Adam([ref], lr=.01)
    F.mse_loss(x @ ref, target).backward()
    full_optimizer.step()
    param = initial.flatten().chunk(world)[rank].clone().requires_grad_()
    optimizer = torch.optim.Adam([param], lr=.01)
    whole = gather(param.detach(), world).reshape(4, 2).requires_grad_()
    sl = slice(0, 2) if rank == 0 else slice(2, 6)
    loss_sum = F.mse_loss(x[sl] @ whole, target[sl], reduction="sum")
    loss_sum.backward()
    grad_shard = torch.empty_like(param)
    dist.reduce_scatter_tensor(grad_shard, whole.grad.flatten().contiguous())
    param.grad = grad_shard / target.numel()
    # 反例也使用真实通信：先各自除本地元素数，再平均 rank，会错误改变权重。
    wrong_mean = whole.grad.flatten() / target[sl].numel()
    dist.all_reduce(wrong_mean)
    wrong_mean /= world
    global_gradient = gather(param.grad, world)
    assert not torch.allclose(wrong_mean, global_gradient)
    optimizer.step()
    actual = gather(param.detach(), world).reshape_as(ref)
    torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-12)
    state = optimizer.state[param]
    assert state["exp_avg"].numel() == 4
    return {"parameters_per_rank": param.numel(), "adam_moment_elements_per_rank": 8,
            "global_loss_denominator": target.numel(),
            "optimizer_step_max_error": float((actual - ref.detach()).abs().max()),
            "wrong_rank_mean_gradient_max_error": float((wrong_mean - global_gradient).abs().max()),
            "scope": "FP64 语义验证；临时全量参数和参考不计入常驻分片节省"}


CASES = {"collectives": collective_semantics, "tensor": tensor_parallel,
         "sequence": sequence_parallel, "context": context_ring,
         "expert": expert_dispatch, "sharding": sharded_adam}


def _worker(rank, world, rendezvous, case, output_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=world, timeout=timedelta(seconds=40))
    try:
        result = CASES[case](rank, world)
        Path(output_dir, f"{rank}.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def run(case):
    """FileStore 避免占用固定 rendezvous TCP 端口；通信只在本机 CPU。"""
    with tempfile.TemporaryDirectory(prefix="training-gloo-") as tmp:
        rendezvous = Path(tmp, "store").as_uri()
        mp.spawn(_worker, args=(2, rendezvous, case, tmp), nprocs=2, join=True)
        return [json.loads(Path(tmp, f"{r}.json").read_text()) for r in range(2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    print(json.dumps(run(parser.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
