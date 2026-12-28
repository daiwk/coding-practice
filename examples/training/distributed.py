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
    """默认进程组里将各rank的等形CPU张量x[L,*D]按rank顺序AG为[P*L,*D]。

    world=P须等于已初始化组大小；所有rank的dtype/形状相同，至少一维。
    不求和、不平均、不保持跨通信的autograd图；返回新张量。调用次序必须各rank一致。
    """
    parts = [torch.empty_like(x) for _ in range(world)]
    dist.all_gather(parts, x.contiguous())
    return torch.cat(parts, dim=0)


def collective_semantics(rank, world):
    """在已建默认Gloo组的两rank上验证求和与分片，rank只能为0/1、world=2。

    各rank造FP64[4]的arange+rank；AR后两卡均为[1,3,5,7]，RS后各留[2]，
    AG将这两个片拼回[4]而不再次求和。另用int64[2]验证A2A的源/目的顺序。
    返回字典含AR全量列表(长4)、RS/A2A本地列表(长2)和ring单rank发送B估算；
    通信真实，ring字节公式只是模型。失败由断言或进程组超时暴露。
    """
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
    rank/world要求已建两rank默认Gloo组。seed17生成CPU FP64：X/dY[3,4]、
    W1[4,8]、W2[8,4]；每rank持W1列片[4,4]、对应W2行片[4,4]。
    返回前向/dX最大绝对误差(float)及weight_gradients='passed'的字典；
    实际检查两片dW，不返回张量，也不执行优化器更新。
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
    # xx@a -> [3,4]局部隐藏通道；再@b -> [3,4]全输出通道的部分和。
    # 两张形状一样的输出必须求和，不是拼接或平均，否则少了其他隐藏通道贡献。
    actual = local.detach().clone()
    dist.all_reduce(actual)
    torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-12)
    local.backward(dy)
    # dy是完整输出的同一份上游梯度[3,4]；dW留在各自片上，dX[3,4]需加各片贡献。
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
    rank/world为默认Gloo组的0/1和2；seed19构造FP64 X[6,4]、W[4,4]。
    返回local_shape=[3,4]、本地96B/复制192B及通过标记，不返回激活或反向梯度。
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
    # AG前每卡LN[3,4]，AG后[6,4]；通道切片[6,2]@[2,4] -> [6,4]部分和。
    # RS沿token轴切分，先跨rank求和再取各自[3,4]，不是把局部LN的hidden切半。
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
    rank/world为已建两rank默认组。seed23给全局FP64 Q/K/V[6,4]作对照；
    本地Q[3,4]不移动，KV缓冲[2,3,4]首轴区分K和V，逐轮发给右邻居、收左邻居。
    返回访问块数2、当地可见配对数(6或15)、最大误差及范围说明，不返回输出张量。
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
        # scores/p为[3,3]，按key轴sum得l[3]，p@V[3,4]得u[3,4]；
        # 每轮更新同一套在线统计，不能对各块softmax结果简单平均。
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
    只支持已建默认组的rank0/1、world=2；seed29生成all_x[2,4,4]，轴为
    rank/本地token/hidden；weights[4,4,4]轴为专家/输入hidden/输出hidden。
    routes[4,2]指定四个本地token的两个专家，gates[2]=[.75,.25]。
    返回分配计数(长4)、本rank发送分段(长2)、远端输入B、误差和丢弃数0的字典。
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
    # 每个本地token复制两次，共send[8,7]：前4项hidden，后3项token号/专家号/gate。
    # 先按目标rank排好包；count不同时，必须先A2A交换每个目的的包数再分配接收缓冲。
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
    # 返回的[8,4]仍按send次序，对每行乘[8,1]gate，再按token号归并成[4,4]。
    # 若覆盖赋值而非index_add，同一token只会留下最后一个专家的贡献。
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
    rank/world为已建两rank默认组。seed31构造X[6,4]、target[6,2]、W[4,2]，
    本地持扁平参数片[4]；AG成[8]再reshape[4,2]，临时参与本rank数据反传。
    返回每rank参数/Adam矩元素数、全局分母12、正确更新误差、错误均值梯度误差；
    全量参考与临时参数都在进程内，不能用本函数进程内存声称FSDP显存节省。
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
    # whole.grad本rank[4,2]是局部loss求和的梯度；RS对扁平[8]求和后取[4]。
    # 必须除全局target元素数6*2=12，而非本地4/8或world=2，才等价全局MSE均值。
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
    """spawn子进程入口：按rank/world和FileStore URI建40秒超时的默认CPU/Gloo组。

    case是CASES键，函数在所有rank上执行同一案例；向output_dir写本rank.json，
    正常返回None。案例断言/通信错误向父进程传播；finally销毁组，避免残留状态。
    """
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=world, timeout=timedelta(seconds=40))
    try:
        result = CASES[case](rank, world)
        Path(output_dir, f"{rank}.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def run(case):
    """接收CASES中的案例名，启动两个本机CPU进程，返回按rank排序的长度2字典列表。

    临时FileStore URI避免占用固定会合端口；实际Gloo仍需本机进程能互联。
    子进程写临时JSON，父进程读取后清理目录；任一子进程异常会由spawn抛出，
    不静默跳过为通过。不会初始化CUDA，也不测NCCL带宽。
    """
    with tempfile.TemporaryDirectory(prefix="training-gloo-") as tmp:
        rendezvous = Path(tmp, "store").as_uri()
        mp.spawn(_worker, args=(2, rendezvous, case, tmp), nprocs=2, join=True)
        return [json.loads(Path(tmp, f"{r}.json").read_text()) for r in range(2)]


def main():
    """解析必填--case并打印两个rank的结果JSON，返回None；错误案例名在建组前退出2。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    print(json.dumps(run(parser.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
