"""复用 ToyMoE 检查路由与丢分支；CPU 列表模拟专家并行的分发/逆置换。"""
import torch
from torch import nn

from llm_lab.moe import ToyMoE
from ._runner import run


def make_moe(capacity_factor=0.5):
    model = ToyMoE(dim=2, experts=2, topk=2, capacity_factor=capacity_factor)
    # 两个无偏置线性专家，E0(x)=x、E1(x)=3x，便于按项核对。
    model.experts = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(2)])
    with torch.no_grad():
        model.router.weight.copy_(torch.tensor([[1., 0.], [0., 0.]]))
        for factor, expert in zip((1., 3.), model.experts):
            expert.weight.copy_(factor*torch.eye(2))
    return model


def routing_demo():
    x = torch.tensor([[1., 1.], [2., 1.], [3., 1.], [4., 1.]])
    model = make_moe()
    y, aux, stats = model(x)
    # T=4,k=2,E=2,gamma=.5 => 每专家容量2；FIFO只保留token0、1。
    assert stats["capacity_per_expert"] == 2
    assert stats["assigned_routes"] == [4, 4] and stats["accepted_routes"] == [2, 2]
    assert stats["dropped_route_fraction"] == 0.5
    p = model.router(x).softmax(-1)
    ref = torch.zeros_like(x)
    ref[:2] = p[:2, :1]*x[:2]+p[:2, 1:]*3*x[:2]
    torch.testing.assert_close(y, ref)
    (y.sum()+0.01*aux).backward()
    assert model.router.weight.grad.norm() > 0
    # 一个 token 可丢多条分支；丢了4份，不等于丢了4个 token。
    assert (y.abs().sum(-1) == 0).sum().item() == 2
    return {**stats, "output": y.tolist(), "tokens_with_all_routes_dropped": 2,
            "router_gradient_norm": model.router.weight.grad.norm().item(),
            "scope": "复用全局 softmax 后 top-k 重归一化的 ToyMoE，FIFO 溢出，不是 V3 门控"}


def dispatch_reference(x, indices, weights, expert_scales, expert_to_rank, capacity=None):
    """CPU 模拟 all-to-all 元数据，不建立进程组、不测通信性能。

    x=[T,D], indices/weights=[T,K]。按目标 rank 和 expert 排序后，消息必须保留
    原 token、top-k 槽位，回程按这两个索引加权求和，不能直接沿发送顺序拼接。
    capacity 限制的是每专家路由份数，丢弃后不重新归一化剩余门值。
    """
    if x.ndim != 2 or indices.ndim != 2 or weights.shape != indices.shape or indices.shape[0] != len(x):
        raise ValueError("x=[T,D], indices/weights=[T,K]")
    if indices.dtype != torch.long or len(expert_to_rank) != len(expert_scales):
        raise ValueError("专家表长度一致，索引为long")
    if (indices < 0).any() or (indices >= len(expert_scales)).any():
        raise ValueError("专家索引越界")
    if any(len(set(row)) != len(row) for row in indices.tolist()):
        raise ValueError("同一token不可重复选择同一专家")
    if capacity is not None and capacity <= 0:
        raise ValueError("capacity>0")
    messages = []
    for token, row in enumerate(indices.tolist()):
        for slot, expert in enumerate(row):
            messages.append((expert_to_rank[expert], expert, token, slot))
    messages.sort()
    accepted = [0]*len(expert_scales)
    y = torch.zeros_like(x)
    for rank, expert, token, slot in messages:
        if capacity is not None and accepted[expert] >= capacity:
            continue
        accepted[expert] += 1
        result = expert_scales[expert]*x[token]
        # index_add 的标量版本，保留 autograd 路径；不用原地修改权重或输入。
        y = y.index_add(0, torch.tensor([token]), (result*weights[token, slot])[None])
    return y, messages, accepted


def ep_demo():
    x = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.]], dtype=torch.float64)
    indices = torch.tensor([[0, 2], [0, 1], [0, 3], [0, 1]])
    weights = torch.tensor([[0.75, 0.25]]*4, dtype=torch.float64, requires_grad=True)
    scales, placement = [1., 2., 3., 4.], [0, 0, 1, 1]
    y, messages, accepted = dispatch_reference(x, indices, weights, scales, placement)
    ref = torch.stack([sum(weights[t, s]*scales[e]*x[t] for s, e in enumerate(row))
                       for t, row in enumerate(indices.tolist())])
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), weights, retain_graph=True)[0],
                               torch.autograd.grad(ref.sum(), weights)[0])
    assert accepted == [4, 2, 1, 1]
    clipped, _, limited = dispatch_reference(x, indices, weights, scales, placement, capacity=2)
    assert limited == [2, 2, 1, 1] and not torch.equal(y, clipped)
    rank_load = [sum(n for n, rank in zip(accepted, placement) if rank == r) for r in (0, 1)]
    assert rank_load == [6, 2]
    # 假设所有输入源都在rank0；每条跨卡分支单独发D个数，再回传D个数。
    remote_routes = sum(rank != 0 for rank, *_ in messages)
    payload = 2*remote_routes*x.shape[-1]*x.element_size()
    assert remote_routes == 2 and payload == 64
    # DeepSeek 风格“选择偏置不进入混合权重”的单独算例，不混同 ToyMoE。
    affinity = torch.tensor([0.6, 0.3, 0.2], dtype=torch.float64)
    selected = (affinity+torch.tensor([0., 0., 0.2])).topk(2).indices
    mixing = affinity[selected]/affinity[selected].sum()
    assert selected.tolist() == [0, 2]
    torch.testing.assert_close(mixing, torch.tensor([0.75, 0.25], dtype=torch.float64))
    return {"expert_loads": accepted, "rank_loads": rank_load,
            "capacity2_accepted": limited, "dispatch_and_return_payload_bytes": payload,
            "biased_selection": selected.tolist(), "unbiased_mixing_weights": mixing.tolist(),
            "scope": "单进程元数据/代数模拟，未验证真实 all-to-all、热点等待或吞吐"}


if __name__ == "__main__":
    run({"routing": routing_demo, "ep": ep_demo})
