"""B6：本地 Top-k MoE，暴露容量、丢 token 和负载均衡；不含跨卡专家派发。"""
import argparse
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import device_for, report, seed_all


class ToyMoE(nn.Module):
    def __init__(self, dim=64, experts=4, topk=2, capacity_factor=1.25):
        super().__init__()
        if not 1 <= topk <= experts or capacity_factor <= 0:
            raise ValueError("1 <= topk <= experts；capacity_factor > 0")
        self.router = nn.Linear(dim, experts, bias=False)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(),
                                                   nn.Linear(2 * dim, dim)) for _ in range(experts)])
        self.topk, self.capacity_factor = topk, capacity_factor

    def forward(self, x):
        # x=[token数,D]；先对所有专家softmax，再只保留每个token的top-k路由。
        probs = self.router(x).float().softmax(-1)
        weights, indices = probs.topk(self.topk, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        # 平均每专家应接收T*k/E条路由，capacity_factor为这一下界留余量。
        capacity = math.ceil(self.capacity_factor * x.size(0) * self.topk / len(self.experts))
        output = torch.zeros_like(x)
        assigned, accepted = [], []
        for expert_id, expert in enumerate(self.experts):
            token, slot = torch.where(indices == expert_id)
            # token是输入行号，slot是它在top-k中的位置；同一token可去多个专家。
            assigned.append(token.numel())
            # 为教学使用确定性 FIFO；生产实现需明确溢出策略。
            token, slot = token[:capacity], slot[:capacity]
            accepted.append(token.numel())
            if token.numel():
                # index_add把各专家的加权结果聚回原token，多条路由贡献相加。
                output = output.index_add(0, token, expert(x[token]) * weights[token, slot, None].to(x.dtype))
        f = F.one_hot(indices[:, 0], len(self.experts)).float().mean(0)
        # top-1负载占比f乘平均路由概率P；硬计数不求导，梯度通过P传到router。
        auxiliary = len(self.experts) * (f * probs.mean(0)).sum()
        return output, auxiliary, {"capacity_per_expert": capacity, "assigned_routes": assigned,
                                   "accepted_routes": accepted,
                                   "dropped_route_fraction": 1 - sum(accepted) / sum(assigned)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--capacity-factor", type=float, default=1.25)
    p.add_argument("--collapse", action="store_true", help="构造所有 token 路由到同一个专家")
    p.add_argument("--output")
    a = p.parse_args()
    seed_all()
    d = device_for(a.device)
    model = ToyMoE(capacity_factor=a.capacity_factor).to(d)
    x = torch.randn(128, 64, device=d)
    if a.collapse:
        x[:, 0] = 10
        with torch.no_grad():
            model.router.weight.zero_()
            model.router.weight[0, 0] = 1
    y, aux, stats = model(x)
    (y.square().mean() + 0.01 * aux).backward()
    assert model.router.weight.grad is not None
    report({**stats, "auxiliary_loss": aux.item(), "router_gradient_norm":
            model.router.weight.grad.norm().item(), "scope": "单卡路由机制，尚未实现 EP all-to-all"}, a.output)


if __name__ == "__main__":
    main()
