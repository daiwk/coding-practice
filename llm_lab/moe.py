"""B6：本地 Top-k MoE，暴露容量、丢 token 和负载均衡；不含跨卡专家派发。"""
import argparse
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import device_for, report, seed_all


class ToyMoE(nn.Module):
    """单设备等宽专家网络，用每token Top-k路由观察负载和容量丢弃，不做跨卡通信。

    router将D维token投影到E个专家分数；experts是E个D→2D→D的SiLU前馈网，
    topk记录每token选几位专家，capacity_factor决定每专家最多收多少条路由。
    没有共享专家或持久KV状态；权重是可训练nn.Parameter，统计在每次forward重算。
    """

    def __init__(self, dim=64, experts=4, topk=2, capacity_factor=1.25):
        """按D=dim、E=experts创建路由/专家参数；要求1<=topk<=E、容量因子>0。

        dim/experts应为正整数；默认D=64、E=4、k=2。构造会消耗PyTorch全局
        随机数初始化线性权重，默认在CPU，后续可用.to迁移；无返回值。
        """
        super().__init__()
        if not 1 <= topk <= experts or capacity_factor <= 0:
            raise ValueError("1 <= topk <= experts；capacity_factor > 0")
        self.router = nn.Linear(dim, experts, bias=False)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(),
                                                   nn.Linear(2 * dim, dim)) for _ in range(experts)])
        self.topk, self.capacity_factor = topk, capacity_factor

    def forward(self, x):
        """对非空token矩阵x=[T,D]做派发/专家计算/加权聚合，可反向传播。

        x为与模型同设备、兼容dtype的浮点张量，D须等于构造宽度；不接受
        未展平的[B,L,D]。返回(output,auxiliary,stats)：output=[T,D]且同x的
        dtype，auxiliary为float32零维负载损失；stats含每专家容量int、
        assigned_routes/accepted_routes两个长E整数列表、丢弃路由比例float。
        丢弃按路由条数而非完整token计，某token的部分路由可保留；容量截断后
        不再对幸存权重归一化，因此丢弃可能缩小输出。仅构建计算图，不做更新。
        """
        # x=[token数,D]；先对所有专家softmax，再只保留每个token的top-k路由。
        probs = self.router(x).float().softmax(-1)
        weights, indices = probs.topk(self.topk, dim=-1)
        # probs=[T,E]是全专家分布，weights/indices=[T,k]按选中分数降序。
        # 分母[T,1]仅在每token的k条路由间广播，不能沿token维把不同token混平均。
        weights = weights / weights.sum(-1, keepdim=True)
        # 平均每专家应接收T*k/E条路由，capacity_factor为这一下界留余量。
        capacity = math.ceil(self.capacity_factor * x.size(0) * self.topk / len(self.experts))
        output = torch.zeros_like(x)
        assigned, accepted = [], []
        for expert_id, expert in enumerate(self.experts):
            token, slot = torch.where(indices == expert_id)
            # token是输入行号，slot是它在top-k中的位置；同一token可去多个专家。
            # 二者为等长[N_e]整型向量，按token行/slot列扫描；这就是下方FIFO顺序。
            assigned.append(token.numel())
            # 为教学使用确定性 FIFO；生产实现需明确溢出策略。
            token, slot = token[:capacity], slot[:capacity]
            accepted.append(token.numel())
            if token.numel():
                # index_add把各专家的加权结果聚回原token，多条路由贡献相加。
                # expert(x[token])=[N_e,D]，weights[token,slot,None]=[N_e,1]，
                # 广播时每条路由共用一个权重；index_add沿第0维归回[T,D]原行号。
                output = output.index_add(0, token, expert(x[token]) * weights[token, slot, None].to(x.dtype))
        f = F.one_hot(indices[:, 0], len(self.experts)).float().mean(0)
        # one_hot=[T,E]，沿token维mean成[E]；probs.mean(0)也是[E]。
        # f统计截断前top-1分派，而非实际接收负载；top-k辅助项这里做了教学简化。
        # top-1负载占比f乘平均路由概率P；硬计数不求导，梯度通过P传到router。
        auxiliary = len(self.experts) * (f * probs.mean(0)).sum()
        return output, auxiliary, {"capacity_per_expert": capacity, "assigned_routes": assigned,
                                   "accepted_routes": accepted,
                                   "dropped_route_fraction": 1 - sum(accepted) / sum(assigned)}


def main():
    """解析CLI，生成seed42的[128,64]输入并做一次前向/反向，打印统计JSON，返回None。

    --collapse把第一通道放大并只留专家0的一条路由投影，制造热点；不做优化器步。
    --device默认auto，--output非空时还会创建/覆盖报告文件；全局RNG/线程数
    经seed_all重设。容量因子.5的拥塞例容量32、丢弃路由比例.75，不是吞吐基准。
    """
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
