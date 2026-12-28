"""辅助算例：Scaling Law、奖励偏差、统计评测、语义 ID 约束、低精度更新。"""
import argparse
import math

import torch
from torch.nn import functional as F

from .common import report, seed_all


def scaling():
    compute = torch.logspace(2, 6, 12, dtype=torch.float64)
    floor, coefficient, exponent = 1.2, 3.0, 0.25
    loss = floor + coefficient * compute.pow(-exponent)
    x = torch.stack((torch.ones_like(compute), compute.log()), dim=1)
    intercept, slope = torch.linalg.lstsq(x, (loss - floor).log()).solution
    return {"known_loss_floor": floor, "estimated_coefficient": intercept.exp().item(),
            "estimated_exponent": -slope.item(),
            "scope": "已知loss floor的合成幂律拟合；真实训练需要多预算、多seed及独立验证"}


def auc(scores, labels):
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not positive.numel() or not negative.numel():
        raise ValueError("AUROC 需要同时有正例和负例")
    diff = positive[:, None] - negative[None, :]
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item()


def reward():
    labels = torch.arange(200) % 2
    # 训练集里长度与正误相关，换成平衡长度的审计集后关联消失。
    train_length = labels.float() * 5 + torch.rand(200)
    audit_length = torch.rand(200)
    chosen, rejected = torch.tensor([0.0], requires_grad=True), torch.tensor([0.0], requires_grad=True)
    loss = -F.logsigmoid(chosen - rejected).mean()
    loss.backward()
    return {"length_only_train_auroc": auc(train_length, labels),
            "length_only_balanced_audit_auroc": auc(audit_length, labels),
            "pairwise_loss_at_equal_scores": loss.item(),
            "chosen_gradient": chosen.grad.item(), "rejected_gradient": rejected.grad.item(),
            "scope": "可控长度混杂算例；不是训练好的文本奖励模型"}


def wilson(successes, n):
    z = 1.96
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [center - half, center + half]


def pass_at_k(n, correct, k):
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError("需要 0 <= correct <= n 且 1 <= k <= n")
    return 1 - math.comb(n - correct, k) / math.comb(n, k) if n - correct >= k else 1.0


def evaluation():
    a = torch.cat((torch.ones(80), torch.zeros(20)))
    b = torch.cat((torch.ones(78), torch.zeros(22)))[torch.randperm(100)]
    paired = a - b
    samples = paired[torch.randint(100, (3000, 100))].mean(1)
    interval = torch.quantile(samples, torch.tensor([0.025, 0.975])).tolist()
    return {"model_a_successes": 80, "model_b_successes": 78, "n": 100,
            "a_wilson_95": wilson(80, 100), "b_wilson_95": wilson(78, 100),
            "paired_difference": paired.mean().item(), "paired_bootstrap_95": interval,
            "pass_at_4_given_2_of_8_correct": pass_at_k(8, 2, 4),
            "scope": "合成配对结果；置信区间依赖配对错误分布，单看80%和78%不能判断差异"}


def recommendation():
    catalog = {"camera": (1, 0, 1), "lens": (1, 0, 2), "tripod": (2, 1, 0)}
    preference = [[0.0, 2.0, 1.0, 5.0], [2.0, 1.0, 0.0, 4.0], [0.0, 1.0, 2.0, 5.0]]
    unconstrained = tuple(max(range(4), key=lambda t: scores[t]) for scores in preference)
    prefix = ()
    allowed_trace = []
    for step in range(3):
        allowed = {ids[step] for ids in catalog.values() if ids[:step] == prefix}
        allowed_trace.append(sorted(allowed))
        token = max(allowed, key=lambda t: preference[step][t])
        prefix += (token,)
    return {"catalog": catalog, "unconstrained_id": unconstrained,
            "unconstrained_valid": unconstrained in catalog.values(),
            "allowed_tokens_per_step": allowed_trace, "constrained_id": prefix,
            "item": next(item for item, ids in catalog.items() if ids == prefix),
            "scope": "手工语义ID与前缀约束解码；无RQ-VAE训练、用户模型或线上推荐评测"}


def updates():
    master = torch.tensor([1.0], dtype=torch.float32)
    gradient, lr = torch.tensor([0.001]), 0.001
    before = master.to(torch.bfloat16)
    after_master = master - lr * gradient
    after = after_master.to(torch.bfloat16)
    return {"fp32_before": master.item(), "fp32_after": after_master.item(),
            "bf16_before": before.item(), "bf16_after": after.item(),
            "master_changed": bool(torch.any(master != after_master)),
            "forward_weight_changed": bool(torch.any(before != after)),
            "scope": "主权重更新小于BF16量化步长的算例；不证明真实模型遗忘或异步漂移"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["scaling", "reward", "evaluation", "recommendation", "updates"],
                   default="evaluation")
    p.add_argument("--output")
    a = p.parse_args()
    seed_all()
    report(globals()[a.task](), a.output)


if __name__ == "__main__":
    main()
