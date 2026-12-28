"""辅助算例：Scaling Law、奖励偏差、统计评测、语义 ID 约束、低精度更新。"""
import argparse
import math

import torch
from torch.nn import functional as F

from .common import report, seed_all


def scaling():
    """生成12个float64算力点并拟合已知loss floor的幂律，返回拟合参数字典。

    无参数；compute=[12]取10²..10⁶，合成loss=1.2+3*C**(-.25)。返回
    known_loss_floor、estimated_coefficient、estimated_exponent三个float及scope。
    不读真实训练记录、不随机采样/打印/写盘；floor未知时不能直接套本拟合。
    """
    compute = torch.logspace(2, 6, 12, dtype=torch.float64)
    floor, coefficient, exponent = 1.2, 3.0, 0.25
    loss = floor + coefficient * compute.pow(-exponent)
    x = torch.stack((torch.ones_like(compute), compute.log()), dim=1)
    # x=[12,2]每行[常数1,log(C)]，目标[12]为log(loss-floor)。
    # 最小二乘解[2]分别是log系数与负指数，不能对未减floor的loss直接取log拟合。
    intercept, slope = torch.linalg.lstsq(x, (loss - floor).log()).solution
    return {"known_loss_floor": floor, "estimated_coefficient": intercept.exp().item(),
            "estimated_exponent": -slope.item(),
            "scope": "已知loss floor的合成幂律拟合；真实训练需要多预算、多seed及独立验证"}


def auc(scores, labels):
    """用正负配对矩阵算AUROC，返回Python float而非可反传张量。

    scores为有限浮点分数[N]，labels为同设备同长度的0/1标签[N]张量；
    分数与标签约束由调用方保证，标签可用整数或bool，分数无需归一化。
    实现仅显式拒绝缺少正例或负例。分数越高越倾向正例，同分计半胜。
    例如正例2/1、负例1/0的4个配对得.875；显式矩阵用O(P*N_neg)内存。
    """
    positive, negative = scores[labels == 1], scores[labels == 0]
    if not positive.numel() or not negative.numel():
        raise ValueError("AUROC 需要同时有正例和负例")
    diff = positive[:, None] - negative[None, :]
    # [P,1]-[1,N_neg]广播成[P,N_neg]，mean覆盖全部正负配对而非样本均值。
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item()


def reward():
    """用200条交替正误标签演示长度混杂，并对一对相等分数求偏好损失梯度。

    无参数；会消耗当前PyTorch RNG生成train/audit长度[200]，本函数不自行设种子。
    chosen/rejected是可求导的[1]分数，backward只写这两个局部叶张量的grad。
    返回两种长度AUROC、同分pairwise_loss和两项梯度的float字段及scope；
    CLI先seed_all保证复现，不是训练好的奖励模型，也不打印或写盘。
    """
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
    """对n次二元试验中successes次成功返回95% Wilson区间[下界,上界]浮点列表。

    调用者须保证整数n>0、0<=successes<=n；本函数不另做参数校验，z固定1.96。
    区间描述单个通过率，不是两个模型差值的区间，无采样或外部副作用。
    """
    z = 1.96
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [center - half, center + half]


def pass_at_k(n, correct, k):
    """从n条候选不放回选k条，返回至少一条正确的概率float，无实际随机抽样。

    n/correct/k应为整数，须0<=correct<=n、1<=k<=n；先算全错组合数的补集。
    当错误候选少于k时必有正确，返回1.0；这不是验证器最终选中答案的准确率。
    """
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError("需要 0 <= correct <= n 且 1 <= k <= n")
    return 1 - math.comb(n - correct, k) / math.comb(n, k) if n - correct >= k else 1.0


def evaluation():
    """构造同100题的A/B二元结果，返回通过率区间、配对bootstrap差值与pass@4。

    无参数；a/b为[100]浮点结果，分别80/78个成功，b的位置用当前RNG打乱。
    返回成功数/n整数、两个长度2 Wilson区间、paired_difference浮点、
    paired_bootstrap_95长度2区间、pass_at_4_given_2_of_8_correct浮点及scope。
    消耗全局RNG但不自行设种子；只作CPU合成评测，不打印/写盘或调用真实模型。
    """
    a = torch.cat((torch.ones(80), torch.zeros(20)))
    b = torch.cat((torch.ones(78), torch.zeros(22)))[torch.randperm(100)]
    paired = a - b
    # 随机索引[3000,100]按“题”重采样，a/b差值必须共享同一题索引。
    # 取样后仍是[3000,100]，沿题维mean(1)得到3000个配对差值均值。
    samples = paired[torch.randint(100, (3000, 100))].mean(1)
    interval = torch.quantile(samples, torch.tensor([0.025, 0.975])).tolist()
    return {"model_a_successes": 80, "model_b_successes": 78, "n": 100,
            "a_wilson_95": wilson(80, 100), "b_wilson_95": wilson(78, 100),
            "paired_difference": paired.mean().item(), "paired_bootstrap_95": interval,
            "pass_at_4_given_2_of_8_correct": pass_at_k(8, 2, 4),
            "scope": "合成配对结果；置信区间依赖配对错误分布，单看80%和78%不能判断差异"}


def recommendation():
    """用3个手工三位商品ID对照自由贪心与合法前缀约束，返回解码轨迹字典。

    无参数；preference是[3位置,4候选]嵌套分数列表，不是概率或训练模型。
    返回catalog映射、无约束/约束的长度3 ID tuple、无约束合法bool、
    每步允许token的3个排序列表、最终商品名item和scope；无打印或随机副作用。
    """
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
    """比较一次1e-6更新的FP32主权重与BF16前向副本，无参数、不打印。

    主权重/梯度都为[1]张量，FP32的1-.001*.001会变化，但转BF16可能舍入回1。
    返回四个前后权重float、两个是否变化的bool及scope；不原位训练任何模型，
    也不能凭这个标量案例证明真实模型遗忘或异步漂移。
    """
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
    """解析--task，重设全局随机种子/线程并打印合成诊断字典；正常返回None。

    --output非空时另建目录并覆盖JSON文件；默认运行evaluation，不下载数据或模型。
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["scaling", "reward", "evaluation", "recommendation", "updates"],
                   default="evaluation")
    p.add_argument("--output")
    a = p.parse_args()
    seed_all()
    report(globals()[a.task](), a.output)


if __name__ == "__main__":
    main()
