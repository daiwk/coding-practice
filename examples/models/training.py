"""MTP标签对齐、R1组内奖励信号、DAPO分母；不是完整模型训练复现。"""

import argparse
import itertools
import json
import math

import torch
from torch.nn import functional as F

from llm_lab.posttrain import group_advantages


def mtp_loss(logits_by_distance, tokens, documents, auxiliary_weight=.2):
    """各预测距离提供一个[B,T,V] logits，主距离为1，其余距离为2、3……。

    tokens/documents=[B,T]；documents=-1是padding，其余为文档段标记。
    训练标签取 tokens[:,h:]，预测取 logits[:,:-h]，两者不能一起右移。
    区间内每条相邻文档边都必须相同，防止跨文档取未来标签，甚至跨过一个
    不同文档再回到同ID。每头先按有效对数平均，再平均辅助头，不能按全体
    token混平均。独立logits仅隔离监督机制，未复现V3顺序MTP融合模块。
    """
    if (tokens.ndim != 2 or documents.shape != tokens.shape or not logits_by_distance or
            not math.isfinite(auxiliary_weight) or auxiliary_weight < 0):
        raise ValueError("token/document形状不符或辅助权重非法")
    losses, counts = [], []
    length = tokens.shape[1]
    for distance, logits in enumerate(logits_by_distance, 1):
        if logits.ndim != 3 or logits.shape[:2] != tokens.shape:
            raise ValueError("每头logits必须为[B,T,V]")
        available = max(0, length - distance)
        if available:
            valid = documents[:, :available] >= 0
            for step in range(1, distance + 1):
                valid = valid & (documents[:, step:step+available] == documents[:, :available])
            # 只gather有效对，padding处即使tokens=-100也不能拿来索引词表。
            predicted = logits[:, :available][valid]
            targets = tokens[:, distance:distance+available][valid]
        else:
            predicted, targets = logits[:, :0].reshape(0, logits.shape[-1]), tokens[:, :0].reshape(-1)
        count = targets.numel()
        # 无有效标签时返回连着图的0，避免mean(empty)=NaN；主头无标签则整批不适合训练。
        losses.append(F.cross_entropy(predicted, targets) if count else logits.sum() * 0)
        counts.append(count)
    if not counts[0]:
        raise ValueError("主任务没有有效标签对")
    # 空辅助头不加入平均分母，明确可变短序列策略，不让无标签头稀释梯度。
    auxiliary = [loss for loss, count in zip(losses[1:], counts[1:]) if count]
    total = losses[0] + auxiliary_weight * sum(auxiliary) / len(auxiliary) if auxiliary else losses[0]
    return total, losses, counts


def mixed_group_probability(p, group_size):
    """同题候选独立的伯努利假设；共享错误时不能直接套本式。"""
    if not 0 <= p <= 1 or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("0 <= p <= 1；组大小为正整数")
    return 1 - p**group_size - (1 - p)**group_size


def strict_answer_reward(answer, expected):
    """最小严格格式验证器：不执行文本，不宽松匹配子串；不是数学等价判定器。"""
    return float(answer == expected)


def aggregate_policy_terms(terms, completion_mask, level):
    """terms=[回答数,最大回答长度]，已包含概率比/优势/裁剪后的逐token目标。

    mask只能选择回答中的有效token，prompt与padding不能进入分母。
    response先在每条内部平均再平均；token把所有有效位置一次求和除总数。
    返回的是待最大化J，不加负号；训练loss需取-J。空回答拒绝而非偷偷除1。
    在分布式中这里的分子与分母都应全局汇总，不能每卡局部平均后等权相加。
    """
    if terms.ndim != 2 or terms.shape != completion_mask.shape or completion_mask.dtype != torch.bool:
        raise ValueError("terms和bool完成掩码必须为相同二维形状")
    lengths = completion_mask.sum(-1)
    if not lengths.numel() or (lengths == 0).any():
        raise ValueError("每条回答至少一个有效token")
    # masked_fill而非乘0：无效位置允许有NaN/inf，不得污染有效项的求和。
    sums = terms.masked_fill(~completion_mask, 0).sum(-1)
    if level == "response":
        return (sums / lengths).mean()
    if level == "token":
        return sums.sum() / lengths.sum()
    raise ValueError("level为response或token")


def mtp_case():
    tokens = torch.arange(8).remainder(2)[None]
    documents = torch.zeros_like(tokens)
    heads = []
    # 为每头构造真实二分类分布，使所有有效标签的NLL分别恰好为1、1.5、2。
    for distance, target_loss in enumerate([1., 1.5, 2.], 1):
        target_probability = math.exp(-target_loss)
        log_probs = torch.full((1, 8, 2), math.log1p(-target_probability), dtype=torch.float64)
        for position in range(8 - distance):
            log_probs[0, position, tokens[0, position + distance]] = math.log(target_probability)
        heads.append(log_probs.requires_grad_())
    total, losses, counts = mtp_loss(heads, tokens, documents)
    assert counts == [7, 6, 5] and math.isclose(total.item(), 1.35)
    total.backward()
    assert all(head.grad.abs().sum() > 0 for head in heads)
    _, _, split_counts = mtp_loss(heads, tokens, torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]))
    assert split_counts == [6, 4, 2]
    return {"valid_pairs": counts, "head_NLL": [loss.item() for loss in losses],
            "weighted_loss": total.item(), "two_documents_pairs": split_counts,
            "scope": "真实CE/梯度与边界掩码；独立头仅隔离监督，不是V3完整MTP结构"}


def rewards_case():
    # 固定加法问题的程序核验；不执行候选文本、不因含有某个数字子串就给奖励。
    answers = [["4", "4", "5", "14"], ["4"] * 4, ["5"] * 4]
    rewards = torch.tensor([[strict_answer_reward(answer, "4") for answer in row] for row in answers])
    advantages, std = group_advantages(rewards)
    assert torch.equal(advantages[1:], torch.zeros(2, 4))
    assert advantages[0, 0] > 0 and advantages[0, 2] < 0
    # 严格文本核验会拒绝04，演示“格式正确性”和“数学正确性”并非同一概念。
    # 业务若允许前导0，必须另定义安全解析规则，不能宣称这个验证器完备。
    probability = mixed_group_probability(.5, 4)
    enumerated = sum(0 < sum(bits) < 4 for bits in itertools.product([0, 1], repeat=4)) / 16
    assert probability == enumerated == .875
    false_negative = strict_answer_reward("04", "4")
    assert false_negative == 0
    return {"rewards": rewards.tolist(), "advantages": advantages.tolist(),
            "reward_for_mathematically_equal_04": false_negative,
            "std": std.tolist(), "iid_mixed_probability": probability,
            "scope": "复用group_advantages；严格格式奖励故意拒绝04，不是完整R1/GRPO训练"}


def dapo_case():
    mask = torch.arange(12)[None] < torch.tensor([4, 12])[:, None]
    terms = torch.stack([torch.ones(12), torch.full((12,), 3.)]).double().requires_grad_()
    response = aggregate_policy_terms(terms, mask, "response")
    token = aggregate_policy_terms(terms, mask, "token")
    response_grad, = torch.autograd.grad(response, terms, retain_graph=True)
    token_grad, = torch.autograd.grad(token, terms)
    assert response.item() == 2 and token.item() == 2.5
    assert response_grad[0, 0] == .125 and response_grad[1, 0] == 1 / 24
    assert token_grad[0, 0] == token_grad[1, 0] == 1 / 16
    assert torch.equal(token_grad[~mask], torch.zeros(8, dtype=torch.float64))
    return {"response_mean": response.item(), "token_mean": token.item(),
            "response_first_token_gradient": response_grad[:, 0].tolist(),
            "token_first_token_gradient": token_grad[:, 0].tolist(),
            "scope": "仅DAPO的token分母；未实现动态采样、Clip-Higher、超长奖励"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["mtp", "rewards", "dapo"], required=True)
    case = parser.parse_args().case
    torch.set_num_threads(1)
    print(json.dumps({"case": case, **{"mtp": mtp_case, "rewards": rewards_case,
                      "dapo": dapo_case}[case]()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
