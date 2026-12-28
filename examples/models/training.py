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

    B是批中序列数、T是填充后的长度、V是词表大小；tokens须为int64 ID，
    仅有效目标须在[0,V)，padding可为-100；documents是整数文档段ID。
    logits_by_distance为非空浮点张量列表，输入设备一致；auxiliary_weight
    为非负有限标量。返回(total,losses,counts)：total为零维可反传总损失，
    losses是与头数相同的零维损失列表，counts是各头有效标签对数的int列表。
    无有效标签的辅助头返回连图的0但不参与辅助平均，主头无标签则抛ValueError。
    不调用backward、不更新参数，也不修改输入。8-token单文档前三头计7/6/5对。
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
            # valid=[B,T-h]同时索引前两维，将[B,T-h,V]压成[N_h,V]，
            # targets对应[N_h]；cross_entropy最后在词表V上算分类并平均N_h项。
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
    """返回一组独立候选至少一对一错的float概率，无随机采样。

    单候选成功率p在[0,1]，group_size为正整数G；总概率减去全对p**G与
    全错(1-p)**G。p=.5,G=4得.875，G=1恒为0；共享错误时不能直接套本式。
    """
    if not 0 <= p <= 1 or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("0 <= p <= 1；组大小为正整数")
    return 1 - p**group_size - (1 - p)**group_size


def strict_answer_reward(answer, expected):
    """比较候选字符串answer与标准字符串expected，完全相等返回1.0，否则0.0。

    不去空白、不抽取子串、不执行文本；'04'对'4'也给0，故不是数学等价判定器。
    """
    return float(answer == expected)


def aggregate_policy_terms(terms, completion_mask, level):
    """terms=[回答数,最大回答长度]，已包含概率比/优势/裁剪后的逐token目标。

    mask只能选择回答中的有效token，prompt与padding不能进入分母。
    response先在每条内部平均再平均；token把所有有效位置一次求和除总数。
    返回的是待最大化J，不加负号；训练loss需取-J。空回答拒绝而非偷偷除1。
    在分布式中这里的分子与分母都应全局汇总，不能每卡局部平均后等权相加。

    terms为浮点[B,L]张量，B是回答数、L是填充后最大长度；completion_mask
    为同设备同形状bool张量，True才计入。level仅接受'response'或'token'。
    返回零维可反传张量，不修改输入；无效位置即使为NaN/inf也被替换为0。
    例如4个有效token贡献1、12个贡献3，两种结果分别为2和2.5。
    """
    if terms.ndim != 2 or terms.shape != completion_mask.shape or completion_mask.dtype != torch.bool:
        raise ValueError("terms和bool完成掩码必须为相同二维形状")
    lengths = completion_mask.sum(-1)
    if not lengths.numel() or (lengths == 0).any():
        raise ValueError("每条回答至少一个有效token")
    # masked_fill而非乘0：无效位置允许有NaN/inf，不得污染有效项的求和。
    sums = terms.masked_fill(~completion_mask, 0).sum(-1)
    # sums/lengths均是[B]；response先各除各的长度再平均B条回答。
    # token先把B个分子和分母各自相加，不能把每条均值再次等权平均。
    if level == "response":
        return (sums / lengths).mean()
    if level == "token":
        return sums.sum() / lengths.sum()
    raise ValueError("level为response或token")


def mtp_case():
    """构造交替0/1的[1,8]序列与三个[1,8,2]独立头，核验CE对齐和文档边界。

    无参数；通过指定目标概率e**(-NLL)，让三头NLL为1/1.5/2、总损失1.35，
    调用backward检查每头梯度。返回dict：valid_pairs/head_NLL各长3，
    weighted_loss为float，two_documents_pairs为[6,4,2]，另有scope。
    只给本地叶张量求梯度，不训练真实网络、不打印或写盘。
    """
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
    """对三组各4条固定文本判分：混合、全对、全错，再按组标准化优势。

    无参数；rewards/advantages返回[3,4]嵌套列表，std长度3，
    iid_mixed_probability=.875，reward_for_mathematically_equal_04=0.0，
    scope说明严格格式验证的局限。无模型更新/打印/写盘，概率公式另由16种
    等概率二元结果穷举核验，避免只展示一个手设数值。
    """
    # 固定加法问题的程序核验；不执行候选文本、不因含有某个数字子串就给奖励。
    answers = [["4", "4", "5", "14"], ["4"] * 4, ["5"] * 4]
    rewards = torch.tensor([[strict_answer_reward(answer, "4") for answer in row] for row in answers])
    # rewards=[3题型,4候选]，仅沿每行4个候选减均值、除总体std+1e-6。
    # std=[3]；常奖励组的分子全0，因此全对/全错都没有组内相对梯度信号。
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
    """用[2,12]贡献张量比较有效长度4和12的计权，并计算两种目标对每项的梯度。

    无参数；返回dict含response_mean=2、token_mean=2.5、两个长2的首token
    梯度列表及scope。mask由[1,12]位置与[2,1]长度广播成[2,12]，无效8项
    必须零梯度；autograd.grad只求导，不更新模型、不打印或写文件。
    """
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
    """解析--case，设CPU线程数1并打印训练机制实验JSON；正常返回None，不写盘。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["mtp", "rewards", "dapo"], required=True)
    case = parser.parse_args().case
    torch.set_num_threads(1)
    print(json.dumps({"case": case, **{"mtp": mtp_case, "rewards": rewards_case,
                      "dapo": dapo_case}[case]()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
