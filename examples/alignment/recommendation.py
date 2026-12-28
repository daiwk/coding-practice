"""用小商品库复核召回目标、语义地址与历史筛选；不模拟线上收益。"""
import argparse
from collections import defaultdict
import json
import math

import torch
from torch.nn import functional as F


def contrastive_loss(scores, positive, allowed, temperature=.1):
    """[B,N] 原始相似度。每行正例均分监督权重；屏蔽项不参与 softmax 分母。

    多正例采用 mean(-log p_positive)，不是 -log(sum p_positive)。前者可能压低
    已拿走过多概率的正例；二者不能只凭 loss 数值大小选优。
    """
    if (scores.ndim != 2 or min(scores.shape) < 1 or not torch.isfinite(scores).all()
            or positive.shape != scores.shape or allowed.shape != scores.shape
            or positive.dtype != torch.bool or allowed.dtype != torch.bool
            or not math.isfinite(temperature) or temperature <= 0
            or (positive & ~allowed).any() or (positive.sum(-1) == 0).any()):
        raise ValueError("需要有限 [B,N] 分数、同形状 bool 掩码、每行非空合法正例和正温度")
    logits = (scores/temperature).masked_fill(~allowed, -torch.inf)
    logp = logits.log_softmax(-1)
    # 先置零再求和，避免 0*(-inf) 的 NaN；每行先除自己的正例数，再平均 B 行。
    return -(logp.masked_fill(~positive, 0).sum(-1)/positive.sum(-1)).mean()


def contrastive_case():
    results = {}
    configurations = {"single": ([True, False, False, False], [True]*4),
                      "mask_uncertain": ([True, False, False, False], [True, False, True, True]),
                      "two_confirmed_positive": ([True, True, False, False], [True]*4)}
    for name, (pos, allowed) in configurations.items():
        scores = torch.tensor([[.8, .75, .7, .4]], dtype=torch.float64, requires_grad=True)
        loss = contrastive_loss(scores, torch.tensor([pos]), torch.tensor([allowed]))
        grad = torch.autograd.grad(loss, scores)[0]
        results[name] = {"loss": loss.item(), "score_gradients": grad[0].tolist()}
    assert results["single"]["score_gradients"][1] > 3
    assert results["mask_uncertain"]["score_gradients"][1] == 0
    assert results["two_confirmed_positive"]["score_gradients"][1] < -1.9
    return results


def residual_quantize(vector, codebooks):
    """向量 [D]，每层码本 [K,D]；逐层选择到当前残差最近的码字。

    码本是给定输入而非学习结果；这里只实现 RQ 编码，不实现 RQ-VAE 的训练、
    直通估计器或重构网络。同距离时 torch.argmin 取较小下标。
    """
    if vector.ndim != 1 or not vector.numel() or not codebooks or not torch.isfinite(vector).all():
        raise ValueError("需要非空有限向量与非空码本列表")
    residual = vector.clone()
    indices, chosen = [], []
    for book in codebooks:
        if book.ndim != 2 or book.shape[1] != len(vector) or not book.shape[0] or not torch.isfinite(book).all():
            raise ValueError("每层码本应是非空有限 [K,D]")
        index = (book-residual).square().sum(-1).argmin().item()
        indices.append(index)
        chosen.append(book[index])
        residual = residual-book[index]
    reconstruction = torch.stack(chosen).sum(0)
    assert torch.allclose(vector-reconstruction, residual)
    return tuple(indices), reconstruction, residual


def disambiguate(codes):
    """为冲突组追加稳定商品编号。真实系统还需检查后缀容量与版本迁移。"""
    groups = defaultdict(list)
    for item, code in codes.items():
        groups[tuple(code)].append(item)
    return {item: code+(suffix,) for code, items in groups.items()
            for suffix, item in enumerate(sorted(items))}


def constrained_beam(probabilities, legal_codes, widths, constrain_each_step=True):
    """前缀→下一码完整概率表；同一步所有路径按原始路径 logp 排序。

    合法前缀只过滤，不在过滤后重归一化。否则只剩一条合法后继的前缀会被
    人为补分，改变跨前缀排序。widths[t] 是第 t 步保留数，最终再查完整地址。
    返回实际扩展过的前缀数作为教学预算，不把它当作 GPU 耗时。
    """
    legal = set(map(tuple, legal_codes))
    if (not legal or not widths or any(not isinstance(w, int) or isinstance(w, bool) or w < 1 for w in widths)
            or any(len(code) != len(widths) for code in legal)):
        raise ValueError("需要等长合法地址与每层正束宽")
    prefixes = {code[:t] for code in legal for t in range(len(code)+1)}
    beam, expanded = [((), 0.)], 0
    for step, width in enumerate(widths):
        candidates = []
        for prefix, logp in beam:
            expanded += 1
            distribution = probabilities.get(prefix, {})
            if (not distribution or not math.isclose(sum(distribution.values()), 1.)
                    or any(not math.isfinite(p) or p < 0 for p in distribution.values())):
                raise ValueError(f"{prefix} 缺少归一化的完整下一码概率")
            for token, probability in distribution.items():
                continuation = prefix+(token,)
                if probability == 0 or (constrain_each_step and continuation not in prefixes):
                    continue
                candidates.append((continuation, logp+math.log(probability)))
        beam = sorted(candidates, key=lambda row: (-row[1], row[0]))[:width]
    return [(code, math.exp(score)) for code, score in beam if code in legal], expanded


def semantic_id_case():
    books = [torch.tensor([[0.], [4.]], dtype=torch.float64),
             torch.tensor([[-1.], [0.], [1.]], dtype=torch.float64)]
    points = {"A": -.9, "B": -.6, "C": .1, "D": 4.8}
    quantized = {item: residual_quantize(torch.tensor([z], dtype=torch.float64), books)
                 for item, z in points.items()}
    codes = disambiguate({item: result[0] for item, result in quantized.items()})
    assert codes == {"A": (0, 0, 0), "B": (0, 0, 1), "C": (0, 1, 0), "D": (1, 2, 0)}
    table = {(): {0: .6, 1: .4}, (0,): {0: .30, 1: .25, 2: .45},
             (1,): {0: .05, 1: .15, 2: .80}, (0, 0): {0: .55, 1: .45},
             (0, 1): {0: .8, 1: .2}, (0, 2): {0: 1.}, (1, 2): {0: .9, 1: .1}}
    late_width, cost_late = constrained_beam(table, codes.values(), [1, 2, 1])
    early_width, cost_early = constrained_beam(table, codes.values(), [2, 1, 1])
    exact, _ = constrained_beam(table, codes.values(), [2, 3, 4])
    post_filter, _ = constrained_beam(table, codes.values(), [1, 1, 1], False)
    assert late_width[0][0] == codes["C"] and math.isclose(late_width[0][1], .12)
    assert early_width[0][0] == exact[0][0] == codes["D"]
    assert math.isclose(early_width[0][1], .288) and cost_early == cost_late == 4
    assert post_filter == []
    return {"addresses": codes, "D_reconstruction": quantized["D"][1].item(),
            "D_final_residual": quantized["D"][2].item(),
            "width_1_then_2": late_width, "width_2_then_1": early_width,
            "prefix_expansions_each": cost_early, "unconstrained_then_filter": post_filter,
            "scope": "固定一维码本与条件概率；未训练 TIGER，未模拟真实推荐指标"}


def select_history(events, query, candidate, recent_count=2, each_long=2):
    """events 从旧到新；按事件 ID 去重，不能按商品 ID 抹掉不同时刻的行为。"""
    if (len({e["event"] for e in events}) != len(events)
            or recent_count < 0 or each_long < 0 or query.ndim != 1 or candidate.shape != query.shape
            or not torch.isfinite(query).all() or not torch.isfinite(candidate).all()):
        raise ValueError("事件 ID 唯一、预算非负，查询/候选是同维有限向量")
    for event in events:
        if event["vector"].shape != query.shape or not torch.isfinite(event["vector"]).all():
            raise ValueError("历史向量需同维有限")
    cutoff = max(0, len(events)-recent_count)
    long, recent = events[:cutoff], events[cutoff:]

    def retrieve(vector):
        # 零向量 cosine 定义为0，稳定并列按事件ID。生产需另查缺失向量原因。
        return sorted(long, key=lambda e: (-F.cosine_similarity(e["vector"], vector, dim=0).item(), e["event"]))[:each_long]

    by_query, by_candidate = retrieve(query), retrieve(candidate)
    selected_ids = {e["event"] for e in recent+by_query+by_candidate}
    return {"recent": [e["event"] for e in recent], "query": [e["event"] for e in by_query],
            "candidate": [e["event"] for e in by_candidate],
            "selected": [e["event"] for e in events if e["event"] in selected_ids]}


def first_layer_history_mask(history_length):
    """两个上下文 token 只能互读；历史能读上下文及自身以前（含自身）的历史。

    下一行为辅助预测必须接在这一层、连续近期片段上。若在全局双向第二层
    后才做预测，未来历史可经多层路径泄漏，单靠某一层下三角无法保证因果。
    """
    if not isinstance(history_length, int) or history_length < 0:
        raise ValueError("历史长度为非负整数")
    mask = torch.zeros(history_length+2, history_length+2, dtype=torch.bool)
    mask[:2, :2] = True
    mask[2:, :2] = True
    mask[2:, 2:] = torch.ones(history_length, history_length, dtype=torch.bool).tril()
    return mask


def dual_history_case():
    events = [{"event": f"e{i}", "item": "重复商品" if i in (0, 1) else str(i),
               "vector": torch.tensor(vector, dtype=torch.float64)}
              for i, vector in enumerate([[1, 0], [.9, .1], [0, 1], [.2, .8], [.5, .5], [.1, .9]])]
    selected = select_history(events, torch.tensor([1., 0.]), torch.tensor([0., 1.]))
    assert selected["query"] == ["e0", "e1"] and len(selected["selected"]) == 6
    changed = select_history(events, torch.tensor([1., 0.]), torch.tensor([1., 0.]))
    assert len(changed["selected"]) == 4
    h = events[0]["vector"]
    # 早期融合的最小可还原截面：[历史,候选] 拼接后投影；省去论文中的元数据、
    # 时间/角色嵌入与非线性 MLP。只查候选依赖性，不声称输出是相关性或点击率。
    def fuse(candidate):
        features = torch.cat((h, candidate))
        return features @ torch.arange(8, dtype=torch.float64).reshape(4, 2)/8
    assert not torch.equal(fuse(torch.tensor([1., 0.])), fuse(torch.tensor([0., 1.])))
    mask = first_layer_history_mask(180)
    assert mask.sum().item() == 16654 and not mask[:2, 2:].any()
    return {"orthogonal_candidate": selected, "query_aligned_candidate": changed,
            "reference_100_recent_50_plus_50_overlap_20_history_tokens": 180,
            "reference_first_layer_visible_pairs": mask.sum().item(),
            "reference_second_layer_dense_pairs": 182**2,
            "fixed_padding_202_dense_pairs": 202**2,
            "scope": "真实筛选与可见性掩码；未训练 Wayfair 排序模型或 RISE"}


def multi_intent_retrieve(intent_scores, item_ids, per_branch):
    """分数 [branches,items]；去重不回填，归属只在实际命中的分支中选最大值。"""
    if (intent_scores.ndim != 2 or min(intent_scores.shape) < 1
            or intent_scores.shape[1] != len(item_ids) or len(set(item_ids)) != len(item_ids)
            or not torch.isfinite(intent_scores).all() or not isinstance(per_branch, int) or per_branch < 1):
        raise ValueError("需要有限 [branches,items] 分数、唯一商品ID与正整数配额")
    hits, memberships = [], defaultdict(list)
    for branch, scores in enumerate(intent_scores):
        order = sorted(range(len(item_ids)), key=lambda i: (-scores[i].item(), item_ids[i]))[:per_branch]
        hits.append([item_ids[i] for i in order])
        for i in order:
            memberships[i].append(branch)
    selected = []
    for i, branches in memberships.items():
        winner = min(branches, key=lambda b: (-intent_scores[b, i].item(), b))
        selected.append({"item": item_ids[i], "branch": winner,
                         "score": intent_scores[winner, i].item(), "retrieved_branches": branches})
    return hits, sorted(selected, key=lambda row: row["item"])


def gram_case():
    # 连续向量向全库检索，类目并非商品过滤器；二维几何仅还原去重和获胜分支。
    radians = lambda values: torch.tensor(values, dtype=torch.float64)*math.pi/180
    item_angles, intent_angles = radians([0, 14, 26, 53, 80, 90, 100, 120]), radians([0, 49])
    items = torch.stack((item_angles.cos(), item_angles.sin()), -1)
    intents = torch.stack((intent_angles.cos(), intent_angles.sin()), -1)
    hits, selected = multi_intent_retrieve(intents @ items.T, list("ABCDEFGH"), 3)
    assert hits == [["A", "B", "C"], ["D", "C", "E"]]
    assert len(selected) == 5 and next(r for r in selected if r["item"] == "C")["branch"] == 1
    recall = len({r["item"] for r in selected} & {"A", "E", "F"})/3
    assert math.isclose(recall, 2/3)
    return {"per_branch": hits, "deduplicated": selected, "nominal_slots": 6,
            "unique_candidates": len(selected), "clicked_recall": recall,
            "scope": "精确余弦模拟 GRAM-RR 召回合并；无语言骨干、解释蒸馏或排序训练"}


def redmall_exposure_loss(logit, tail_probabilities=(.5, .25), alpha=.5, shared_prefix=True):
    """二选一一级码，正例完整路径 NLL，未点击负例仅抑制一级码。

    正负各一条，因此合并分母是2，而不是3个正 token 加1个负 token。
    同前缀时负项 softplus(z)=-log(1-sigmoid(z))；不同前缀时是 softplus(-z)。
    softplus 避免 p 接近1时先算 1-p 导致浮点精度归零。
    """
    if (logit.ndim != 0 or not torch.isfinite(logit) or not math.isfinite(alpha) or alpha < 0
            or not tail_probabilities or any(not math.isfinite(p) or not 0 < p <= 1 for p in tail_probabilities)):
        raise ValueError("需要有限标量 logit、非负 alpha 与 (0,1] 条件概率")
    positive = F.softplus(-logit)-sum(math.log(p) for p in tail_probabilities)
    negative = F.softplus(logit if shared_prefix else -logit)
    return (positive+alpha*negative)/2


def redmall_case():
    results = {}
    for shared in (True, False):
        z = torch.tensor(math.log(4), dtype=torch.float64, requires_grad=True)
        loss = redmall_exposure_loss(z, shared_prefix=shared)
        gradient = torch.autograd.grad(loss, z)[0].item()
        results["shared_prefix" if shared else "different_prefix"] = {"loss": loss.item(), "logit_gradient": gradient}
    assert math.isclose(results["shared_prefix"]["logit_gradient"], .1)
    assert math.isclose(results["different_prefix"]["logit_gradient"], -.15)
    # RedMall 的逐位匹配不是最长公共前缀：首位不同，后两位相同仍计2分。
    matched = sum(a == b for a, b in zip((1, 4, 2), (7, 4, 2)))
    assert matched == 2
    results["positionwise_match_reward"] = matched
    results["scope"] = "还原曝光损失局部梯度与逐位匹配；未实现多目标训练、LambdaRank 或线上 SID 映射"
    return results


CASES = {"contrastive": contrastive_case, "semantic-id": semantic_id_case,
         "dual-history": dual_history_case, "gram": gram_case, "redmall": redmall_case}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    print(json.dumps(CASES[args.case](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
