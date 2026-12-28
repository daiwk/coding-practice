"""先确定样本、配对范围和分母，再比较检索、生成及线上指标。"""
import argparse
from collections import defaultdict
import json
import math
import random

import torch
from torch.nn import functional as F

from llm_lab.retrieval import Index, evidence, terms
from .training import selection_success


def checked_search(index, query, k):
    """复用旧 TF-IDF 索引；补齐无词查询、零分及并列的确定性语义。

    旧 search 对空查询返回前 k 篇零分文档。这里不把这些文档当作证据，
    正分同分按文档 id 排，不能依赖建库时的偶然输入顺序。不是语义编码器。
    """
    if not isinstance(query, str) or not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("query 为字符串，k 为正整数")
    if not terms(query):
        return []
    hits = [d for d in index.search(query, len(index.docs)) if d["score"] > 0]
    return sorted(hits, key=lambda d: (-d["score"], str(d["id"])))[:k]


def reciprocal_rank_fusion(rankings, constant=60., weights=None):
    """名次从 1 开始；缺席一路贡献零，同一路不能重复计一份文档。"""
    if not math.isfinite(constant) or constant < 0:
        raise ValueError("RRF 常数必须有限非负")
    if weights is None:
        weights = [1.] * len(rankings)
    if len(weights) != len(rankings) or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("每路需给有限非负权重")
    scores = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        if len(set(ranking)) != len(ranking):
            raise ValueError("单路重复文档会虚增融合分数，请先去重")
        if weight == 0:
            continue
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += weight / (constant + rank)
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))


def retrieval_metrics(ranked, relevant):
    """相关集非空；Recall 的分母是全部金标，不是返回数。多跳齐备另算。"""
    if not relevant or len(set(ranked)) != len(ranked):
        raise ValueError("需要非空金标，且结果不能重复")
    ranks = [i for i, doc in enumerate(ranked, 1) if doc in relevant]
    found = len(set(ranked) & set(relevant))
    return {"recall": found / len(set(relevant)), "mrr": 1/min(ranks) if ranks else 0.,
            "hit": int(bool(ranks)), "all_evidence": found == len(set(relevant))}


def retrieval_case():
    index = Index([{"id": "B", "text": "refund policy"},
                   {"id": "A", "text": "refund policy"}, {"id": "C", "text": "warranty"}])
    hits = checked_search(index, "refund", 2)
    assert [d["id"] for d in hits] == ["A", "B"]
    assert checked_search(index, "", 2) == checked_search(index, "unknown", 2) == []
    assert evidence(index, "", 2)["evidence"] == []
    fused = reciprocal_rank_fusion([["A", "C"], ["B", "C"]])
    assert fused[0][0] == "C" and math.isclose(fused[0][1], 2/62)
    partial = retrieval_metrics(["A", "B"], {"A", "C"})
    complete = retrieval_metrics(["C", "A"], {"A", "C"})
    # 理想重排器只用金标对入围集合排序。这是上界，不模拟训练出的 reranker。
    reranked = sorted(["A", "B"], key=lambda x: (x not in {"A", "C"}, x))
    assert "C" not in reranked and partial["hit"] == 1 and not partial["all_evidence"]
    return {"tied_TFIDF_ids": [d["id"] for d in hits], "empty_query_hits": 0,
            "RRF": fused, "two_hop_partial": partial, "two_hop_complete": complete,
            "oracle_reranker_cannot_recover_missing_candidate": True}


def pack_evidence(rows, budget, deduplicate=False):
    """按排名装完整段；放不下就跳过。equivalence 是人工确认的等价条款组。

    这里只用固定的 token 成本，不拿字符数充当真实 tokenizer 的输出。
    去重发生在选择前：被判等价的段即使更短也不会自动替换前面的段。
    """
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("budget 是非负 token 整数")
    used, seen, selected = 0, set(), []
    for row in rows:
        if not isinstance(row["tokens"], int) or row["tokens"] <= 0:
            raise ValueError("段的 token 成本必须为正整数")
        key = row["equivalence"]
        if deduplicate and key in seen:
            continue
        seen.add(key)
        if used + row["tokens"] <= budget:
            selected.append(row)
            used += row["tokens"]
    return selected, used


def applicable_evidence(rows, event_time, identity):
    """权限是当前读取权限；生效区间按订单等业务事件时间，采用 [from,until)。"""
    return [r for r in rows if identity in r["readers"] and r["from"] <= event_time < r["until"]]


def citation_coverage(claims, citations, supports):
    """基于人工给定的原子断言支持关系；不是用字符串重合冒充自然语言蕴含。"""
    if not claims:
        raise ValueError("至少需要一个待核对断言")
    supported = [any(claim in supports.get(doc, set()) for doc in citations.get(claim, []))
                 for claim in claims]
    return sum(supported)/len(claims)


def evidence_case():
    rows = [{"id": "期限", "tokens": 180, "equivalence": "期限"},
            {"id": "重复FAQ", "tokens": 150, "equivalence": "期限"},
            {"id": "例外", "tokens": 140, "equivalence": "例外"},
            {"id": "版本", "tokens": 100, "equivalence": "版本"}]
    raw, nraw = pack_evidence(rows, 450)
    dedup, ndedup = pack_evidence(rows, 450, deduplicate=True)
    assert [r["id"] for r in raw] == ["期限", "重复FAQ", "版本"]
    assert [r["id"] for r in dedup] == ["期限", "例外", "版本"]
    versions = [{"id": "旧", "from": 0, "until": 10, "readers": {"alice"}},
                {"id": "新", "from": 10, "until": 20, "readers": {"alice"}},
                {"id": "受限", "from": 0, "until": 20, "readers": {"bob"}}]
    assert [r["id"] for r in applicable_evidence(versions, 10, "alice")] == ["新"]
    supported = citation_coverage(["可退款", "免运费"],
                                  {"可退款": ["A"], "免运费": ["A"]}, {"A": {"可退款"}})
    assert supported == .5
    return {"ranked_context": [r["id"] for r in raw], "ranked_tokens": nraw,
            "deduplicated_context": [r["id"] for r in dedup], "deduplicated_tokens": ndedup,
            "required_types_covered": [len({r["equivalence"] for r in x}) for x in (raw, dedup)],
            "citation_present_but_atomic_support_coverage": supported,
            "scope": "条款类型、等价组与蕴含标签均为人工固定输入，不生成答案"}


def auc_pairs(labels, scores):
    """精确枚举 O(PN)；同分半分。单类返回 None，不给无法定义的组强行赋 0。"""
    if (len(labels) != len(scores) or any(y not in (0, 1) for y in labels)
            or any(not math.isfinite(s) for s in scores)):
        raise ValueError("标签须为 0/1，分数有限且一一对应")
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    pairs = len(pos)*len(neg)
    won = sum((p > n) + .5*(p == n) for p in pos for n in neg)
    return (won/pairs if pairs else None), pairs


def grouped_auc(rows, key, weighting="equal"):
    if weighting not in ("equal", "exposures", "pairs"):
        raise ValueError("weighting 只支持 equal/exposures/pairs")
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    numerator = denominator = valid = exposures = 0
    for items in groups.values():
        auc, pairs = auc_pairs([r["label"] for r in items], [r["score"] for r in items])
        if auc is None:
            continue
        weight = {"equal": 1, "exposures": len(items), "pairs": pairs}[weighting]
        numerator += auc*weight
        denominator += weight
        valid += 1
        exposures += len(items)
    return {"auc": numerator/denominator if denominator else None,
            "valid_groups": valid, "total_groups": len(groups),
            "valid_exposures": exposures, "total_exposures": len(rows),
            "grouping_key": key, "weighting": weighting}


def ranking_case():
    rows = [dict(user=u, request=q, label=y, score=s) for u, q, y, s in
            [("甲", "甲1", 1, 8), ("甲", "甲1", 0, 7), ("甲", "甲2", 1, 4),
             ("甲", "甲2", 0, 3), ("乙", "乙1", 1, 5), ("乙", "乙1", 0, 6), ("丙", "丙1", 0, 9)]]
    shifted = [{**r, "score": r["score"]+(6 if r["user"] == "甲" else 0)} for r in rows]
    global_auc = lambda data: auc_pairs([r["label"] for r in data], [r["score"] for r in data])[0]
    user = {w: grouped_auc(rows, "user", w)["auc"] for w in ("equal", "exposures", "pairs")}
    request = grouped_auc(rows, "request")
    assert math.isclose(global_auc(rows), 5/12) and math.isclose(global_auc(shifted), 7/12)
    assert user == {"equal": .375, "exposures": .5, "pairs": .6}
    assert request == grouped_auc(shifted, "request") and request["valid_groups"] == 3
    return {"global_auc": global_auc(rows), "shifted_global_auc": global_auc(shifted),
            "user_auc_by_weight": user, "request_auc_and_coverage": request,
            "same_request_order_changed": False}


def pass_at_k(n, c, k):
    if any(not isinstance(x, int) or isinstance(x, bool) for x in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("需要整数 0<=c<=n 且 1<=k<=n")
    return 1-math.comb(n-c, k)/math.comb(n, k) if n-c >= k else 1.


def pass_case():
    estimate = pass_at_k(10, 3, 2)
    assert math.isclose(estimate, 8/15)
    assert pass_at_k(10, 0, 10) == 0 and pass_at_k(10, 3, 10) == 1
    return {"n": 10, "c": 3, "k": 2, "pass_at_2": estimate,
            "plug_in_independent_approximation_not_same_estimator": 1-(1-.3)**2,
            "best_of_32_with_biased_verifier": selection_success(.4, .02, 32),
            "scope": "超时/截断也计入 n；多题应先逐题计算，再平均"}


def paired_judge(first_order, swapped_order):
    """每题 first_order 是 A 在左时的裁决，swapped_order 是 A 在右时的裁决。

    两次都用 left/right/tie 表示位置，必须先映射回 A 身份。采用同题分数平均，
    而不是把两个相关裁决当成两道独立题；另报不一致，不能把它隐藏在胜率里。
    """
    if not first_order or len(first_order) != len(swapped_order):
        raise ValueError("两种顺序应非空且逐题配对")
    left = {"left": 1., "right": 0., "tie": .5}
    if any(x not in left for x in list(first_order)+list(swapped_order)):
        raise ValueError("裁决只能是 left/right/tie")
    a_left = [left[x] for x in first_order]
    a_right = [1-left[x] for x in swapped_order]
    per_question = [(x+y)/2 for x, y in zip(a_left, a_right)]
    return {"A_score": sum(per_question)/len(per_question),
            "A_left_score": sum(a_left)/len(a_left), "A_right_score": sum(a_right)/len(a_right),
            "disagreement_fraction": sum(x != y for x, y in zip(a_left, a_right))/len(a_left),
            "per_question": per_question}


def paired_bootstrap(values, repetitions=1000, seed=7):
    """以题为单位的 percentile bootstrap；不把同题两次裁决拆开抽。"""
    if not values or repetitions < 2 or any(not math.isfinite(x) for x in values):
        raise ValueError("需要非空有限题分数与至少两次重采样")
    rng = random.Random(seed)
    estimates = sorted(sum(rng.choices(values, k=len(values)))/len(values) for _ in range(repetitions))
    return [estimates[int(.025*(repetitions-1))], estimates[int(.975*(repetitions-1))]]


def judge_case():
    # 合成裁判总选左边；没有调用模型或把这个胜率当成真实质量。
    result = paired_judge(["left"]*8, ["left"]*8)
    assert result["A_score"] == .5 and result["disagreement_fraction"] == 1
    result["question_bootstrap_95_percentile_interval"] = paired_bootstrap(result["per_question"])
    result["scope"] = "位置偏差重放；退化区间 [0.5,0.5] 不代表裁判可靠，所有题都存在换序分歧"
    return result


def slice_gate(baseline, candidate, weights, critical, tolerance=.02):
    if (set(baseline) != set(candidate) or set(weights) != set(candidate)
            or not set(critical) <= set(candidate) or not math.isclose(sum(weights.values()), 1)
            or not math.isfinite(tolerance) or tolerance < 0
            or any(not math.isfinite(v) or not 0 <= v <= 1
                   for d in (baseline, candidate, weights) for v in d.values())):
        raise ValueError("切片键应一致，概率/权重有效且权重和为1，关键切片应存在")
    before = sum(weights[k]*baseline[k] for k in weights)
    after = sum(weights[k]*candidate[k] for k in weights)
    deltas = {k: candidate[k]-baseline[k] for k in weights}
    # .75-.73 在二进制浮点下略大于 .02；数值舍入不应把恰好压线的切片误拦截。
    critical_ok = all(deltas[k] >= -tolerance or math.isclose(deltas[k], -tolerance, abs_tol=1e-12, rel_tol=0)
                      for k in critical)
    return {"before": before, "after": after, "delta": after-before,
            "slice_deltas": deltas, "release": after >= before and critical_ok}


def mcnemar_exact(new_only, old_only):
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in (new_only, old_only)):
        raise ValueError("不一致对数应为非负整数")
    n = new_only+old_only
    if not n:
        return 1.
    tail = sum(math.comb(n, i) for i in range(min(new_only, old_only)+1)) / 2**n
    return min(1., 2*tail)


def experiment_case():
    gate = slice_gate({"常规": .8, "关键": .75}, {"常规": .86, "关键": .69},
                      {"常规": .9, "关键": .1}, ["关键"])
    assert math.isclose(gate["before"], .795) and math.isclose(gate["after"], .843) and not gate["release"]
    p = mcnemar_exact(12, 8)
    assert .50 < p < .51
    # 同一批每组100题的切片，流量9:1；不能把超采复杂题后的简单均值 .70 当真实整体 .86。
    return {"fixed_weight_gate": gate, "paired_new_only": 12, "paired_old_only": 8,
            "paired_delta_on_100_questions": .04, "exact_McNemar_two_sided_p": p,
            "equal_slice_average": (.9+.5)/2, "traffic_weighted_average": .9*.9+.1*.5,
            "scope": "预先指定切片门槛与一次配对检验；不含多重检验/序贯发布系统"}


def cuped_adjust(x, y, theta):
    """同一用户的实验前 X 与实验期 Y，theta 在独立历史样本预先确定。

    返回 Y-theta*(X-mean(X))。不能把被处理影响的实验期曝光等变量作为 X；
    本函数无法从数值判断数据血缘，需要调用者保证时间窗和用户键正确。
    """
    if len(x) != len(y) or not x or not math.isfinite(theta) or any(not math.isfinite(v) for v in list(x)+list(y)):
        raise ValueError("需要逐用户配对的非空有限 X/Y 与有限 theta")
    center = sum(x)/len(x)
    return [yi-theta*(xi-center) for xi, yi in zip(x, y)]


def cuped_summary(delta_y=.6, delta_x=.4, sigma_y=20., sigma_x=20., rho=.6, n=10000):
    """讲义的已知共同方差、等大独立组正态近似；不是拟合协变量后的通用 SE。"""
    if (not all(math.isfinite(x) for x in (delta_y, delta_x, sigma_y, sigma_x, rho))
            or sigma_y <= 0 or sigma_x <= 0 or not -1 <= rho <= 1
            or not isinstance(n, int) or n < 2):
        raise ValueError("需要正标准差、|rho|<=1 与每组 n>=2")
    theta = rho*sigma_y/sigma_x
    adjusted = delta_y-theta*delta_x
    se = sigma_y*math.sqrt(2/n)
    adjusted_se = se*math.sqrt(1-rho*rho)
    return {"theta": theta, "raw_effect": delta_y, "adjusted_effect": adjusted,
            "raw_SE": se, "adjusted_SE": adjusted_se, "variance_ratio": 1-rho*rho,
            "raw_95_CI": [delta_y-1.96*se, delta_y+1.96*se],
            "adjusted_95_CI": [adjusted-1.96*adjusted_se, adjusted+1.96*adjusted_se]}


def cuped_case():
    result = cuped_summary()
    x0 = [8., 9., 10., 11., 12.]
    x1 = [x+.4 for x in x0]
    y0 = [.6*x+e for x, e in zip(x0, [.2, -.2, 0, -.2, .2])]
    y1 = [y+.6 for y in y0]
    # 必须一起中心化；分别对每组减自身均值会错误地使效应始终不变。
    adjusted = cuped_adjust(x0+x1, y0+y1, theta=.6)
    actual_delta = sum(adjusted[5:])/5-sum(adjusted[:5])/5
    assert math.isclose(actual_delta, .36)
    assert result["raw_95_CI"][0] > 0 > result["adjusted_95_CI"][0]
    result["paired_user_calculation_delta"] = actual_delta
    result["scope"] = "金额单位元；CI 采用已知总体参数的讲义假设，不套用到比率 CTR"
    return result


def patchify_project(image, patch=2, merge=2, projection=None):
    """[C,H,W] → 网格 patch → 线性投影 → 空间 merge×merge 平均。

    简化视觉前端：边缘零填充；merge 的补位也参与固定面积平均，不冒充任何
    现役模型的处理器。真实模型可能拼接而非平均，还含特殊 token/动态 tile。
    """
    if (image.ndim != 3 or min(image.shape) < 1 or not image.is_floating_point()
            or not torch.isfinite(image).all() or not isinstance(patch, int) or patch < 1
            or not isinstance(merge, int) or merge < 1):
        raise ValueError("需要非空有限浮点 [C,H,W] 与正整数 patch/merge")
    c, h, w = image.shape
    gh, gw = math.ceil(h/patch), math.ceil(w/patch)
    padded = F.pad(image, (0, gw*patch-w, 0, gh*patch-h))
    # 拆 [C,gh,p,gw,p]，交换成网格优先，每个 patch 内保留 C,p,p 的次序。
    patches = padded.reshape(c, gh, patch, gw, patch).permute(1, 3, 0, 2, 4).reshape(gh, gw, -1)
    if projection is None:
        projection = torch.ones(c*patch*patch, 2, dtype=image.dtype, device=image.device)/(c*patch*patch)
    if (projection.ndim != 2 or projection.shape[0] != patches.shape[-1]
            or projection.shape[1] < 1 or not torch.isfinite(projection).all()):
        raise ValueError("projection 需要 [C*p*p,D] 有限矩阵")
    projected = patches @ projection
    mh, mw = math.ceil(gh/merge), math.ceil(gw/merge)
    grid = F.pad(projected.permute(2, 0, 1), (0, mw*merge-gw, 0, mh*merge-gh))
    merged = grid.reshape(-1, mh, merge, mw, merge).mean((2, 4)).permute(1, 2, 0)
    return patches, merged.reshape(mh*mw, -1)


def visual_budget(h, w, patch, merge, text=512):
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in (h, w, patch, merge)) or text < 0:
        raise ValueError("尺寸/patch/merge 为正整数，text 非负")
    gh, gw = math.ceil(h/patch), math.ceil(w/patch)
    visual = math.ceil(gh/merge)*math.ceil(gw/merge)
    return {"raw_patches": gh*gw, "visual_tokens": visual, "total_tokens": visual+text}


def multimodal_case():
    image = torch.arange(1, 16, dtype=torch.float64).reshape(1, 3, 5)
    patches, merged = patchify_project(image)
    assert patches.shape == (2, 3, 4) and merged.shape == (2, 2)
    assert patches.sum() == image.sum() and (patches[-1, -1] == torch.tensor([15., 0., 0., 0.])).all()
    budget = visual_budget(448, 448, 14, 2)
    assert budget == {"raw_patches": 1024, "visual_tokens": 256, "total_tokens": 768}
    return {"tiny_patch_grid_shape": list(patches.shape), "tiny_projected_merged_shape": list(merged.shape),
            "tiny_merged_values": merged.tolist(), "448_square_budget": budget,
            "double_resolution": visual_budget(896, 896, 14, 2),
            "scope": "规则网格+零填充+平均合并的简化实现，无视觉识别能力"}


CASES = {"retrieval": retrieval_case, "evidence": evidence_case, "ranking": ranking_case,
         "pass-at-k": pass_case, "judge": judge_case, "experiment": experiment_case,
         "cuped": cuped_case, "multimodal": multimodal_case}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    print(json.dumps(CASES[args.case](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
