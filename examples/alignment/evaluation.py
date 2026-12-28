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

    index 是已建好的 llm_lab.retrieval.Index，本组调用不使用 encoder；
    query 为文本，k为正整数。返回至多k条文档 dict，保留 id/text 等原字段并
    含 float score；没有分词、未登录词或全零相似度时返回[]。为正确处理
    第k名并列，先取全库结果，再按 (-score, 字符串id) 排序，不修改索引。
    """
    if not isinstance(query, str) or not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("query 为字符串，k 为正整数")
    if not terms(query):
        return []
    hits = [d for d in index.search(query, len(index.docs)) if d["score"] > 0]
    return sorted(hits, key=lambda d: (-d["score"], str(d["id"])))[:k]


def reciprocal_rank_fusion(rankings, constant=60., weights=None):
    """将多路有序文档ID列表融合成 [(doc_id, float分数), ...]。

    rankings 的每个内层列表由好到坏、ID唯一且可比较；不同路可重复命中。
    constant 是有限非负平滑常数，名次从1开始；weights 为等长非负有限
    列表，默认每路1。每次命中加 weight/(constant+rank)，缺席贡献0。
    输出按分数降序、同分按ID升序；全空或全零权重返回[]。单路重复或
    参数非法报 ValueError，不改原列表。融合分无量纲，不是相关性概率。
    """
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
    """用去重后的排名ID列表与非空金标ID集合计算一次查询的4项指标。

    返回 dict：recall 为已命中金标数/全部金标数，mrr 为首个金标名次倒数，
    hit 是0/1，all_evidence 为是否集齐全部金标的 bool。ranked=[] 时前三项
    为0、最后False；重复结果或空金标报 ValueError。Hit=1/MRR=1 不保证
    多跳证据齐备，如 [A,B] 对金标{A,C}的 recall 仅.5；不汇总多查询。
    """
    if not relevant or len(set(ranked)) != len(ranked):
        raise ValueError("需要非空金标，且结果不能重复")
    ranks = [i for i, doc in enumerate(ranked, 1) if doc in relevant]
    found = len(set(ranked) & set(relevant))
    return {"recall": found / len(set(relevant)), "mrr": 1/min(ranks) if ranks else 0.,
            "hit": int(bool(ranks)), "all_evidence": found == len(set(relevant))}


def retrieval_case():
    """无参建三文档 TF-IDF 小库，验证并列、空查询、RRF及候选召回上界。

    A/B正文都为 refund policy，C为 warranty；用 refund 查询核对并列ID
    顺序为A/B。再融合 [A,C]/[B,C] 两路排名，并比较两跳金标{A,C}。
    返回 dict：tied_TFIDF_ids 长2列表、空命中数、RRF元组列表、partial/
    complete 各4项指标、理想重排无法找回缺席C的 bool；不生成回答或打印。
    """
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

    rows 是排名顺序的 dict 列表，每项需正整数 tokens 与可哈希 equivalence，
    id等字段原样保留；budget为非负整数 token 数。返回 (selected, used)，
    前者是原记录引用组成的列表，后者为已装 token 整数；零预算可返回([],0)。
    开启去重时，首条等价段即使超预算也会占去该等价组，后面的短段不会补入。
    不截断段、不改变原记录；非法成本/预算报 ValueError。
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
    """筛选可读取且适用于业务事件时间的条款记录，返回保持原顺序的子列表。

    每条 rows 记录含 readers 身份集合、from/until 可比较时间值；event_time
    与区间同单位，identity为当前身份。采用 [from,until)，交界日仅新版生效；
    权限用当前身份，适用版本用订单等事件时间，两者独立。不复制/修改记录，
    缺失字段由普通键访问报错；这里不推断时区或文档优先级。
    """
    return [r for r in rows if identity in r["readers"] and r["from"] <= event_time < r["until"]]


def citation_coverage(claims, citations, supports):
    """计算有实际支持证据的原子断言比例，返回[0,1]的 float。

    claims 为非空断言ID列表；citations 映射断言ID→引用文档ID列表，supports
    映射文档ID→人工确认支持的断言集合。每条断言只要任一引用支持就计1，
    无引用或未知文档计0，分母为列表长度；空 claims 报 ValueError。
    引用了A却由A只支持“可退款”时，“免运费”仍不计分；不判断自然语言蕴含。
    """
    if not claims:
        raise ValueError("至少需要一个待核对断言")
    supported = [any(claim in supports.get(doc, set()) for doc in citations.get(claim, []))
                 for claim in claims]
    return sum(supported)/len(claims)


def evidence_case():
    """无参用4段固定成本条款，比较450 token窗口中的重复占位及引用覆盖。

    成本依次180/150/140/100，前两段人工标为等价；原序用430 token只覆盖
    2类，去重用420覆盖3类。另核对时间10的版本边界及两个原子断言的引用。
    返回 dict 含两种入选ID列表/成本、长2类型覆盖数列表、支持率.5及 scope；
    不读取真实订单、不生成文本、不打印，标签/单位都是显式教学输入。
    """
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
    """对等长0/1标签和有限实数分数列表枚举全部正负对，返回 (AUC, 正负配对数)。

    正例得分大记1、相同记.5、小记0，分母P*N；AUC是 float，无量纲。
    第二个返回值是正负配对数量 int（不是对数运算的结果）。
    空列表或单类组没有可比较对，返回(None,0)，不是(0,0)。分数可超[0,1]，
    只表示排序不表示概率；错误标签/长度或非有限分数报 ValueError，复杂度O(PN)。
    """
    if (len(labels) != len(scores) or any(y not in (0, 1) for y in labels)
            or any(not math.isfinite(s) for s in scores)):
        raise ValueError("标签须为 0/1，分数有限且一一对应")
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    pairs = len(pos)*len(neg)
    won = sum((p > n) + .5*(p == n) for p in pos for n in neg)
    return (won/pairs if pairs else None), pairs


def grouped_auc(rows, key, weighting="equal"):
    """先在同一用户或请求内配对，再汇总有效组 AUC，并报告覆盖数。

    rows 每项含 key 指定的可哈希分组值、label=0/1、有限实数 score。
    weighting 为 equal/exposures/pairs，分别以1、组内曝光数、正负对数
    加权；单类组不加入加权分子/分母，但保留在总组数/总曝光数中。
    返回 dict：auc 为 float或None、valid_groups/total_groups、
    valid_exposures/total_exposures 四个计数，另回传 grouping_key/weighting。
    无有效组时 auc=None；跨组正负对不参与，故不能拿它替代全局AUC。
    """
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
    """无参固定7次曝光，展示整体 AUC 上升而请求内顺序完全不变。

    甲两次请求的正负分为8/7和4/3，乙5/6，丙只有未点击9；给甲每条加6。
    返回 global_auc=5/12、shifted_global_auc=7/12、3种用户汇总值、
    request_auc_and_coverage（有效3/总4请求，AUC=2/3）及顺序不变标志。
    无训练或随机抽样、不打印，分数是排序分不是点击概率。
    """
    rows = [dict(user=u, request=q, label=y, score=s) for u, q, y, s in
            [("甲", "甲1", 1, 8), ("甲", "甲1", 0, 7), ("甲", "甲2", 1, 4),
             ("甲", "甲2", 0, 3), ("乙", "乙1", 1, 5), ("乙", "乙1", 0, 6), ("丙", "丙1", 0, 9)]]
    shifted = [{**r, "score": r["score"]+(6 if r["user"] == "甲" else 0)} for r in rows]
    # global_auc 接收曝光记录列表，只取 auc_pairs 的 float/None，不限制配对组。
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
    """返回 n条既有候选中不放回取k条、至少一条正确的组合比例 float。

    n/c/k 均为非bool整数，0<=c<=n、1<=k<=n；非法时 ValueError。
    如 n=10,c=3,k=2 得1-C(7,2)/C(10,2)=8/15，不是把 c/n 代入独立
    公式的.51。c=0返回0，失败条数少于k则返回1；不代表实际选择器能选对。
    """
    if any(not isinstance(x, int) or isinstance(x, bool) for x in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("需要整数 0<=c<=n 且 1<=k<=n")
    return 1-math.comb(n-c, k)/math.comb(n, k) if n-c >= k else 1.


def pass_case():
    """无参复算10条中3条正确的 pass@2，并列出独立近似及偏置选择器反例。

    返回 dict 含 n/c/k 整数、pass_at_2=8/15、独立近似.51、Best-of-32的
    coverage/selected_correct 字典及 scope；仅精确算概率，不采样或打印。
    """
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

    两入参是等长非空字符串列表，元素仅 left/right/tie；未配对或未知值
    报 ValueError。返回 dict：A_score、A_left_score、A_right_score 和
    disagreement_fraction 均为 float，per_question 为同长度 float 列表，
    平局半分。两次都选left时同题平均.5、分歧1，不能解读成无位置偏差。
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
    """对非空有限题分数列表做有放回重采样，返回长2的95%百分位区间列表。

    values 每项已汇总同题裁决；每次抽 len(values) 个题分数再取均值。
    repetitions 应为至少2的整数，非整数会在 range 处报 TypeError；
    seed 只作用于局部 Random，不改全局种子。
    返回下/上端 float，单位同题分数；恒定输入可得零宽区间，但不证明裁判
    可靠。重复次数不足/分数非法报 ValueError；有同用户多题时应另用用户块。
    """
    if not values or repetitions < 2 or any(not math.isfinite(x) for x in values):
        raise ValueError("需要非空有限题分数与至少两次重采样")
    rng = random.Random(seed)
    estimates = sorted(sum(rng.choices(values, k=len(values)))/len(values) for _ in range(repetitions))
    return [estimates[int(.025*(repetitions-1))], estimates[int(.975*(repetitions-1))]]


def judge_case():
    """无参让8题的合成裁判总选左，核对换序映射与按题 bootstrap。

    返回 paired_judge 的5项（平均分/左右分/分歧/长8题分数列表），再加
    question_bootstrap_95_percentile_interval=[.5,.5]及 scope。
    位置偏差使A左分1、右分0；不调用真实LLM或打印，局部抽样种子固定。
    """
    # 合成裁判总选左边；没有调用模型或把这个胜率当成真实质量。
    result = paired_judge(["left"]*8, ["left"]*8)
    assert result["A_score"] == .5 and result["disagreement_fraction"] == 1
    result["question_bootstrap_95_percentile_interval"] = paired_bootstrap(result["per_question"])
    result["scope"] = "位置偏差重放；退化区间 [0.5,0.5] 不代表裁判可靠，所有题都存在换序分歧"
    return result


def slice_gate(baseline, candidate, weights, critical, tolerance=.02):
    """按固定流量权重比较各切片准确率，并检查关键人群允许的退化底线。

    baseline/candidate/weights 为同键字典，值均为[0,1]有限数、权重和1；
    critical 是需守底线的键集合，tolerance 是非负绝对差（.02=2个百分点）。
    返回 dict：before/after/delta 三个总体 float、slice_deltas 差值字典、
    release bool。整体不降且所有关键切片降幅不超阈值才放行；压线容差仅
    处理1e-12舍入误差。坏键/权重/范围报 ValueError，不估计置信区间。
    """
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
    """由同一题的新旧独赢计数返回双侧精确 McNemar p值 float。

    两入参为非负整数，分别是新对旧错/旧对新错的题数；同对同错不入分母。
    零假设下总不一致数 n 中新版获胜服从 Binomial(n,.5)，取小尾概率的2倍
    并封顶1；n=0返回1。非法计数报 ValueError。p值是零假设下的尾部
    概率，不是新版无效的概率；需独立题对与预设检验，不保证效应够大或可上线。
    """
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in (new_only, old_only)):
        raise ValueError("不一致对数应为非负整数")
    n = new_only+old_only
    if not n:
        return 1.
    tail = sum(math.comb(n, i) for i in range(min(new_only, old_only)+1)) / 2**n
    return min(1., 2*tail)


def experiment_case():
    """无参重放固定9:1流量切片门槛、100题中的12:8不一致对及超采加权。

    返回 fixed_weight_gate 嵌套字典（.795→.843但关键切片退.06、不放行），
    独赢计数/总体差.04/McNemar p≈.503445、等权.7与流量权重.86及scope。
    仅计算标量教学输入，不实际分流、做多重检验或打印。
    """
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

    x/y 为等长非空有限数列表，theta 为有限实数，单位 Y/X；返回等长 float
    列表，单位同Y。不按实验组各自中心化，应把同一分析人群的配对记录一次
    传入；错配用户可能改变协方差和效应。长度/数值不合法报 ValueError。
    """
    if len(x) != len(y) or not x or not math.isfinite(theta) or any(not math.isfinite(v) for v in list(x)+list(y)):
        raise ValueError("需要逐用户配对的非空有限 X/Y 与有限 theta")
    center = sum(x)/len(x)
    return [yi-theta*(xi-center) for xi, yi in zip(x, y)]


def cuped_summary(delta_y=.6, delta_x=.4, sigma_y=20., sigma_x=20., rho=.6, n=10000):
    """在两组等大、共同方差已知的假设下计算原始与 CUPED 效应/标准误。

    delta_y/delta_x 是实验期/实验前的组均值差，sigma_y/sigma_x 为相应正
    总体标准差，rho∈[-1,1]、每组整数人数n>=2；数值均有限，否则报错。
    返回 dict：theta=rho*sigma_y/sigma_x，raw/adjusted_effect、raw/
    adjusted_SE、variance_ratio 和两条长2的95%CI列表。默认金额单位元，
    theta单位Y/X、方差比例无量纲；SE比例为sqrt(1-rho²)，不是1-rho²。
    不是实际拟合协变量后的通用SE，更不直接适用于总点击/总曝光比率。
    """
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
    """无参用讲义的.6元/.4元差值和rho=.6，核对调整效应.36元及区间变化。

    另构造每组5名用户的前后期配对数据，共同中心化后算一次实际均值差。
    返回 cuped_summary 的8项及 paired_user_calculation_delta、scope；
    CI仍来自每组10000人的已知总体参数假设，不是10用户的估计区间。
    不拟合真实实验或打印，区间变窄却包含0正是要观察的反例。
    """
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

    image 为有限浮点 [C,H,W]，通道在前、各维>0；patch/merge 为正整数
    边长 p/m。projection 可省略，否则应为同设备/兼容dtype的有限矩阵
    [C*p*p,D]，D>0；默认每列相同的均值投影，D=2，不具备视觉理解能力。
    返回 patches [gh,gw,C*p*p] 和 merged [ceil(gh/m)*ceil(gw/m),D]，
    gh=ceil(H/p)、gw=ceil(W/p)，都保留输入/投影梯度；边缘填0并计入固定
    面积平均。坏形状/数值报错，不修改图像。投影不改变网格数，合并才减少。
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
    # [gh,gw,C*p*p] @ [C*p*p,D] → [gh,gw,D]；补齐网格前换成 [D,gh,gw]。
    mh, mw = math.ceil(gh/merge), math.ceil(gw/merge)
    grid = F.pad(projected.permute(2, 0, 1), (0, mw*merge-gw, 0, mh*merge-gh))
    # [D,mh,m,mw,m] 只平均两个块内轴(2,4)，得到 [D,mh,mw]，不能平均D。
    merged = grid.reshape(-1, mh, merge, mw, merge).mean((2, 4)).permute(1, 2, 0)
    return patches, merged.reshape(mh*mw, -1)


def visual_budget(h, w, patch, merge, text=512):
    """由像素高h/宽w、patch边长和合并边长计算视觉token预算字典。

    四个尺寸为非bool正整数；text默认512，调用方应给有限非负整数。
    实现只拒绝 text<0，不检查其类型：前两项返回int，total_tokens类型随text。
    高宽各自向上补齐再按 merge 分组，返回 raw_patches/visual_tokens/
    total_tokens；例如448×448、patch14、merge2得1024/256/768。
    不计特殊token、动态tile或真实processor规则，非法尺寸/负text报错。
    """
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in (h, w, patch, merge)) or text < 0:
        raise ValueError("尺寸/patch/merge 为正整数，text 非负")
    gh, gw = math.ceil(h/patch), math.ceil(w/patch)
    visual = math.ceil(gh/merge)*math.ceil(gw/merge)
    return {"raw_patches": gh*gw, "visual_tokens": visual, "total_tokens": visual+text}


def multimodal_case():
    """无参用[1,3,5]像素值1..15核对切块顺序、边缘补0和投影合并。

    返回 dict：tiny_patch_grid_shape=[2,3,4]、merged形状[2,2]及二维值，
    448方图/896方图两种预算字典、scope。只做规则网格数值计算，不调用
    视觉编码器或打印；不丢像素的断言检查的是补齐后的切块，不是可逆合并。
    """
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
    """读取必填 --case，设种子7与单线程后打印所选评测的JSON；无返回或写文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    print(json.dumps(CASES[args.case](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
