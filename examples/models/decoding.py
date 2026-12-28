"""采样、Trie 约束与 Best-of-N；输入是显式小分布，不加载语言模型。"""

import argparse
import itertools
import json
import math
import random


def sampling_distribution(logits, temperature=1.0, top_k=None, top_p=1.0):
    """约定顺序：温度 → Top-k → 重新归一化 → nucleus → 再归一化。

    返回与原词表同长的概率数组。平局按 token 下标升序，Top-p 保留
    第一个令累计概率达到阈值的 token；不使用“累计值 > p 就删除当前项”
    的错误写法。T=0 不代入公式，贪心需要调用者显式另选 argmax。
    """
    if not logits or not all(math.isfinite(x) for x in logits):
        raise ValueError("logits 必须是非空有限数列")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature 必须为正有限数")
    if not 0 < top_p <= 1 or (top_k is not None and
                              (not isinstance(top_k, int) or not 1 <= top_k <= len(logits))):
        raise ValueError("0 < top_p <= 1；1 <= top_k <= 词表大小")
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    order = order[:top_k] if top_k is not None else order
    # 先减最大 logit 再除温度，避免正指数溢出；极小温度可产生 -inf，exp 为0。
    maximum = max(logits)
    weights = [math.exp((logits[i] - maximum) / temperature) for i in order]
    total = math.fsum(weights)
    kept, cumulative = [], 0.0
    for index, weight in zip(order, weights):
        kept.append((index, weight))
        cumulative = math.fsum((cumulative, weight / total))
        # 对刚好等于阈值的浮点边界给予舍入容差，避免0.5+0.3多留一项。
        # p=1 单独处理，不能因容差意外删除非零的长尾。
        if top_p < 1 and cumulative >= top_p - 1e-15:
            break
    normalizer = math.fsum(weight for _, weight in kept)
    result = [0.0] * len(logits)
    for index, weight in kept:
        result[index] = weight / normalizer
    return result


def inverse_cdf(probabilities, u):
    """把固定抽样点 U∈[0,1) 落入半开 CDF 区间；零概率项不可被选中。"""
    if (not probabilities or not 0 <= u < 1 or
            any(not math.isfinite(p) or p < 0 for p in probabilities) or
            not math.isclose(math.fsum(probabilities), 1.0, abs_tol=1e-12)):
        raise ValueError("需要归一化分布及 0 <= U < 1")
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if probability > 0 and u < cumulative:
            return index
    # 只修复 CDF 求和舍入；不能回退到可能已被过滤的词表末项。
    return max(i for i, p in enumerate(probabilities) if p > 0)


class Trie:
    """用tuple token序列建前缀无歧义的编码树；变长编码应显式加入EOS。

    不允许一条裸编码同时又是另一条编码的前缀，否则“此处结束”缺少一个
    模型概率，不能把prefix事件与完整序列事件混排。EOS作为普通token显式
    建树和打分，不在到叶子时偷偷补一个概率为1的模型终止事件。
    """

    def __init__(self, sequences):
        self.children = {}
        self.terminals = set()
        for sequence in sequences:
            prefix = ()
            for token in sequence:
                self.children.setdefault(prefix, set()).add(token)
                prefix += (token,)
            self.terminals.add(prefix)
        if not self.terminals or () in self.terminals:
            raise ValueError("至少一个非空编码，不接受空叶子")
        if any(prefix in self.children for prefix in self.terminals):
            raise ValueError("裸编码存在终止歧义；变长编码请显式加入EOS")


def constrained_beam(trie, conditional, width, local_normalize=False):
    """在合法子节点上展开，保留全词表概率或在当前子节点集合上条件化。

    conditional(prefix) 返回完整词表的条件概率字典，而非已过滤分布。
    到终止叶子后加入完成队列、不再展开，不混用长度惩罚。
    有限 Trie 保证终止。此处 beam 仅剪裁活跃前缀，返回全部已完成路径。
    """
    if not isinstance(width, int) or width <= 0:
        raise ValueError("width 必须为正整数")
    active, complete = [((), 0.0)], []
    while active:
        expanded = []
        for prefix, score in active:
            if prefix in trie.terminals:
                complete.append((prefix, score))
            children = trie.children.get(prefix, set())
            if not children:
                continue
            distribution = conditional(prefix)
            if (any(p < 0 or not math.isfinite(p) for p in distribution.values()) or
                    not math.isclose(math.fsum(distribution.values()), 1.0, abs_tol=1e-12)):
                raise ValueError("模型必须给出全词表归一化分布")
            z = math.fsum(distribution.get(token, 0.0) for token in children)
            if z == 0:
                continue  # 全部合法子节点概率为0，不能计算log(0)或制造均匀分布。
            for token in sorted(children):
                probability = distribution.get(token, 0.0)
                if probability > 0:
                    increment = math.log(probability) - (math.log(z) if local_normalize else 0)
                    expanded.append((prefix + (token,), score + increment))
        active = sorted(expanded, key=lambda row: (-row[1], row[0]))[:width]
    return sorted(complete, key=lambda row: (-row[1], row[0]))


def best_of_n_exact(n, success_rates, tpr, fpr):
    """精确枚举二元验证器的联合事件，避免把 oracle 当成交付准确率。

    先等权抽题型 p，同题 n 份候选在该 p 下独立，因共享题型而有边际相关性。
    每个候选有(正确性,验证标记)四类。选择器优先从标记通过者均匀选择；
    若都未通过则在全部候选中均匀选择。同分随机的期望用比例精确计算。
    这是题目难度混合的概率模型，不是实际 LLM 或 verifier 质量评测。
    """
    if not isinstance(n, int) or not 1 <= n <= 8:
        raise ValueError("枚举只用于 1..8 个小候选")
    if not success_rates or any(not 0 <= p <= 1 for p in [*success_rates, tpr, fpr]):
        raise ValueError("成功率及 TPR/FPR 必须在[0,1]")
    oracle = selected = 0.0
    labels = [(True, True), (True, False), (False, True), (False, False)]
    for p in success_rates:
        masses = [p * tpr, p * (1 - tpr), (1 - p) * fpr, (1 - p) * (1 - fpr)]
        oracle += 1 - (1 - p) ** n
        for outcomes in itertools.product(range(4), repeat=n):
            mass = math.prod(masses[i] for i in outcomes)
            passed = [labels[i][0] for i in outcomes if labels[i][1]]
            pool = passed or [labels[i][0] for i in outcomes]
            selected += mass * sum(pool) / len(pool)
    return {"oracle": oracle / len(success_rates), "selected": selected / len(success_rates),
            "iid_marginal_oracle": 1 - (1 - math.fsum(success_rates) / len(success_rates)) ** n,
            "candidates_per_task": n, "verifier_calls_per_task": n}


def sampling_case():
    logits = [math.log(p) for p in [0.5, 0.3, 0.15, 0.05]]
    probabilities = sampling_distribution(logits, top_p=0.8)
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in
               zip(probabilities, [0.625, 0.375, 0, 0]))
    rng = random.Random(17)
    samples = [inverse_cdf(probabilities, rng.random()) for _ in range(12)]
    assert set(samples) <= {0, 1}
    # 在top-k归一化后再做top-p：k=2、p=.6时只剩第一项；直接top-p则剩两项。
    ordered = sampling_distribution(logits, top_k=2, top_p=0.6)
    assert ordered == [1.0, 0.0, 0.0, 0.0]
    return {"probabilities": probabilities, "seed17_samples": samples, "k2_p06": ordered}


def beam_case():
    trie = Trie([("A", "1"), ("A", "2"), ("B", "1")])
    distributions = {(): {"A": .6, "B": .4}, ("A",): {"1": .6, "2": .4},
                     ("B",): {"1": .1, "2": .9}}
    raw = constrained_beam(trie, distributions.__getitem__, 3)
    local = constrained_beam(trie, distributions.__getitem__, 3, True)
    assert raw[0][0] == ("A", "1") and local[0][0] == ("B", "1")
    assert math.isclose(math.exp(raw[0][1]), .36)
    assert math.isclose(math.exp(local[0][1]), .4)
    narrow = constrained_beam(trie, distributions.__getitem__, 1, True)
    assert narrow[0][0] == ("A", "1")  # B在首轮被剪掉，增宽并不修复目标差异。
    return {"original": [("".join(p), math.exp(s)) for p, s in raw],
            "local": [("".join(p), math.exp(s)) for p, s in local],
            "width1_local_winner": "".join(narrow[0][0])}


def best_of_n_case():
    iid = best_of_n_exact(4, [.4], 1, 0)
    correlated = best_of_n_exact(4, [0, .8], 1, 0)
    blind = best_of_n_exact(4, [.4], .5, .5)
    assert math.isclose(iid["selected"], .8704)
    assert correlated["oracle"] < iid["oracle"]
    assert math.isclose(blind["selected"], .4)
    assert blind["selected"] <= blind["oracle"]
    return {"perfect_iid": iid, "shared_difficulty": correlated, "blind_verifier": blind}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["sampling", "beam", "best-of-n"], required=True)
    case = parser.parse_args().case
    print(json.dumps({"case": case, **{"sampling": sampling_case, "beam": beam_case,
                      "best-of-n": best_of_n_case}[case]()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
