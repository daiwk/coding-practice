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

    logits是长度V>0的有限实数序列，不是已经归一化的概率；正温度缩放分差。
    top_k=None不按个数截断，否则须为1..V的整数；top_p在(0,1]。
    返回长度V的list[float]，仍按原token ID排列，被删项为0、总和为1，
    并非按概率降序返回。这里只算分布、不抽样、不改输入或全局随机状态。
    例如log([.5,.3,.15,.05])且p=.8返回[.625,.375,0,0]。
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
    # order/weights按分数降序；此处的累计质量分母是top-k留下的total，
    # 不是原全词表质量，因此同时启用k/p时处理顺序会改变支持集。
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
    """把U∈[0,1)落入词表顺序的半开CDF区间，返回一个int token下标。

    probabilities是长度V>0、非负有限且和约等于1的序列，不要求降序；
    u由调用者提供，本函数不产生随机数。对[.625,.375]，u<.625选0，
    u=.625选1；概率0的项即使恰好处于边界也不可入选。非法输入抛ValueError。
    """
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

    children把tuple前缀映射到下一token的set，terminals存完整编码tuple。
    token须可哈希；束搜索还要求token之间及同长路径可排序以打破平局。
    """

    def __init__(self, sequences):
        """遍历非空编码序列，保存节点与终止叶；拒绝空码或裸码前缀冲突，无返回值。"""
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

    trie为Trie对象；conditional接收tuple前缀，返回{token:非负有限概率}，
    全词表质量须为1，缺失的合法token视为0；width是正整数活跃束宽。
    local_normalize=False累加原log概率，True每步再减log(合法质量)。
    返回list[(完整token tuple,累计log分数float)]，按分数降序、同分按
    路径字典序；返回数不一定等于width，死分支可能使结果为空。不缓存KV，
    也不添加长度惩罚；若conditional自身有副作用，本函数不会隔离它。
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
                    # 同一前缀的子节点共用z，但不同前缀的z不同。
                    # 如B下唯一合法项原概率.1，局部概率变1，可反转完整路径排名。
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

    n为1..8整数；success_rates是非空题型成功率序列，tpr/fpr分别是正确/
    错误候选被验证通过的概率，均在[0,1]。返回dict：oracle是真实题型混合下
    候选覆盖概率，selected是最终选中正确答案的概率，iid_marginal_oracle
    是忽略题型相关性的独立近似，最后两个整数是每题候选/验证次数。
    无采样副作用；枚举量为题型数×4**n，所以限制小n，而非生产大N实现。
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
            # passed只收验证通过者的“是否正确”，不是通过概率；空时才回退全池。
            # sum(pool)/len(pool)是均匀打破同分的成功期望，再乘此联合事件的质量。
            passed = [labels[i][0] for i in outcomes if labels[i][1]]
            pool = passed or [labels[i][0] for i in outcomes]
            selected += mass * sum(pool) / len(pool)
    return {"oracle": oracle / len(success_rates), "selected": selected / len(success_rates),
            "iid_marginal_oracle": 1 - (1 - math.fsum(success_rates) / len(success_rates)) ** n,
            "candidates_per_task": n, "verifier_calls_per_task": n}


def sampling_case():
    """以四项概率和局部seed17抽12次，断言p边界及先k后p；返回三个列表组成的字典。

    无参数、不打印：probabilities与k2_p06长度4且按token ID顺序，
    seed17_samples长度12、每项是实际抽到的ID，不返回文本。
    """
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
    """穷举小Trie的A1/A2/B1，对照两种评分与束宽1的剪枝；无参数、不打印。

    返回dict中original/local各含3个(编码字符串,路径概率float)，按各自分数
    降序；width1_local_winner是字符串。使用exp展示分数，不改变搜索的log累计。
    """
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
    """固定N=4比较独立p=.4、共享难度和盲验证器，断言.8704上界不能当交付率。

    无参数；返回perfect_iid/shared_difficulty/blind_verifier三个子字典，
    子字典字段同best_of_n_exact；仅精确概率枚举，不打印或调用真实模型。
    """
    iid = best_of_n_exact(4, [.4], 1, 0)
    correlated = best_of_n_exact(4, [0, .8], 1, 0)
    blind = best_of_n_exact(4, [.4], .5, .5)
    assert math.isclose(iid["selected"], .8704)
    assert correlated["oracle"] < iid["oracle"]
    assert math.isclose(blind["selected"], .4)
    assert blind["selected"] <= blind["oracle"]
    return {"perfect_iid": iid, "shared_difficulty": correlated, "blind_verifier": blind}


def main():
    """解析--case并打印所选分布/搜索/验证实验的JSON；不写文件，正常返回None。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["sampling", "beam", "best-of-n"], required=True)
    case = parser.parse_args().case
    print(json.dumps({"case": case, **{"sampling": sampling_case, "beam": beam_case,
                      "best-of-n": best_of_n_case}[case]()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
