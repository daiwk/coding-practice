"""精确拒绝采样式投机解码，三个 token 的 Markov 模型作为可枚举参照。

target 验证在 Python 中顺序计算分布，但逻辑上一次取得草稿路径各位置 p；
GPU 可用带因果掩码的一次 target forward 替换。这里统计验证轮数而非虚构
GPU 加速比；不实现双模型 KV 回滚。首拒绝后的 target/draft 缓存应截断到
已接受前缀，不能继续使用拒绝路径的 KV（这是生产接入仍需实现的步骤）。
"""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
import math
import random


def validate(p: list[float]) -> None:
    """检查词表分布 p:[V] 非空、有限非负且总和距1≤1e-12；不合格报错，成功 None。"""
    if not p or any(not math.isfinite(x) or x < 0 for x in p) or not math.isclose(sum(p), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError("需要合法概率分布")


def categorical(p: list[float], rng: random.Random) -> int:
    """从概率列表 p:[V] 采一个整数词表下标 0..V-1，推进传入 RNG、不改 p。

    用累积概率划分 [0,1)；若和的微小舍入使 u 落在末尾空隙，就返回最后一个
    正概率下标，不能误选零概率项。先校验分布，无效时抛 ValueError。
    """
    validate(p)
    u, total = rng.random(), 0.0
    for i, mass in enumerate(p):
        total += mass
        if u < total:
            return i
    return max(i for i, mass in enumerate(p) if mass > 0)


def residual_distribution(p: list[float], q: list[float]) -> list[float]:
    """返回拒绝后的补采样分布 normalize(max(p-q,0))，长度仍为词表 V。

    p/q 都是合法 [V] 概率列表，不修改输入；p比q少的概率不能拿来补偿，
    所以先截到0再归一化。词表不同或 p=q（根本没有拒绝质量）抛 ValueError。
    """
    validate(p)
    validate(q)
    if len(p) != len(q):
        raise ValueError("词表必须一致")
    positive = [max(a - b, 0) for a, b in zip(p, q)]
    z = sum(positive)
    if z == 0:
        raise ValueError("p=q 没有拒绝事件，不能进入补采样")
    return [v / z for v in positive]


def first_token_law(p: list[float], q: list[float]) -> list[float]:
    """枚举提议 x 和拒绝分支，证明交付概率 = min(p,q)+(p-q)+ = p。

    q(x)=0 的项不会被提议，但仍可通过补采样交付，不能错误地强制 p/q。

    p/q 是同长度 [V] 合法概率列表，返回 [V] 的交付概率而不是随机 token。
    逐词表元素相加接受质量与拒绝补偿，适合与 p 做确定性数值对照；不推进 RNG。
    """
    validate(p)
    validate(q)
    if len(p) != len(q):
        raise ValueError("词表必须一致")
    accepted = [min(a, b) for a, b in zip(p, q)]
    # 用正部之和计算拒绝质量，避免近似相等时 1-sum(min) 的消减误差。
    reject = sum(max(a - b, 0) for a, b in zip(p, q))
    if reject == 0:
        return accepted
    residual = residual_distribution(p, q)
    return [a + reject * r for a, r in zip(accepted, residual)]


TARGET = [[.1, .7, .2], [.6, .1, .3], [.2, .2, .6]]
DRAFT = [[.4, .5, .1], [.5, .2, .3], [.1, .4, .5]]


def speculative_generate(count: int, draft_length: int, rng: random.Random,
                         target: list[list[float]] = TARGET,
                         draft: list[list[float]] = DRAFT) -> tuple[list[int], dict]:
    """用小 Markov 模型执行提议、左到右验证、首拒绝补采样及全接受 bonus。

    target/draft 都是 [V,V] 概率列表：行是上一 token 的ID，列是下一ID，
    每行须和为1，初始条件固定为上一ID=0。count=N≥0、draft_length=k>0；
    rng 是调用者独立 RNG。返回 (输出ID列表[N],统计字典)，统计含 target
    验证轮数、提议/接受草稿 token 数和拒绝轮数；N=0 返回空列表与全零计数。
    会推进 rng，不改转移矩阵；无模型/设备或缓存副作用，长度/概率错误报错。

    一轮候选长 L≤k，ps/qs 为 [L,V] 路径条件分布。拒绝第 i 项后，i+1
    以后的条件前缀已失效，必须 break；全接受时才从 bonus:[V] 多发一项。
    统计轮数不是 target 单步耗时，更不是 GPU 加速比。
    """
    if count < 0 or draft_length <= 0:
        raise ValueError("输出长度非负，草稿长度为正")
    if len(target) != len(draft) or not target or any(len(p) != len(target) for p in target + draft):
        raise ValueError("转移矩阵必须是同词表方阵")
    for row in target + draft:
        validate(row)
    output, rounds, accepted, proposed, rejected = [], 0, 0, 0, 0
    while len(output) < count:
        previous = output[-1] if output else 0
        candidates, qs, ps = [], [], []
        state = previous
        for _ in range(min(draft_length, count - len(output))):
            q = draft[state]
            x = categorical(q, rng)
            candidates.append(x)
            qs.append(q)
            ps.append(target[state])
            state = x
        bonus = target[state]
        rounds += 1
        proposed += len(candidates)
        for x, p, q in zip(candidates, ps, qs):
            # x 由 q 采样，所以 q[x]>0；不对词表所有元素无条件做除法。
            if rng.random() < min(1.0, p[x] / q[x]):
                output.append(x)
                accepted += 1
            else:
                output.append(categorical(residual_distribution(p, q), rng))
                rejected += 1
                break  # 后面的候选条件前缀已经变了，必须丢弃。
        else:
            if len(output) < count:
                output.append(categorical(bonus, rng))
    return output, {"target_validation_rounds": rounds, "accepted_draft_tokens": accepted,
                    "proposed_draft_tokens": proposed, "rejected_rounds": rejected}


def demo() -> dict:
    """用内置3词表转移矩阵核对精确概率和固定种子生成，不需要调用者输入。

    枚举三行首 token 交付律，再用 seed=17 抽12000条双token序列核对
    联合概率 target[0,a]*target[a,b]；seed=7 生成20项，并用完美草稿确认
    每轮3草稿+1 bonus 共5轮。返回字典含两种误差标量、samples=12000、
    output_tokens=20及轮次/接受数，不返回整条样本、不打印，无全局 RNG 变化。
    """
    laws = [first_token_law(p, q) for p, q in zip(TARGET, DRAFT)]
    exact_error = max(abs(a - b) for law, ref in zip(laws, TARGET) for a, b in zip(law, ref))
    assert exact_error < 1e-12
    # 不只看首 token：连续生成两步，和 target 的联合分布逐项比较。
    rng, n, counts = random.Random(17), 12000, Counter()
    for _ in range(n):
        sample, _ = speculative_generate(2, 2, rng)
        counts[tuple(sample)] += 1
    joint_error = max(abs(counts[a, b] / n - TARGET[0][a] * TARGET[a][b])
                      for a, b in itertools.product(range(3), repeat=2))
    assert joint_error < .02
    output, stats = speculative_generate(20, 3, random.Random(7))
    same, perfect = speculative_generate(20, 3, random.Random(7), TARGET, TARGET)
    assert len(output) == len(same) == 20 and perfect["target_validation_rounds"] == 5
    return {"exact_first_token_distribution_error": exact_error,
            "seeded_joint_distribution_max_error": joint_error, "samples": n,
            "output_tokens": len(output), **stats,
            "perfect_draft_validation_rounds_for_20_tokens": perfect["target_validation_rounds"]}


def main() -> None:
    """无业务 CLI 参数，执行内置概率断言并打印统计 JSON，正常返回 None。"""
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(demo(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
