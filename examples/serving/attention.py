"""单层因果注意力的数值参照：缓存、分块、分叉、窗口和 split-K。

仅用 Python float（通常为双精度）。这不是 Transformer 质量或 GPU 性能模型。
GPU 可搬运的核心是投影 GEMM、带绝对位置的掩码、KV gather 和归约；
Python 循环是故意保留的透明参考，不声称复现 FlashAttention 的片上访存。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time


def project(token: int, position: int) -> tuple[list[float], list[float], list[float]]:
    """固定的 4 维嵌入和三个 [4,4] 投影；位置编码是正弦加法，非 RoPE。

    position 始终是逻辑位置，不能使用页槽/环形槽编号代替。权重由解析式
    固定，避免依赖全局随机状态，也让整段与增量路径共享完全相同的输入。
    """
    x = [math.sin((token + 1) * (j + 1)) + math.cos(position / (j + 1))
         for j in range(4)]
    return tuple([sum(x[i] * math.sin((i + 1) * (j + 2) + phase) / 2
                      for i in range(4)) for j in range(4)]
                 for phase in (0, 1, 2))


def _validate_qkv(q: list[float], keys: list[list[float]],
                  values: list[list[float]]) -> tuple[int, int]:
    if not keys or len(keys) != len(values) or not q:
        raise ValueError("需要非空且等长的 K/V")
    d, dv = len(q), len(values[0])
    if not dv or any(len(k) != d for k in keys) or any(len(v) != dv for v in values):
        raise ValueError("K/V 特征维不一致")
    return d, dv


def attend(q: list[float], keys: list[list[float]],
           values: list[list[float]]) -> list[float]:
    """q:[D]，K:[T,D]，V:[T,Dv]；softmax 沿历史 T 维，不是特征维。"""
    d, dv = _validate_qkv(q, keys, values)
    scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(d) for k in keys]
    # 减最大值不改变概率，却让 exp 参数非正，避免大 logits 溢出。
    m = max(scores)
    weights = [math.exp(s - m) for s in scores]
    z = sum(weights)
    return [sum(w * v[j] for w, v in zip(weights, values)) / z for j in range(dv)]


def full_attention(tokens: list[int], window: int | None = None) -> list[list[float]]:
    """每行只看到 [max(0,t-W+1), t]；window=None 是全注意力参照。"""
    if window is not None and window <= 0:
        raise ValueError("窗口必须大于零")
    qkv = [project(t, i) for i, t in enumerate(tokens)]
    out = []
    for i, (q, _, _) in enumerate(qkv):
        visible = qkv[max(0, i - window + 1) if window else 0:i + 1]
        out.append(attend(q, [x[1] for x in visible], [x[2] for x in visible]))
    return out


class IncrementalAttention:
    """增量缓存保存 K/V，不保存旧 Q；窗口模式用固定物理槽覆盖旧状态。"""

    def __init__(self, window: int | None = None):
        if window is not None and window <= 0:
            raise ValueError("窗口必须大于零")
        self.window = window
        self.position = 0
        self.slots: dict[int, tuple[int, list[float], list[float]]] = {}

    def push(self, chunk: list[int]) -> list[list[float]]:
        """chunk prefill 与逐 token decode 共用位置递增规则。

        GPU 实现会并行投影 chunk，再用 offset 下三角掩码；这里逐行计算便于
        检查。若误用 chunk 内从零开始的位置，第二块将和整段参考不等价。
        """
        out = []
        for token in chunk:
            pos = self.position
            q, k, v = project(token, pos)
            slot = pos % self.window if self.window else pos
            self.slots[slot] = (pos, k, v)
            ordered = sorted(self.slots.values(), key=lambda row: row[0])
            out.append(attend(q, [r[1] for r in ordered], [r[2] for r in ordered]))
            self.position += 1
        return out


def max_error(a: list[list[float]], b: list[list[float]]) -> float:
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        raise ValueError("比较形状不一致")
    return max((abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)), default=0.0)


def split_decode(q: list[float], keys: list[list[float]],
                 values: list[list[float]], split: int) -> list[float]:
    """按 KV 的 T 维切片并归并 (m,l,u)，而非平均各块的 softmax 输出。

    l 是 exp(score-m) 之和，u 是同一刻度的加权 V 和。GPU 可让 CTA 各处理
    一段，第二个 kernel 合并；局部输出必须携带归一化统计才能保持语义。
    """
    d, dv = _validate_qkv(q, keys, values)
    if split <= 0:
        raise ValueError("split 必须为正数")
    parts = []
    for start in range(0, len(keys), split):
        ks, vs = keys[start:start + split], values[start:start + split]
        scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(d) for k in ks]
        m = max(scores)
        e = [math.exp(s - m) for s in scores]
        u = [sum(w * v[j] for w, v in zip(e, vs)) for j in range(dv)]
        parts.append((m, sum(e), u))
    m = max(p[0] for p in parts)
    z = sum(math.exp(mi - m) * li for mi, li, _ in parts)
    return [sum(math.exp(mi - m) * ui[j] for mi, _, ui in parts) / z
            for j in range(dv)]


def fork_attention(prefix: list[int], branches: list[list[int]],
                   leak: bool = False) -> list[list[list[float]]]:
    """把独立候选放在一条物理序列，但用祖先可见关系隔离分支。

    每个候选逻辑位置从 len(prefix) 起算。普通物理三角掩码会让后一个候选
    读到前一个候选；leak=True 是有意的反例，不可用于实际推理。
    """
    shared = [project(t, i) for i, t in enumerate(prefix)]
    previous, result = [], []
    for branch in branches:
        own = [project(t, len(prefix) + j) for j, t in enumerate(branch)]
        rows = []
        for j, (q, _, _) in enumerate(own):
            visible = shared + (previous if leak else []) + own[:j + 1]
            rows.append(attend(q, [r[1] for r in visible], [r[2] for r in visible]))
        result.append(rows)
        previous += own
    return result


def demo(case: str) -> dict:
    tokens = [3, 1, 4, 1, 5, 9, 2]
    if case == "prefill":
        cache = IncrementalAttention()
        got = cache.push(tokens[:3]) + cache.push(tokens[3:5]) + cache.push(tokens[5:])
        err = max_error(got, full_attention(tokens))
        assert err < 1e-12 and cache.position == 7
        # 完整前缀每次重新投影 1+...+7=28 个位置，增量只投影 7 个。
        return {"max_abs_error": err, "cached_projection_tokens": 7,
                "repeated_prefix_projection_tokens": 28, "cached_kv_rows": len(cache.slots)}
    if case == "split":
        q = [1000.0, 0.0]
        keys, values = [[1.0, 0.0], [0.0, 0.0], [1.001, 0.0]], [[0.0], [8.0], [10.0]]
        ref, got = attend(q, keys, values), split_decode(q, keys, values, 2)
        wrong = [(attend(q, keys[:2], values[:2])[0] + attend(q, keys[2:], values[2:])[0]) / 2]
        assert abs(got[0] - ref[0]) < 1e-12 and abs(wrong[0] - ref[0]) > 1
        return {"dense": ref, "split": got, "wrong_local_average": wrong}
    if case == "window":
        cache = IncrementalAttention(window=3)
        got = cache.push(tokens)
        err = max_error(got, full_attention(tokens, window=3))
        changed = max_error(got, full_attention(tokens))
        assert err < 1e-12 and len(cache.slots) == 3 and changed > .01
        return {"window_error": err, "full_attention_difference": changed,
                "physical_slots": 3, "logical_next_position": cache.position}
    if case == "fork":
        prefix, branches = [1, 2], [[3, 4], [5, 6]]
        got = fork_attention(prefix, branches)
        ref = [full_attention(prefix + b)[len(prefix):] for b in branches]
        wrong = fork_attention(prefix, branches, leak=True)
        err = max(max_error(a, b) for a, b in zip(got, ref))
        leak = max_error(wrong[1], ref[1])
        assert err < 1e-12 and leak > .01
        return {"fork_error": err, "triangular_mask_leak_error": leak,
                "independent_projection_tokens": 8, "shared_projection_tokens": 6}
    if case == "timing":
        # 真正的 CPU wall clock，和其他模块的合成毫秒严格分开；不设速度比断言。
        def run(cached):
            c = IncrementalAttention()
            for i in range(1, len(tokens) + 1):
                if cached:
                    c.push(tokens[i - 1:i])
                else:
                    full_attention(tokens[:i])
        for mode in (True, False):
            run(mode)
        times = {}
        for mode in (True, False):
            samples = []
            for _ in range(5):
                start = time.perf_counter_ns()
                run(mode)
                samples.append((time.perf_counter_ns() - start) / 1e6)
            times["cached_ms" if mode else "full_prefix_ms"] = statistics.median(samples)
        return {"measurement": "CPU Python float wall clock, median of 5, no network/GPU",
                "tokens": len(tokens), **times}
    raise ValueError(case)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["prefill", "split", "window", "fork", "timing"], default="prefill")
    print(json.dumps(demo(parser.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
