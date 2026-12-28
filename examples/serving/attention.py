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

    token、position 都是整数标量；本例不查词表，直接用它们构造 x:[4]。
    返回 (q,k,v)，每项都是长度 4 的 float 列表，既无 batch 轴也无 head 轴；
    三种 phase 相当于三套不同权重，内层对输入特征 i 求和，外层 j 是输出特征。
    """
    x = [math.sin((token + 1) * (j + 1)) + math.cos(position / (j + 1))
         for j in range(4)]
    return tuple([sum(x[i] * math.sin((i + 1) * (j + 2) + phase) / 2
                      for i in range(4)) for j in range(4)]
                 for phase in (0, 1, 2))


def _validate_qkv(q: list[float], keys: list[list[float]],
                  values: list[list[float]]) -> tuple[int, int]:
    """检查非空 q:[D]、K:[T,D]、V:[T,Dv]，返回正整数 (D,Dv)。

    三者为嵌套数值列表，T 是历史位置数，D 与 Dv 可不同；不修改输入。
    空历史、K/V 行数不同或参差的特征维抛 ValueError，不检查数值是否有限。
    """
    if not keys or len(keys) != len(values) or not q:
        raise ValueError("需要非空且等长的 K/V")
    d, dv = len(q), len(values[0])
    if not dv or any(len(k) != d for k in keys) or any(len(v) != dv for v in values):
        raise ValueError("K/V 特征维不一致")
    return d, dv


def attend(q: list[float], keys: list[list[float]],
           values: list[list[float]]) -> list[float]:
    """单 query 读取完整历史，返回长度 Dv 的 float 列表。

    q:[D]，keys:[T,D]，values:[T,Dv] 均为有限实数列表，T/D/Dv>0；
    无 batch/head 轴，也不在此施加因果 mask，调用者先截取可见历史。
    scores/weights 为 [T]，softmax 沿历史 T 维，不是特征维；按概率加权
    V 的每列后才消去 T。D=2 时点积除 sqrt(2)，不是除 token 数 T。
    形状错误由校验器抛 ValueError；输入不变，无打印或缓存写入。
    """
    d, dv = _validate_qkv(q, keys, values)
    scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(d) for k in keys]
    # 减最大值不改变概率，却让 exp 参数非正，避免大 logits 溢出。
    m = max(scores)
    weights = [math.exp(s - m) for s in scores]
    z = sum(weights)
    return [sum(w * v[j] for w, v in zip(weights, values)) / z for j in range(dv)]


def full_attention(tokens: list[int], window: int | None = None) -> list[list[float]]:
    """对整数 token 列表 [T] 做整段因果参照，返回 float 列表 [T,4]。

    第 t 行只看到 [max(0,t-W+1),t]，包含自己；window=None 看完整过去，
    正整数 W 限制含当前 token 在内的窗口宽度，非正窗口抛 ValueError。
    例如 T=4/W=2，最后一行只读位置 2、3；空输入返回 []，不建立持久缓存。
    """
    if window is not None and window <= 0:
        raise ValueError("窗口必须大于零")
    qkv = [project(t, i) for i, t in enumerate(tokens)]
    out = []
    for i, (q, _, _) in enumerate(qkv):
        visible = qkv[max(0, i - window + 1) if window else 0:i + 1]
        out.append(attend(q, [x[1] for x in visible], [x[2] for x in visible]))
    return out


class IncrementalAttention:
    """增量缓存保存 K/V，不保存旧 Q；窗口模式用固定物理槽覆盖旧状态。

    position 是下一 token 的绝对整数位置；slots 将物理槽号映射到
    (逻辑位置,k:[4],v:[4])。window=None 时槽随历史增长；window=W 时
    最多 W 个槽。它只模拟单层、单头数值，不含真实 LLM 的 batch/GQA。
    """

    def __init__(self, window: int | None = None):
        """建立空缓存；window 为 None 或正整数，初始逻辑位置 0，无设备分配。"""
        if window is not None and window <= 0:
            raise ValueError("窗口必须大于零")
        self.window = window
        self.position = 0
        self.slots: dict[int, tuple[int, list[float], list[float]]] = {}

    def push(self, chunk: list[int]) -> list[list[float]]:
        """chunk prefill 与逐 token decode 共用位置递增规则。

        GPU 实现会并行投影 chunk，再用 offset 下三角掩码；这里逐行计算便于
        检查。若误用 chunk 内从零开始的位置，第二块将和整段参考不等价。

        chunk 是长度 N 的整数 token 列表，返回 [N,4] 的 float 读出；空块
        返回 [] 且不改状态。每处理一项写入一对 [4] K/V，并令 position+1。
        例如已有 3 项再 push 两项，使用位置 3、4，而不是重新从 0 编号。
        """
        out = []
        for token in chunk:
            pos = self.position
            q, k, v = project(token, pos)
            slot = pos % self.window if self.window else pos
            self.slots[slot] = (pos, k, v)
            # 环形槽 0 可能装最新 token；按逻辑位置重排后，K/V 才按同序配对。
            ordered = sorted(self.slots.values(), key=lambda row: row[0])
            out.append(attend(q, [r[1] for r in ordered], [r[2] for r in ordered]))
            self.position += 1
        return out


def max_error(a: list[list[float]], b: list[list[float]]) -> float:
    """比较同形 [N,D] 数值列表，返回最大绝对误差标量；空表为 0，错形报错。"""
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        raise ValueError("比较形状不一致")
    return max((abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)), default=0.0)


def split_decode(q: list[float], keys: list[list[float]],
                 values: list[list[float]], split: int) -> list[float]:
    """按 KV 的 T 维切片并归并 (m,l,u)，而非平均各块的 softmax 输出。

    l 是 exp(score-m) 之和，u 是同一刻度的加权 V 和。GPU 可让 CTA 各处理
    一段，第二个 kernel 合并；局部输出必须携带归一化统计才能保持语义。

    q:[D]、keys:[T,D]、values:[T,Dv] 与 attend 相同；split 为每段的正整数
    token 数，最后一段可以更短，返回 [Dv] float 列表，不写缓存。
    每段 scores:[Ti]、u:[Dv]；parts 长 ceil(T/split)。不同局部最大值 mi
    要先换算到全局 m 的尺度再累加分子/分母，否则不是全局 softmax。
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

    prefix:[P] 和 branches:[R,可变 Sr] 都存整数 token；返回 R 个列表，
    第 r 项为 [Sr,4] float 读出（不返回公共前缀的输出）。空分支返回 []。
    每个 query 的可见列表只拼 prefix 与本分支已出现位置，不改调用者数据。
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
    """用内置小输入验证一种机制，返回含核对值的字典，不直接打印。

    case=prefill/window 使用固定 7 个 token；fork 用 2 个前缀+两条 2-token
    候选；split 用 3 行 KV，返回 dense/split/wrong_local_average 三个 [1]
    列表。其余字典值是误差、计数或布尔值；timing 特例返回 cached_ms、
    full_prefix_ms 两个真实 CPU 中位数和计量说明，包含预热/重复计算副作用。
    正确路径须通过断言，故意错误路径须出现可观测误差；未知 case 抛 ValueError。
    """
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
            """消费闭包中的 7 个 token；cached 选逐项追加或整前缀重算，返回 None。"""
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
    """读取 --case（默认 prefill），执行断言后把实验字典打印成 JSON，返回 None。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["prefill", "split", "window", "fork", "timing"], default="prefill")
    print(json.dumps(demo(parser.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
