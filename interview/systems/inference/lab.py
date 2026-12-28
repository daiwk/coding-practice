"""CPU 参考实现：分页 KV、GQA 在线分块 softmax、解析 roofline 与延迟口径。"""
import argparse
import heapq
import json
import math
import random
from dataclasses import asdict, dataclass


def positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须为正整数")


class PagedKV:
    """单层 KV：[token, kv_head, dim]；每个 sequence 有独占页，不做前缀共享。"""

    def __init__(self, page_size, num_pages, kv_heads, dim):
        for name, value in locals().copy().items():
            if name != "self":
                positive_int(name, value)
        self.page_size, self.num_pages = page_size, num_pages
        self.kv_heads, self.dim = kv_heads, dim
        self.free = list(range(num_pages))
        self.pages = {}
        self.tables = {}
        self.lengths = {}

    def _validate_head_matrix(self, matrix, heads):
        if len(matrix) != heads or any(len(row) != self.dim for row in matrix):
            raise ValueError("head/dim 形状不匹配")
        if any(not math.isfinite(x) for row in matrix for x in row):
            raise ValueError("KV/Q 必须为有限数值")

    def append(self, seq, keys, values):
        """整个 append 原子式检查容量/形状；失败时不修改页表或已有 token。"""
        if len(keys) != len(values) or not keys:
            raise ValueError("K/V token 数必须相等且非空")
        for k, v in zip(keys, values):
            self._validate_head_matrix(k, self.kv_heads)
            self._validate_head_matrix(v, self.kv_heads)
        old = self.lengths.get(seq, 0)
        existing = self.tables.get(seq, [])
        total = old + len(keys)
        needed = (total + self.page_size - 1) // self.page_size - len(existing)
        if needed > len(self.free):
            raise MemoryError("KV 页耗尽：本次 append 未产生部分写入")
        table = self.tables.setdefault(seq, [])
        for _ in range(needed):
            page_id = heapq.heappop(self.free)
            self.pages[page_id] = [None] * self.page_size
            table.append(page_id)
        for i, (k, v) in enumerate(zip(keys, values), start=old):
            page_id = table[i // self.page_size]
            # 拷贝输入，避免调用者修改列表污染缓存。
            self.pages[page_id][i % self.page_size] = (
                tuple(tuple(row) for row in k), tuple(tuple(row) for row in v))
        self.lengths[seq] = total

    def blocks(self, seq):
        """只暴露有效 token，末页空槽不参与 softmax。"""
        length = self.lengths[seq]
        for logical, page_id in enumerate(self.tables[seq]):
            start = logical * self.page_size
            yield start, self.pages[page_id][:min(self.page_size, length - start)]

    def release(self, seq):
        table = self.tables.pop(seq)  # 未知/重复释放抛 KeyError。
        self.lengths.pop(seq)
        for page_id in table:
            del self.pages[page_id]
            heapq.heappush(self.free, page_id)

    def stats(self):
        live = sum(self.lengths.values())
        slots = len(self.pages) * self.page_size
        return {"live_tokens": live, "allocated_slots": slots,
                "slack_slots": slots - live, "free_pages": len(self.free)}

    def attend(self, seq, query, position):
        """GQA 单 query 前向；position 是缓存中绝对位置，因果约束 j<=position。"""
        if seq not in self.lengths:
            raise KeyError(seq)
        if (isinstance(position, bool) or not isinstance(position, int)
                or not 0 <= position < self.lengths[seq]):
            raise ValueError("position 必须是有效的缓存绝对位置")
        hq = len(query)
        positive_int("query_heads", hq)
        if hq % self.kv_heads:
            raise ValueError("query_heads 必须是 kv_heads 的整数倍")
        self._validate_head_matrix(query, hq)
        outputs = []
        group = hq // self.kv_heads
        for h, q in enumerate(query):
            kh = h // group
            maximum, denominator = -math.inf, 0.0
            numerator = [0.0] * self.dim
            for start, block in self.blocks(seq):
                if start > position:
                    break
                visible = block[:position - start + 1]
                scores = [sum(a * b for a, b in zip(q, k[kh])) / math.sqrt(self.dim)
                          for k, _ in visible]
                new_max = max(maximum, max(scores))
                correction = math.exp(maximum - new_max)  # 第一个块 exp(-inf)=0。
                weights = [math.exp(s - new_max) for s in scores]
                denominator = correction * denominator + sum(weights)
                numerator = [correction * old + sum(w * token[1][kh][d]
                             for w, token in zip(weights, visible))
                             for d, old in enumerate(numerator)]
                maximum = new_max
            outputs.append([x / denominator for x in numerator])
        return outputs


def dense_attention(query, keys, values, position):
    """朴素独立 oracle：一次性建立完整可见分数向量、一次 softmax。"""
    if not keys or len(keys) != len(values):
        raise ValueError("K/V 必须非空且等长")
    kvh, dim = len(keys[0]), len(keys[0][0])
    # 共用输入校验，不复用分块/页表/softmax 算法。
    validator = PagedKV(1, 1, kvh, dim)
    if not query or len(query) % kvh:
        raise ValueError("GQA 头数不匹配")
    validator._validate_head_matrix(query, len(query))
    for k, v in zip(keys, values):
        validator._validate_head_matrix(k, kvh)
        validator._validate_head_matrix(v, kvh)
    if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < len(keys):
        raise ValueError("position 越界")
    result = []
    for h, q in enumerate(query):
        kh = h // (len(query) // kvh)
        scores = [sum(q[d] * k[kh][d] for d in range(dim)) / math.sqrt(dim)
                  for k in keys[:position + 1]]
        maximum = max(scores)
        weights = [math.exp(s - maximum) for s in scores]
        normalizer = sum(weights)
        result.append([sum(w * v[kh][d] for w, v in zip(weights, values)) / normalizer
                       for d in range(dim)])
    return result


@dataclass(frozen=True)
class Model:
    params: int = 7_000_000_000
    layers: int = 32
    query_heads: int = 32
    kv_heads: int = 8
    dim: int = 128
    element_bytes: int = 2

    def validate(self):
        for name, value in asdict(self).items():
            positive_int(name, value)
        if self.query_heads % self.kv_heads:
            raise ValueError("query_heads 必须被 kv_heads 整除")

    @property
    def kv_bytes_per_token(self):
        return 2 * self.layers * self.kv_heads * self.dim * self.element_bytes


def roofline(model, batch=1, prompt=2048, old_context=2048,
             tflops=100.0, bandwidth_gbs=1000.0):
    """单设备、一次权重读取、理想 GQA KV 复用的乐观解析下界，非耗时预测。"""
    model.validate()
    for name, value in (("batch", batch), ("prompt", prompt), ("old_context", old_context)):
        positive_int(name, value)
    if not all(math.isfinite(x) and x > 0 for x in (tflops, bandwidth_gbs)):
        raise ValueError("TFLOP/s 与 GB/s 必须有限且 >0")
    m = model
    weights = m.params * m.element_bytes
    kv = m.kv_bytes_per_token
    # GEMM 的 multiply+add=2 FLOP；不包括 softmax、norm、激活函数等。
    prefill_flops = (2 * m.params * batch * prompt
                     + 4 * m.layers * m.query_heads * m.dim * batch * prompt * (prompt + 1) // 2)
    decode_flops = 2 * m.params * batch + 4 * m.layers * m.query_heads * m.dim * batch * (old_context + 1)

    def bound(flops, traffic):
        compute_ms = flops / (tflops * 1e12) * 1000
        memory_ms = traffic / (bandwidth_gbs * 1e9) * 1000
        return {"flops": flops, "ideal_hbm_bytes": traffic,
                "arithmetic_intensity_flop_per_byte": flops / traffic,
                "compute_ms": compute_ms, "memory_ms": memory_ms,
                "lower_bound_ms": max(compute_ms, memory_ms),
                "limiting_bound": "compute" if compute_ms >= memory_ms else "memory"}

    return {"kv_bytes_per_token_all_layers": kv,
            "resident_kv_bytes": kv * batch * old_context,
            "prefill": bound(prefill_flops, weights + kv * batch * prompt),
            "decode": bound(decode_flops, weights + kv * batch * (old_context + 1)),
            "hardware_assumption": {"tflops": tflops, "bandwidth_GBps": bandwidth_gbs},
            "scope": "乐观下界；无排队/网络/采样/通信；prefill 理想三角计算和最小 KV 写入"}


def latency_metrics(arrival_ms, emitted_ms):
    """请求到达至 token 完成时间；单 token 输出时 TPOT 未定义而不是 0。"""
    if not emitted_ms or not all(math.isfinite(x) for x in [arrival_ms, *emitted_ms]):
        raise ValueError("需要有限的到达/输出时间")
    if emitted_ms[0] < arrival_ms or any(b < a for a, b in zip(emitted_ms, emitted_ms[1:])):
        raise ValueError("时间戳必须单调且输出不早于到达")
    return {"ttft_ms": emitted_ms[0] - arrival_ms,
            "tpot_ms": ((emitted_ms[-1] - emitted_ms[0]) / (len(emitted_ms) - 1)
                        if len(emitted_ms) > 1 else None),
            "e2e_ms": emitted_ms[-1] - arrival_ms}


def fixture(seed=7, tokens=7, kv_heads=2, dim=3, query_heads=4):
    rng = random.Random(seed)

    def matrix(heads):
        return [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(heads)]

    return matrix(query_heads), [matrix(kv_heads) for _ in range(tokens)], [matrix(kv_heads) for _ in range(tokens)]


def demo(page_size=3):
    query, keys, values = fixture()
    cache = PagedKV(page_size, 16, 2, 3)
    # 故意交错申请，形成非连续物理页；B 请求只占1页。
    cache.append("A", keys[:page_size], values[:page_size])
    cache.append("B", keys[:1], values[:1])
    if page_size < len(keys):
        cache.append("A", keys[page_size:], values[page_size:])
    out = cache.attend("A", query, 6)
    ref = dense_attention(query, keys, values, 6)
    error = max(abs(a - b) for x, y in zip(out, ref) for a, b in zip(x, y))
    assert error < 1e-12
    before = {"tables": {k: v[:] for k, v in cache.tables.items()}, **cache.stats()}
    cache.release("B")
    return {"seed": 7, "page_size": page_size, "before_release": before,
            "after_release": cache.stats(), "max_absolute_error": error,
            "first_query_head_output": out[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page-size", type=int, default=3)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--kv-heads", type=int, default=8)
    args = parser.parse_args()
    try:
        result = {"paged_attention": demo(args.page_size),
                  "roofline": roofline(Model(kv_heads=args.kv_heads), batch=args.batch),
                  "synthetic_timestamp_example": latency_metrics(10, [35, 43, 55])}
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
