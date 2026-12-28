"""容量量纲、Roofline 下界与缓存成本的可核算参照，不输出推荐 GPU 数。

与 llm_lab/serving.py 的真实 PyTorch wall-clock 生成基准职责不同：这里
只算逻辑字节/合成队列；模型质量、有效 GPU 吞吐和达标容量需另外实测。
"""
import argparse
from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class KVLayout:
    layers: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    bytes_per_element: int = 2

    def bytes_per_token(self) -> int:
        if min(self.layers, self.kv_heads, self.head_dim, self.bytes_per_element) <= 0:
            raise ValueError("布局维度与元素字节必须为正")
        return 2 * self.layers * self.kv_heads * self.head_dim * self.bytes_per_element

    def resident_bytes(self, lengths: list[int], block_size: int = 1) -> int:
        if block_size <= 0 or any(n < 0 for n in lengths):
            raise ValueError("块长为正，历史长度非负")
        # 异长请求逐个 round-up，不能先把长度加总再取整。
        return sum((n + block_size - 1) // block_size * block_size for n in lengths) * self.bytes_per_token()


def replica_floor(input_tokens_per_s: float, output_tokens_per_s: float,
                  prefill_capacity: float, decode_capacity: float,
                  kv_bytes: float, kv_capacity_bytes: float, reserve_failures: int = 0) -> int:
    """三种资源约束最大值再加故障余量；容量参数应是已满足 SLO 的有效值。

    这里假设独立可平衡副本，不适用于未核对复制的 TP/MQA 布局。不是排队
    SLO 证明：长度/停留相关时应逐 trace 核算峰值与分位数。
    """
    if min(prefill_capacity, decode_capacity, kv_capacity_bytes) <= 0 or min(input_tokens_per_s, output_tokens_per_s, kv_bytes, reserve_failures) < 0:
        raise ValueError("容量为正，需求与故障预留非负")
    return math.ceil(max(input_tokens_per_s / prefill_capacity,
                         output_tokens_per_s / decode_capacity,
                         kv_bytes / kv_capacity_bytes)) + reserve_failures


def serial_queue(arrival_ms: list[float], service_ms: float) -> list[float]:
    """无批处理单服务台 Lindley 递推，返回每请求排队 ms。"""
    if service_ms < 0 or any(t < 0 for t in arrival_ms) or arrival_ms != sorted(arrival_ms):
        raise ValueError("到达应非负有序，执行时间非负")
    end, waits = 0.0, []
    for arrival in arrival_ms:
        start = max(arrival, end)
        waits.append(start - arrival)
        end = start + service_ms
    return waits


def demo(case: str) -> dict:
    if case == "capacity":
        layout = KVLayout()
        per_token = layout.bytes_per_token()
        kv_bytes = 20 * 5 * 4000 * per_token
        logical, rounded = layout.resident_bytes([17, 31]), layout.resident_bytes([17, 31], 16)
        replicas = replica_floor(20000, 2000, 100000, 1000, kv_bytes, 24 * 2**30, 1)
        assert per_token == 131072 and rounded - logical == 16 * per_token and replicas == 4
        # 8B dense、32 token/step、2B 权重；省略 attention FLOPs 等，只是下界。
        compute_ms = 2 * 8e9 * 32 / 100e12 * 1000
        traffic_bytes = 8e9 * 2 + 32 * 4096 * per_token
        memory_ms = traffic_bytes / 2.4e12 * 1000
        return {"kv_bytes_per_token": per_token, "512MiB_per_4096_tokens": layout.resident_bytes([4096]) == 512 * 2**20,
                "little_law_mean_live": 100, "mean_logical_kv_GiB": kv_bytes / 2**30,
                "rounded_unused_token_slots": (rounded - logical) // per_token,
                "replicas_with_one_failure_reserve": replicas,
                "synthetic_roofline_lower_bound_ms": max(compute_ms, memory_ms)}
    if case == "cost":
        prefix, candidates, suffix = 512, 8, 128
        independent = candidates * (prefix + suffix)
        shared = prefix + candidates * suffix
        triangle = lambda n: n * (n + 1) // 2
        # 共享只消去重复的历史内部配对；候选读历史这一项仍要保留。
        independent_pairs = candidates * triangle(prefix + suffix)
        shared_pairs = triangle(prefix) + candidates * (prefix * suffix + triangle(suffix))
        assert independent - shared == 3584 and independent_pairs - shared_pairs == 919296
        arrivals = [i * 200 for i in range(10)]  # 开环 5 req/s。
        # 给定 90% 命中时平均服务时间 257ms 的流体近似，不能当逐请求尾部。
        hit_wait = serial_queue(arrivals, 257)
        replay_wait = serial_queue(arrivals, 140)
        assert hit_wait[-1] == 513 and replay_wait[-1] == 0
        return {"projection_tokens_saved": independent - shared,
                "causal_pairs_saved_per_layer_head": independent_pairs - shared_pairs,
                "synthetic_90pct_hit_mean_service_ms": 257,
                "synthetic_last_wait_with_slow_cache_ms": hit_wait[-1],
                "synthetic_last_wait_with_recompute_ms": replay_wait[-1],
                "warning": "工作量下降不是硬件加速比；慢缓存命中可使排队失稳"}
    raise ValueError(case)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["capacity", "cost"], default="capacity")
    print(json.dumps(demo(p.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
