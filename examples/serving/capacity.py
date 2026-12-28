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
    """全层一致的 KV 逻辑布局：layers 层、kv_heads 个KV头、head_dim 维/头。

    bytes_per_element 为每标量存储字节，默认2（如BF16），Q头不驻留缓存，
    因而不在容量乘积里。此配置忽略 TP 复制、前缀共享及每层滑窗差异。
    """
    layers: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    bytes_per_element: int = 2

    def bytes_per_token(self) -> int:
        """检查布局为正后返回 K/V两份×层×KV头×头宽×元素字节；默认 131072 B/token。"""
        if min(self.layers, self.kv_heads, self.head_dim, self.bytes_per_element) <= 0:
            raise ValueError("布局维度与元素字节必须为正")
        return 2 * self.layers * self.kv_heads * self.head_dim * self.bytes_per_element

    def resident_bytes(self, lengths: list[int], block_size: int = 1) -> int:
        """对 B 条请求的非负 token 长度列表 [B] 逐条向上取整，返回分配字节整数。

        block_size=1 得逻辑容量；正块长 K>1 包含尾块空槽。如 [17,31]/K=16
        分配64槽而非48槽；共享页节省/页表开销均未计。空列表得0，非法长度报错。
        """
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

    input/output_tokens_per_s 为两阶段非负需求，prefill/decode_capacity
    为每副本实测 token/s；kv_bytes 为需求，kv_capacity_bytes 为每副本可用
    KV 字节。容量均>0，reserve_failures 为非负整数失效副本数；返回向上
    取整的最大需求比+失效预留，没有运行 GPU 或更改资源配置。
    """
    if min(prefill_capacity, decode_capacity, kv_capacity_bytes) <= 0 or min(input_tokens_per_s, output_tokens_per_s, kv_bytes, reserve_failures) < 0:
        raise ValueError("容量为正，需求与故障预留非负")
    return math.ceil(max(input_tokens_per_s / prefill_capacity,
                         output_tokens_per_s / decode_capacity,
                         kv_bytes / kv_capacity_bytes)) + reserve_failures


def serial_queue(arrival_ms: list[float], service_ms: float) -> list[float]:
    """无批处理单服务台 Lindley 递推，返回与 arrival_ms 等长的排队毫秒列表。

    arrival_ms 是非负有序到达时间列表 [N]，service_ms 是所有请求相同的
    非负执行毫秒；start=max(到达,上一请求结束)，wait=start-到达。
    如 [0,10,20]/15 ms 得 [0,5,10]，不修改输入；反序或负值抛 ValueError。
    """
    if service_ms < 0 or any(t < 0 for t in arrival_ms) or arrival_ms != sorted(arrival_ms):
        raise ValueError("到达应非负有序，执行时间非负")
    end, waits = 0.0, []
    for arrival in arrival_ms:
        start = max(arrival, end)
        waits.append(start - arrival)
        end = start + service_ms
    return waits


def demo(case: str) -> dict:
    """运行固定 capacity/cost 算例，返回字节、计数、预算时间等标量字典。

    capacity 用默认布局、20 req/s×5 s 平均驻留和 [17,31] 长度，验证
    128 KiB/token、块尾16槽与故障预留后4副本下界。cost 用512前缀、
    8条128-token候选统计工作量，再用每200 ms到达的10请求比较慢缓存排队。
    capacity 关键字段有 kv_bytes_per_token、mean_logical_kv_GiB、
    rounded_unused_token_slots、replicas_with_one_failure_reserve 及
    synthetic_roofline_lower_bound_ms。cost 返回 projection_tokens_saved、
    causal_pairs_saved_per_layer_head 和两种 synthetic_last_wait_*_ms。
    不分配权重/测硬件/打印；断言核对值，未知 case 抛 ValueError。
    """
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
        # n 个位置的因果可见配对为 1+...+n；单位是每层每头的 query-key 对数。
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
    """读取 --case（默认 capacity）并打印容量/成本算例 JSON，正常返回 None。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["capacity", "cost"], default="capacity")
    print(json.dumps(demo(p.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
