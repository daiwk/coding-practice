"""流式事件指标、重叠 span、分桶缓冲、扩容和灰度守门。

除显式标记的 CPU timing（attention 模块）外，时间都是外部给定/合成 ms。
这里不访问线上服务，也不把合成分位数当生产 SLO 证据。指标与控制状态在
CPU；真实 GPU 诊断需配合 profiler、同请求 trace 和统一时钟。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math


@dataclass(frozen=True)
class Stream:
    """一条观测记录：arrival_ms 为请求起点，tokens_ms 为 N 个有效 token 到达时刻。

    时间是同一端点/时钟上的毫秒标量；元组可为空（无输出），可相等（同刻交付），
    success 标记请求是否成功，失败即便有部分输出也不算 SLO 达标请求。
    """
    arrival_ms: float
    tokens_ms: tuple[float, ...]
    success: bool = True


def stream_metrics(s: Stream) -> dict:
    """由 Stream 的绝对毫秒时间转成延迟字典，不改记录或排除失败请求。

    返回 ttft_ms/e2e_ms 为首/末输出减到达的标量（N=0 则 None）；itl_ms
    是长度 max(N-1,0) 的间隔列表，tpot_ms 是该列表均值（N≤1 则 None）。
    如 [100,110,120,320] 有 4 token 却只有 3 个间隔，分母不能用 4。
    非有限/倒序时间或输出早于到达抛 ValueError；不负责推断网络合包内时刻。
    """
    if not math.isfinite(s.arrival_ms) or any(not math.isfinite(t) for t in s.tokens_ms):
        raise ValueError("时间必须有限")
    if s.tokens_ms and (s.tokens_ms[0] < s.arrival_ms or
                        any(a > b for a, b in zip(s.tokens_ms, s.tokens_ms[1:]))):
        raise ValueError("必须使用同一单调时钟的非递减 token 时间")
    gaps = [b - a for a, b in zip(s.tokens_ms, s.tokens_ms[1:])]
    return {"ttft_ms": s.tokens_ms[0] - s.arrival_ms if s.tokens_ms else None,
            "itl_ms": gaps, "tpot_ms": sum(gaps) / len(gaps) if gaps else None,
            "e2e_ms": s.tokens_ms[-1] - s.arrival_ms if s.tokens_ms else None}


def percentile(values: list[float], q: float) -> float | None:
    """对 N 个标量 values 排序，取 ceil(q*N) 秩的标量；不改原列表。

    q∈[0,1]，q=0 取最小值，空输入返回 None，越界抛 ValueError。
    这是 nearest-rank 而非插值；3 个 ITL 的 P99 只会取最大间隔，证据仍稀疏。
    """
    if not 0 <= q <= 1:
        raise ValueError("分位范围为 0..1")
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)] if values else None


def goodput(streams: list[Stream], duration_ms: float, ttft_limit_ms: float,
            itl_limit_ms: float) -> dict:
    """每请求同时满足 TTFT 和最坏 ITL 才算达标，失败/无输出不藏进分母外。

    duration 是开环观测窗口，不是把各请求耗时相加；跨窗未完成请求在本例
    必须以 success=False 输入。客户端 chunk 合包时不能假装取得逐 token ITL。

    streams 为 Stream 列表，duration_ms>0；两个 *_limit_ms 为非负 SLO 阈值。
    每条须 success 且有输出，首字与最大单次 ITL 同时不过阈值才计 passed；
    单 token 请求无间隔，按最大间隔 0 处理。返回 offered_requests、
    slo_passed_requests、success_requests 三个计数与 goodput_req_per_s，
    最后者用 passed/duration_ms*1000；没有修改记录或真实发压副作用。
    """
    if duration_ms <= 0 or min(ttft_limit_ms, itl_limit_ms) < 0:
        raise ValueError("窗口必须为正，SLO 非负")
    passed = 0
    for stream in streams:
        m = stream_metrics(stream)
        passed += bool(stream.success and m["ttft_ms"] is not None and
                       m["ttft_ms"] <= ttft_limit_ms and
                       max(m["itl_ms"], default=0) <= itl_limit_ms)
    return {"offered_requests": len(streams), "slo_passed_requests": passed,
            "goodput_req_per_s": passed / duration_ms * 1000,
            "success_requests": sum(s.success for s in streams)}


def interval_union_ms(spans: list[tuple[float, float]]) -> float:
    """求 spans=[(开始ms,结束ms),...] 覆盖的总毫秒数，空列表返回 0。

    同一时钟上重叠区间只计一次，不修改原顺序；如 (0,10)/(3,8)/(10,12)
    共覆盖 12 ms，而非相加 17 ms。端点非有限/反序抛 ValueError；有时间
    空隙时空隙不计，所以该数也不是通用分布式 DAG 的端到端关键路径。
    """
    if any(not math.isfinite(a) or not math.isfinite(b) or b < a for a, b in spans):
        raise ValueError("span 端点无效或顺序颠倒")
    end, total = -math.inf, 0.0
    for a, b in sorted(spans):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


class BucketReplay:
    """固定地址列表的 CPU 语义模拟，不是 CUDA Graph 捕获/重放实现。

    每次重放清理 padding 并用 valid_mask 屏蔽无效槽，模拟静态缓冲最常见
    的旧请求残留错误。真实 Graph 还必须验证设备指针、stream 依赖和拓扑。

    buffers:{桶大小:固定长度 float 列表} 按桶递增；重放只改列表元素，
    不更换已分配列表对象。被模拟的计算是逐槽 y=2*x+1 加屏蔽后归约。
    """
    def __init__(self, buckets: list[int]):
        """为非空、互异的正整数桶大小各建一份零缓冲；不满足则 ValueError。"""
        if not buckets or any(b <= 0 for b in buckets) or len(set(buckets)) != len(buckets):
            raise ValueError("桶应非空、正数且互不重复")
        self.buffers = {b: [0.0] * b for b in sorted(buckets)}

    def replay(self, inputs: list[float]) -> tuple[list[float], int | None, float]:
        """把 N 个输入填入最小可容纳桶 K，返回 (输出[N],K,有效输出总和)。

        N=0 返回 ([],None,0)；超过最大桶直接 eager 计算，桶号 None。
        有桶时清空剩余 K-N 槽并显式 mask；只清输入还不够，因为 2*0+1=1
        会污染归约，故输出 padding 必须归零。只改本对象缓冲，不改 inputs。
        """
        if not inputs:
            return [], None, 0.0
        bucket = next((b for b in self.buffers if b >= len(inputs)), None)
        if bucket is None:
            out = [x * 2 + 1 for x in inputs]
            return out, None, sum(out)  # eager fallback 也必须维持输出与归约语义。
        buffer = self.buffers[bucket]
        for i in range(bucket):
            buffer[i] = inputs[i] if i < len(inputs) else 0.0
        valid = [i < len(inputs) for i in range(bucket)]
        out = [2 * x + 1 if mask else 0.0 for x, mask in zip(buffer, valid)]
        return out[:len(inputs)], bucket, sum(out)  # 归约也必须屏蔽 padding。


def fluid_autoscale(arrival_per_s: float, hot_per_s: float, ready_per_s: float,
                    cold_seconds: int, horizon_seconds: int) -> list[dict]:
    """逐秒流体队列，ready_per_s 是扩后总容量而非新增量。

    可以有小数请求，故不是逐请求排队器；它是启动预算的确定性参照。
    t=cold_seconds 时才进入 READY。新容量恰好等于到达率时积压不会消失。

    三个速率单位均为 req/s，cold_seconds/horizon_seconds 为非负整数秒；
    返回 horizon_seconds 个字典，每项为 end_second、WARMING/READY 状态、
    capacity_req_per_s 和 queued_requests。每轮相当于 1 s，故速率之差
    可直接加到队列请求数；截到 0 表示空闲不能“储存负队列”，负入参报错。
    """
    if min(arrival_per_s, hot_per_s, ready_per_s, cold_seconds, horizon_seconds) < 0:
        raise ValueError("速率与时间不能为负")
    queue, trace = 0.0, []
    for second in range(horizon_seconds):
        ready = second >= cold_seconds
        capacity = ready_per_s if ready else hot_per_s
        queue = max(0.0, queue + arrival_per_s - capacity)
        trace.append({"end_second": second + 1, "state": "READY" if ready else "WARMING",
                      "capacity_req_per_s": capacity, "queued_requests": queue})
    return trace


@dataclass
class RolloutGate:
    """先 warmup 再 canary；每切片过门槛才提升，坏样本触发可执行回滚。

    required_slices 为必需业务切片名集合，min_per_slice 为每片最少样本数；
    samples:{切片:[(质量0..1,SLO达标bool),...]}；state 保存状态字符串，
    old_ready 标记旧版本是否还有回滚容量。这里不真实操作容器/流量平台。
    """
    required_slices: set[str]
    min_per_slice: int
    state: str = "WARMING"
    old_ready: bool = True
    samples: dict[str, list[tuple[float, bool]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """构造后检查必需切片非空、样本门槛为正；不满足则 ValueError，正常返回 None。"""
        if not self.required_slices or self.min_per_slice <= 0:
            raise ValueError("必须明确非空切片集合和正样本门槛")

    def ready(self, smoke_ok: bool) -> None:
        """仅在 WARMING 且 smoke_ok=True 时转 CANARY；否则拒绝，返回 None。"""
        if self.state != "WARMING" or not smoke_ok:
            raise ValueError("候选未通过 readiness，不允许接流量")
        self.state = "CANARY"

    def observe(self, slice_name: str, quality: float, slo_ok: bool) -> None:
        """为已定义切片追加一个 (质量[0,1],SLO布尔) 样本；非 CANARY/非法切片报错。"""
        if self.state != "CANARY" or slice_name not in self.required_slices or not 0 <= quality <= 1:
            raise ValueError("只接受 canary 的已定义切片和有效质量分数")
        self.samples.setdefault(slice_name, []).append((quality, slo_ok))

    def decide(self, min_quality: float = .9, min_slo_fraction: float = .95) -> str:
        """在 CANARY 状态按每切片质量均值和 SLO 达标比例做一次决策。

        阈值是比例标量，不是百分数 90/95；样本不足只返回 WAIT_FOR_COVERAGE，
        不改 state。样本充分且每片都通过则改为/返回 PROMOTED，否则为
        ROLLED_BACK；若需要回滚却 old_ready=False，抛 RuntimeError 不假装完成。
        非 CANARY 抛 ValueError，决策不清样本、不回收旧版本容量。
        """
        if self.state != "CANARY" or self.min_per_slice <= 0:
            raise ValueError("灰度状态或样本门槛不合法")
        if any(len(self.samples.get(s, [])) < self.min_per_slice for s in self.required_slices):
            return "WAIT_FOR_COVERAGE"
        passed = all(sum(q for q, _ in self.samples[s]) / len(self.samples[s]) >= min_quality and
                     sum(ok for _, ok in self.samples[s]) / len(self.samples[s]) >= min_slo_fraction
                     for s in self.required_slices)
        if not passed and not self.old_ready:
            raise RuntimeError("无旧版本容量，不能兑现回滚")
        self.state = "PROMOTED" if passed else "ROLLED_BACK"
        # 即使提升也不立即撤掉旧副本；回滚窗口由外部生命周期管理。
        return self.state


def demo(case: str) -> dict:
    """从固定输入验证一种观测/控制边界，返回 JSON 可序列化字典，不打印。

    metrics 使用 [100,110,120,320] ms 及 4 条成功/失败记录；trace 使用
    900 ms 人造请求；graphs 用 8/16/32 桶验证掩码和地址；autoscale 用
    150 req/s、60 s 冷启动；rollout 每片两样本验证缺覆盖等待与 SLO 回滚。
    返回误差/计数/状态名、毫秒或微秒成本及概率标量，graphs 成本与扩容时间
    都是合成而非设备测量。metrics 返回 stream_metrics/goodput 的全部字段及
    p99_itl_ms_nearest_rank；trace 返回 serial_ttft_ms、largest_stage 和
    span_union_ms 等成本。graphs 给 bucket_for_9/padding_slots 与缓冲检查；
    autoscale 给 queue_at_ready_requests/drained_at_second；rollout 给
    before_long_slice/after_long_slo_regression 和抽样检出概率。
    局部断言失败则报错，未知 case 抛 ValueError。
    """
    if case == "metrics":
        m = stream_metrics(Stream(0, (100, 110, 120, 320)))
        rows = [Stream(0, (100, 110, 120, 320)), Stream(0, (50, 60)),
                Stream(0, (), False), Stream(0, (10,), False)]
        gp = goodput(rows, 1000, 150, 50)
        assert m["ttft_ms"] == 100 and m["itl_ms"] == [10, 10, 200]
        assert math.isclose(m["tpot_ms"], 220 / 3) and gp["slo_passed_requests"] == 1
        return {**m, **gp, "p99_itl_ms_nearest_rank": percentile(m["itl_ms"], .99)}
    if case == "trace":
        stages = {"gateway": 20, "queue": 600, "prefill": 200, "send": 80}
        total = sum(stages.values())
        spans = [(0, 20), (20, 620), (620, 820), (700, 850), (850, 900)]
        union = interval_union_ms(spans)
        assert total == union == 900 and sum(b - a for a, b in spans) > union
        return {"serial_ttft_ms": total, "largest_stage": max(stages, key=stages.get),
                "prefill_2x_ttft_ms": total - stages["prefill"] / 2,
                "overlap_naive_sum_ms": sum(b - a for a, b in spans), "span_union_ms": union}
    if case == "graphs":
        replay = BucketReplay([8, 16, 32])
        before = id(replay.buffers[16])
        output, bucket, _ = replay.replay(list(range(9)))
        shorter, same_bucket, total = replay.replay([3] * 10)
        empty, _, _ = replay.replay([])
        fallback, fb, _ = replay.replay([1] * 33)
        assert output == [2 * x + 1 for x in range(9)] and bucket == same_bucket == 16
        assert len(shorter) == 10 and total == 70 and before == id(replay.buffers[16])
        assert empty == [] and fb is None and fallback == [3] * 33
        # 单位 us；只算教学 launch/padding 成本，不是 CUDA 实测。
        eager, graph = 20 * 5 + 9 * 15, 10 + 16 * 15
        assert graph > eager
        return {"semantic_simulation_only": True, "bucket_for_9": bucket, "padding_slots": 7,
                "buffer_address_stable": True, "masked_reduce_for_10": total,
                "synthetic_eager_us": eager, "synthetic_graph_us": graph, "larger_than_max_fallback": True}
    if case == "autoscale":
        trace = fluid_autoscale(150, 100, 200, 60, 120)
        flat = fluid_autoscale(150, 100, 150, 60, 120)
        assert trace[59]["queued_requests"] == flat[-1]["queued_requests"] == 3000
        assert trace[-1]["queued_requests"] == 0 and trace[59]["state"] == "WARMING"
        return {"synthetic": True, "queue_at_ready_requests": trace[59]["queued_requests"],
                "drained_at_second": trace[-1]["end_second"],
                "queue_if_new_capacity_only_matches_arrivals": flat[-1]["queued_requests"]}
    if case == "rollout":
        gate = RolloutGate({"short", "long"}, 2)
        gate.ready(True)
        for _ in range(2):
            gate.observe("short", .99, True)
        waiting = gate.decide()
        for _ in range(2):
            gate.observe("long", .98, False)
        decision = gate.decide()
        # 独立失败率p=.001时，n次至少见一次失败的概率为1-(1-p)**n；
        # 用log1p/expm1避免小概率下直接相减损失精度，仍是假设概率而非实测。
        p100 = -math.expm1(100 * math.log1p(-.001))
        p3000 = -math.expm1(3000 * math.log1p(-.001))
        assert waiting == "WAIT_FOR_COVERAGE" and decision == "ROLLED_BACK"
        assert .09 < p100 < .10 and .95 < p3000 < .951
        return {"before_long_slice": waiting, "after_long_slo_regression": decision,
                "old_version_ready": gate.old_ready, "detect_0.1pct_failure_with_100_samples": p100,
                "detect_with_3000_samples": p3000}
    raise ValueError(case)


def main() -> None:
    """读取 --case（默认 metrics），打印观测/控制示例 JSON，正常返回 None。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["metrics", "trace", "graphs", "autoscale", "rollout"], default="metrics")
    print(json.dumps(demo(p.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
