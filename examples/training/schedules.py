"""有依赖和资源约束的离散事件模型；所有时间均为假设值，非 GPU 实测。"""
import argparse
from dataclasses import dataclass
import json
import math

import torch

# 只读复用旧版已验证的 GPipe 调度作对照；新增 1F1B 和真实反传验算。
from interview.systems.training.lab import gpipe


@dataclass(frozen=True)
class Event:
    """一次stage操作的不可变记录，不存张量：stage/microbatch均为从0起编号。

    kind为'F'或'B'，start/end为[t,t+1)的假设tick，非实测毫秒；单个事件
    不检查依赖，整体调度/测试负责保证同stage不重叠、上游先完成。
    """
    stage: int
    microbatch: int
    kind: str
    start: int
    end: int


def one_f_one_b(stages, microbatches):
    """同步非交错 1F1B，每个 F/B 各 1 tick，通信耗时为零。

    第 s 段先做 P-s-1 个 F 预热，再交替 F/B，最后排空 B。
    每段一次只能执行队头操作；依赖必须在前一个 tick 结束，不能凭扫描
    stage 的顺序在同一 tick 穿越多层。所有微批共用同一权重版本。
    stages=P、microbatches=M须为正整数；返回含2PM项的list[Event]，不打印、
    不执行通信。P=4/M=8时结束22tick；每段队列最终清空，否则无进展时RuntimeError。
    """
    if stages < 1 or microbatches < 1:
        raise ValueError("阶段与微批须为正")
    queues = []
    for stage in range(stages):
        warmup = min(stages - stage - 1, microbatches)
        queue = [("F", m) for m in range(warmup)]
        for i in range(microbatches - warmup):
            queue.extend([("F", warmup + i), ("B", i)])
        queue.extend(("B", m) for m in range(microbatches - warmup, microbatches))
        queues.append(queue)
    done, events, tick = set(), [], 0
    while any(queues):
        selected = []
        for s, queue in enumerate(queues):
            if not queue:
                continue
            kind, m = queue[0]
            if kind == "F":
                ready = s == 0 or (s - 1, "F", m) in done
            else:
                ready = (s, "F", m) in done and (s == stages - 1 or (s + 1, "B", m) in done)
            if ready:
                selected.append((s, kind, m))
        if not selected:
            raise RuntimeError("调度依赖死锁")
        for s, kind, m in selected:
            queues[s].pop(0)
            done.add((s, kind, m))
            events.append(Event(s, m, kind, tick, tick + 1))
        tick += 1
    return events


def activation_peaks(events, stages):
    """读合法list[Event]与stage数P，返回长度P的整数激活份数峰值列表。

    F完成加1，B完成减1；只计待反向的微批状态，不含算子内部workspace。
    事件按结束时刻排序，4段8微批1F1B为[4,3,2,1]；提前B或最终有未释放F时报错。
    这里检查计数而非每个微批的匹配，完整依赖由调度器和数值对拍保证。
    """
    current, peaks = [0] * stages, [0] * stages
    for e in sorted(events, key=lambda e: (e.end, e.stage)):
        current[e.stage] += 1 if e.kind == "F" else -1
        if current[e.stage] < 0:
            raise ValueError("反向先于对应前向")
        peaks[e.stage] = max(peaks[e.stage], current[e.stage])
    if any(current):
        raise ValueError("仍有未释放激活")
    return peaks


def verify_pipeline_gradients(events, stages, microbatches):
    """按模拟事件执行真实 tanh MLP 的 F/B，末尾才更新，核对整批 autograd。

    stage 边界 detach 模拟跨进程激活运输；反向必须显式传输入梯度给上游。
    这里是单进程数值参考，不是跨机 pipeline runtime。
    events为覆盖全部P=stages段、M=microbatches微批的合法F/B列表。
    seed41生成M个CPU FP64微批[M,2,3]和P份[3,3]权重；每段输入/输出[2,3]。
    返回所有段权重梯度最大绝对误差float，超过1e-12容差断言失败，不执行step。
    """
    g = torch.Generator().manual_seed(41)
    weights = [torch.randn(3, 3, generator=g, dtype=torch.float64, requires_grad=True) for _ in range(stages)]
    refs = [w.detach().clone().requires_grad_() for w in weights]
    xs = torch.randn(microbatches, 2, 3, generator=g, dtype=torch.float64)
    full = xs
    for w in refs:
        full = (full @ w).tanh()
    (full.square().sum() / (2 * microbatches)).backward()
    # 目标为sum(y²)/(2M)，不是按batch/token元素mean；所以末段传出的dY恰为Y/M。
    cache, dx = {}, {}
    for e in sorted(events, key=lambda e: (e.start, e.stage)):
        key = e.stage, e.microbatch
        if e.kind == "F":
            source = xs[e.microbatch] if e.stage == 0 else cache[e.stage-1, e.microbatch][1]
            x = source.detach().clone().requires_grad_()
            cache[key] = x, (x @ weights[e.stage]).tanh()
        else:
            x, output = cache[key]
            grad = output.detach() / microbatches if e.stage == stages - 1 else dx[e.stage+1, e.microbatch]
            # 当前grad和output同为[2,3]。backward把当前微批dW[3,3]累加到同一权重；
            # 不在每个微批清梯度，才能与整批参考的sum/(2M)一致。
            output.backward(grad)
            dx[key] = x.grad
            # 下游反向已结束，当前 stage 的激活图不必继续保留。
            del cache[key]
    errors = [float((a.grad - b.grad).abs().max()) for a, b in zip(weights, refs)]
    for a, b in zip(weights, refs):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-12, rtol=1e-12)
    return max(errors)


def bucket_schedule(ready_ms, sizes_bytes, groups, latency_ms=2, bandwidth_bytes_ms=2e6):
    """同一通信流串行执行；一个桶要等组内所有梯度及前桶通信完成。

    bandwidth 是按 payload 计的有效字节/ms，不是 HBM 带宽或双向 bus 带宽。
    真实 DDP 各 rank 必须一致的 collective 顺序，此处只建模一条公共顺序。
    ready_ms/sizes_bytes为长度N的非负就绪毫秒/正payload字节列表；groups是
    梯度下标的非空分组列表，须恰好覆盖0～N-1且不重复，顺序就是桶通信顺序。
    latency_ms>=0，bandwidth_bytes_ms>0。返回(每桶[start,end]毫秒列表,
    暴露尾部毫秒)，尾部从最后一项梯度就绪时刻算；非法分组/数值ValueError。
    """
    flat = [i for group in groups for i in group]
    if sorted(flat) != list(range(len(ready_ms))) or len(sizes_bytes) != len(ready_ms):
        raise ValueError("每份梯度必须且只能属于一个桶")
    if (not ready_ms or any(t < 0 for t in ready_ms) or any(n <= 0 for n in sizes_bytes)
            or latency_ms < 0 or bandwidth_bytes_ms <= 0 or any(not group for group in groups)):
        raise ValueError("桶、时间和带宽参数非法")
    end, events = 0, []
    for group in groups:
        start = max(end, max(ready_ms[i] for i in group))
        end = start + latency_ms + sum(sizes_bytes[i] for i in group) / bandwidth_bytes_ms
        events.append([start, end])
    return events, max(0, end - max(ready_ms))


def interval_union(intervals):
    """输入有限(start,end)区间列表，共用任意时间单位；返回并集总长度标量。

    空列表为0，嵌套/重叠段只计一次、空隙不计；逆序或非有限值ValueError。
    例如[0,100]和[40,120]并集120而非180，不能把不同stream耗时直接相加。
    """
    total, right = 0, -math.inf
    for start, end in sorted(intervals):
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("时间区间非法")
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def collective_arrival(arrivals_ms, service_ms):
    """输入各rank非负到达毫秒列表(非空)和到齐后的非负通信服务毫秒。

    返回step_end_ms标量、wait_ms与observed_collective_ms两份等rank数的列表；
    后者=等最晚rank+实际服务，不是纯网络时延。[110,160]与20返回结束180、
    等待[50,0]、观测[70,20]，用来定位慢rank传播；非法输入ValueError。
    """
    if not arrivals_ms or min(arrivals_ms) < 0 or service_ms < 0:
        raise ValueError("到达时间与服务时间须非负")
    last = max(arrivals_ms)
    return {"step_end_ms": last + service_ms,
            "wait_ms": [last - x for x in arrivals_ms],
            "observed_collective_ms": [last - x + service_ms for x in arrivals_ms]}


def buffer_pipeline(blocks, load_us=4, compute_us=8, buffers=2):
    """生产者/消费者两资源、循环缓冲。写入前须等该槽上次消费结束。

    两个槽并非任意超前预取：下一次复用同一槽的 load 必须在 compute 后。
    此模型只对应 FA3 的流水直觉，不实现 TMA/WGMMA、softmax 交错或 FP8。
    blocks/buffers为正整数块/槽数，load_us/compute_us为每块正微秒耗时。
    返回(events,结束微秒)：每块一项字典，含block/slot编号和load/compute的
    [start,end]区间。8块默认结束68us，单槽96us；不创建真实异步GPU任务。
    """
    if blocks < 1 or buffers < 1 or min(load_us, compute_us) <= 0:
        raise ValueError("块数、槽数和持续时间须正")
    free = [0] * buffers
    loader, consumer, events = 0, 0, []
    for block in range(blocks):
        slot = block % buffers
        load_start = max(loader, free[slot])
        loader = load_start + load_us
        compute_start = max(consumer, loader)
        consumer = compute_start + compute_us
        free[slot] = consumer
        events.append({"block": block, "slot": slot, "load": [load_start, loader], "compute": [compute_start, consumer]})
    return events, consumer


def topology_groups(tp=4, pp=2, dp=1, physical=None, gpus_per_node=4):
    """正整数TP/PP/DP定义world=P，logical rank=((d*PP)+p)*TP+t。

    physical为长度P的物理设备编号排列，None用0～P-1；gpus_per_node为每节点
    GPU数，物理号整除它得到节点号。返回(TP组列表,跨节点TP组个数)：每组tp项，
    一共dp*pp组；不返回DP/PP组、不读真实NVLink拓扑。维度非正/非排列时报错。
    """
    if min(tp, pp, dp, gpus_per_node) < 1:
        raise ValueError("并行维与每节点 GPU 数须正")
    world = tp * pp * dp
    physical = list(range(world)) if physical is None else list(physical)
    if sorted(physical) != list(range(world)):
        raise ValueError("physical 必须是设备编号的排列")
    groups = [[(d * pp + p) * tp + t for t in range(tp)] for d in range(dp) for p in range(pp)]
    nodes = [{physical[r] // gpus_per_node for r in group} for group in groups]
    return groups, sum(len(n) > 1 for n in nodes)


def run(case):
    """根据case运行固定输入断言，返回可打印的诊断字典，不启动多进程或GPU。

    pipeline用4段8微批返回22tick、激活峰值与真实梯度误差；buckets返回小/大桶
    时间区间和尾部ms；timeline/diagnose返回并集或两rank等待；async返回8块
    双缓冲的us事件，topology返回TP组和跨节点计数。CPU线程被设为1；时间全是假设。
    """
    torch.set_num_threads(1)
    if case == "pipeline":
        events = one_f_one_b(4, 8)
        baseline = gpipe(4, 8)
        peaks = activation_peaks(events, 4)
        assert peaks == [4, 3, 2, 1] and activation_peaks(baseline, 4) == [8] * 4
        assert max(e.end for e in events) == 22
        error = verify_pipeline_gradients(events, 4, 8)
        return {"ticks": 22, "gpipe_ticks": max(e.end for e in baseline),
                "1f1b_activation_peaks": peaks, "gpipe_activation_peaks": [8]*4,
                "weight_gradient_max_error": error, "bubble_fraction": 3/11}
    if case == "buckets":
        ready, sizes = [20, 40, 70, 100], [20_000_000] * 4
        small, tail = bucket_schedule(ready, sizes, [[0], [1], [2], [3]])
        big, big_tail = bucket_schedule(ready, sizes, [[0, 1, 2, 3]])
        _, too_small = bucket_schedule(ready, sizes, [[0], [1], [2], [3]], latency_ms=40)
        _, big_latency = bucket_schedule(ready, sizes, [[0, 1, 2, 3]], latency_ms=40)
        assert tail == 12 and big_tail == 42 and too_small > big_latency
        return {"small_bucket_events_ms": small, "large_bucket_events_ms": big,
                "exposed_tail_ms": tail, "large_exposed_tail_ms": big_tail,
                "high_latency_small_tail_ms": too_small, "high_latency_large_tail_ms": big_latency}
    if case == "timeline":
        union = interval_union([(0, 100), (40, 120)])
        assert union == 120
        return {"sum_ms_wrong": 180, "union_ms": union, "after_shorter_comm_ms": interval_union([(0, 100), (40, 100)])}
    if case == "diagnose":
        original = collective_arrival([110, 160], 20)
        network = collective_arrival([110, 160], 10)
        balanced = collective_arrival([110, 110], 20)
        assert original["observed_collective_ms"] == [70, 20]
        assert original["step_end_ms"] - balanced["step_end_ms"] == 50
        return {"original": original, "half_network": network, "fix_late_rank": balanced}
    if case == "async":
        events, end = buffer_pipeline(8)
        _, serial = buffer_pipeline(8, buffers=1)
        assert end == 68 and serial == 96
        return {"pipeline_us": end, "serial_us": serial, "events": events,
                "scope": "假定搬运4us、计算8us 的双缓冲事件模拟，不是 FA3 实测"}
    good, good_cross = topology_groups()
    bad, bad_cross = topology_groups(physical=[0, 4, 1, 5, 2, 6, 3, 7])
    assert good_cross == 0 and bad_cross == 2 and good == bad
    return {"logical_tp_groups": good, "local_mapping_cross_node_groups": good_cross,
            "interleaved_mapping_cross_node_groups": bad_cross, "scope": "拓扑排列模型，非互联测速"}


def main():
    """解析必填--case并打印run结果JSON，返回None；case不合法由argparse退出2。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["pipeline", "buckets", "timeline", "diagnose", "async", "topology"], required=True)
    print(json.dumps(run(parser.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
