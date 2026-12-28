"""思考预算、视频时间覆盖、流式音频与依赖调度的确定性实验。

仅复现讲义中的应用/系统机制，不调用Qwen或Kimi API，不生成真实推理文本、
视频语义或音频；质量曲线和任务时长均为明确的教学假设。
"""

import argparse
from dataclasses import dataclass
import heapq
import json
import math


def budget_curve(budget, q0=.3, qmax=.8, tau=500, tokens_per_second=50):
    """预算单位token，tau也为token，除生成速率得到秒；只估计思考阶段。"""
    if (not isinstance(budget, int) or budget < 0 or not 0 <= q0 <= qmax <= 1 or
            not all(math.isfinite(x) and x > 0 for x in (tau, tokens_per_second))):
        raise ValueError("预算为非负整数，0<=q0<=qmax<=1，尺度/速率为正有限数")
    return {"assumed_success": q0 + (qmax - q0) * -math.expm1(-budget / tau),
            "think_seconds": budget / tokens_per_second}


def generation_budget(events, budget):
    """只统计可见生成事件与停止原因；预算用尽不冒充正常结束。

    每个'unit'代表一个教学token；'end'是显式结束事件，不占token。
    真实Qwen的聊天模板、思考关闭标记及最终答案预算需按具体checkpoint处理。
    此状态机不伪造特殊token或保证截断后仍有完整答案。
    """
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("预算必须为非负整数")
    consumed = 0
    for event in events:
        if event == "end":
            return {"used_tokens": consumed, "finish_reason": "end"}
        if event != "unit":
            raise ValueError("未知生成事件")
        if consumed == budget:
            return {"used_tokens": consumed, "finish_reason": "length"}
        consumed += 1
    return {"used_tokens": consumed, "finish_reason": "stream_exhausted"}


def sample_video(duration_seconds, interval_seconds, tokens_per_frame):
    """在半开区间[0,D)的起点均匀取帧；明确不取D处不存在的下一帧。

    时间戳单位秒；整数下标乘间隔而非不断浮点相加，减少累计误差。
    视觉token仅计帧预算，不含时间戳、文本、动态裁图；不是Qwen处理器实现。
    """
    if (not math.isfinite(duration_seconds) or duration_seconds < 0 or
            not math.isfinite(interval_seconds) or interval_seconds <= 0 or
            not isinstance(tokens_per_frame, int) or tokens_per_frame < 1):
        raise ValueError("时长非负有限数，间隔正有限数，单帧预算正整数")
    timestamps = [i * interval_seconds for i in range(math.ceil(duration_seconds / interval_seconds))
                  if i * interval_seconds < duration_seconds]
    return {"timestamps_seconds": timestamps, "frames": len(timestamps),
            "visual_tokens_without_timestamps": len(timestamps) * tokens_per_frame}


def audio_buffer(arrivals, initial_seconds):
    """arrivals为(到达墙钟秒数,该块可播放音频秒数)；t=0已开始播放。

    每段时间先消费缓冲，再加入新块；欠载量=max(0,间隔-B)。用事件到达时间
    可区分平均供给不足和网络抖动，平均rho>=1并不保证永不卡顿。初始缓冲
    是已经积累的音频，其采集/首声等待不在这段播放时间轴内。
    """
    if not math.isfinite(initial_seconds) or initial_seconds < 0:
        raise ValueError("初始缓冲为非负有限秒数")
    previous, buffer, stalled, first = 0.0, initial_seconds, 0.0, None
    trace = []
    for arrival, audio in arrivals:
        if (not all(math.isfinite(x) for x in (arrival, audio)) or arrival < previous or audio < 0):
            raise ValueError("到达时间非递减，音频长度非负且均有限")
        delta = arrival - previous
        gap = max(0.0, delta - buffer)
        # 1e-12秒内仅作为浮点舍入，不把.1/.5的相减误差报告成听感停顿。
        if gap > 1e-12:
            stalled += gap
            if first is None:
                first = previous + buffer
        buffer = max(0.0, buffer - delta) + audio
        trace.append({"arrival_seconds": arrival, "buffer_seconds": buffer})
        previous = arrival
    return {"trace": trace, "stall_seconds_before_last_arrival": stalled,
            "first_underrun_seconds": first, "final_buffer_seconds": buffer}


@dataclass(frozen=True)
class Task:
    name: str
    seconds: float
    dependencies: tuple[str, ...] = ()


def schedule(tasks, workers):
    """无sleep的离散事件调度：依赖完成才可开工，按名称选就绪任务。

    worker编号仅是模拟槽位，不创建真实代理/线程。固定时长、无失败重试，
    结果是该列表调度策略的工期而非任意DAG的最优解；输出start/end可核验。
    """
    by_name = {task.name: task for task in tasks}
    if (not isinstance(workers, int) or workers < 1 or len(by_name) != len(tasks) or
            any(not task.name or not math.isfinite(task.seconds) or task.seconds < 0 or
                any(dep not in by_name for dep in task.dependencies) for task in tasks)):
        raise ValueError("任务名唯一、依赖存在、时长非负有限、worker数为正整数")
    remaining, finished = set(by_name), set()
    available, running, records = list(range(workers)), [], []
    clock = 0.0
    while remaining or running:
        ready = sorted(name for name in remaining if set(by_name[name].dependencies) <= finished)
        for name in ready[:len(available)]:
            worker = heapq.heappop(available)
            end = clock + by_name[name].seconds
            heapq.heappush(running, (end, worker, name))
            records.append({"task": name, "worker": worker, "start": clock, "end": end})
            remaining.remove(name)
        if not running:
            raise ValueError("任务图含环，剩余任务无可用依赖路径")
        clock = running[0][0]
        # 同一时刻完成的全部任务先归还worker再重新挑选，防止人为引入串行化。
        while running and running[0][0] == clock:
            _, worker, name = heapq.heappop(running)
            finished.add(name)
            heapq.heappush(available, worker)
    return {"makespan_seconds": clock, "total_work_seconds": sum(t.seconds for t in tasks),
            "schedule": records}


def workflow_case(case):
    if case == "budget":
        curve = budget_curve(500)
        truncated = generation_budget(["unit"] * 4 + ["end"], 3)
        ended = generation_budget(["unit"] * 3 + ["end"], 3)
        assert abs(curve["assumed_success"] - .6160602794142788) < 1e-12
        assert curve["think_seconds"] == 10 and truncated["finish_reason"] == "length"
        assert ended["finish_reason"] == "end"
        return {**curve, "truncated": truncated, "ended_at_budget": ended,
                "scope": "Qwen3讲义假设曲线与停止状态；非模型实测、非聊天模板复现"}
    if case == "video":
        output = sample_video(10, .5, 256)
        # 短事件在[.21,.29)，默认采样点0和.5都看不到，时间戳不能补回画面。
        covered = any(.21 <= t < .29 for t in output["timestamps_seconds"])
        dense = sample_video(10, .05, 256)
        assert not covered and any(.21 <= t < .29 for t in dense["timestamps_seconds"])
        assert output["frames"] == 20 and output["visual_tokens_without_timestamps"] == 5120
        return {**output, "short_event_covered": covered,
                "scope": "固定间隔覆盖实验；未复现DeepStack、MRoPE或动态分辨率处理器"}
    if case == "audio":
        arrivals = [(i * .5, .4) for i in range(1, 21)]
        output = audio_buffer(arrivals, .5)
        stable = audio_buffer([(i * .5, .5) for i in range(1, 21)], .5)
        assert output["stall_seconds_before_last_arrival"] > 0
        assert stable["first_underrun_seconds"] is None
        return {"supply_ratio": .4 / .5, **output,
                "balanced_supply_stall_seconds": stable["stall_seconds_before_last_arrival"],
                "scope": "模型外播放缓冲模拟，不是Thinker/Talker、ARIA或真实音质评测"}
    if case == "swarm":
        tasks = [Task("plan", 2), *[Task(f"research{i}", seconds, ("plan",))
                                    for i, seconds in enumerate([6, 8, 10])],
                 Task("merge", 3, ("research0", "research1", "research2"))]
        serial, parallel = schedule(tasks, 1), schedule(tasks, 3)
        assert serial["makespan_seconds"] == 29 and parallel["makespan_seconds"] == 15
        assert parallel["total_work_seconds"] == serial["total_work_seconds"]
        return {"serial_seconds": 29, **parallel, "speedup": 29 / 15,
                "scope": "固定DAG模拟，不是Kimi Agent Swarm实现；未估计token成本/真实工具限流"}
    raise ValueError(case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["budget", "video", "audio", "swarm"], required=True)
    case = parser.parse_args().case
    print(json.dumps({"case": case, **workflow_case(case)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
