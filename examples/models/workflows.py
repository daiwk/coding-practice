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
    """按显式假设返回预算对应的质量/时间字典，不是模型实测。

    budget为非负整数token预算；q0/qmax是[0,1]内初始/渐近成功率且q0<=qmax；
    tau为正有限token尺度，tokens_per_second为正有限token/秒速率。
    返回assumed_success浮点概率与think_seconds秒数，不含prefill/排队/答案时间。
    例如默认预算500得到约.61606与10秒；无生成、随机数或文件副作用。
    """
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

    events是可迭代事件流（也可为生成器），budget为非负整数token数。
    返回dict含used_tokens整数与finish_reason字符串：end表示看见结束事件，
    length表示下一个unit会超预算，stream_exhausted表示事件流先耗尽。
    会消费事件迭代器，包括触发length的那个unit；不打印或生成回答正文。
    'end'先于预算判断，因此恰好用满后收到end仍是正常结束。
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

    时长D为非负有限秒数，间隔为正有限秒数，单帧预算为正整数。
    返回dict：timestamps_seconds为升序浮点/数值时间戳列表，frames为其长度，
    visual_tokens_without_timestamps为帧数×单帧预算。D=10、间隔.5得到
    0..9.5共20帧；D=0返回空列表。只计算时间轴，不读取或解码真实视频。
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

    arrivals可为按时间非递减的二元组迭代器；所有时间须有限，音频长度和
    初始缓冲initial_seconds非负。返回dict：trace每个到达事件对应一个
    {arrival_seconds,buffer_seconds}字典，final_buffer_seconds为最终音频秒数，
    stall_seconds_before_last_arrival只累加最后到达前的墙钟欠载秒数，
    first_underrun_seconds为首次欠载时刻或None。不模拟最后一块之后的播放，
    不sleep、不输出音频；会消费传入迭代器。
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
        # buffer单位为“可播放音频秒”，delta是“墙钟秒”；按1倍速相减。
        # 已经卡顿的时间不形成负债，故截到0后再加audio，不能把gap再减一次。
        buffer = max(0.0, buffer - delta) + audio
        trace.append({"arrival_seconds": arrival, "buffer_seconds": buffer})
        previous = arrival
    return {"trace": trace, "stall_seconds_before_last_arrival": stalled,
            "first_underrun_seconds": first, "final_buffer_seconds": buffer}


@dataclass(frozen=True)
class Task:
    """一个不可变模拟任务：唯一名称name、非负工期seconds（墙钟秒）、前驱名称tuple。

    dependencies不是子任务列表；其中所有任务完成才可开始。构造只保存字段，
    任务图存在性、时长和环由schedule运行时校验，不启动真实worker。
    """
    name: str
    seconds: float
    dependencies: tuple[str, ...] = ()


def schedule(tasks, workers):
    """无sleep的离散事件调度：依赖完成才可开工，按名称选就绪任务。

    worker编号仅是模拟槽位，不创建真实代理/线程。固定时长、无失败重试，
    结果是该列表调度策略的工期而非任意DAG的最优解；输出start/end可核验。

    tasks为支持len且可重复遍历的Task序列，workers为正整数槽数；任务名唯一、
    工期有限非负、前驱名称须存在。返回dict：makespan_seconds为总完成时刻，
    total_work_seconds为全部工期之和，schedule是按开工顺序的记录列表，
    每条含task字符串、worker整数、start/end秒数。空图工期0，缺依赖或环
    抛ValueError；不修改任务，不做真实并发、等待、网络调用或结果汇总。
    """
    by_name = {task.name: task for task in tasks}
    if (not isinstance(workers, int) or workers < 1 or len(by_name) != len(tasks) or
            any(not task.name or not math.isfinite(task.seconds) or task.seconds < 0 or
                any(dep not in by_name for dep in task.dependencies) for task in tasks)):
        raise ValueError("任务名唯一、依赖存在、时长非负有限、worker数为正整数")
    remaining, finished = set(by_name), set()
    available, running, records = list(range(workers)), [], []
    # available堆保存空闲槽编号；running堆存(完成时间,槽号,任务名)。
    # finished只包含真正结束者，不把“已派发”误当成“依赖已满足”。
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
    """按case选择固定教学输入并返回实验字典，不打印；未知字符串抛ValueError。

    budget用500-token假设曲线及3-token停止流，返回概率/秒数和两种停止子字典；
    video用10秒/.5秒/256预算，返回采样字段与短事件覆盖bool；audio模拟20块
    .4秒音频及等速对照，返回缓冲轨迹/欠载字段和供给比；swarm构造5节点图，
    返回3-worker调度字段、serial_seconds=29与speedup=29/15。
    全部只做确定性算例和断言，不调用Qwen/Kimi，也不真正播放或启动子代理。
    """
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
    """解析--case并打印所选工作流实验的JSON；正常返回None，不写盘或调用服务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["budget", "video", "audio", "swarm"], required=True)
    case = parser.parse_args().case
    print(json.dumps({"case": case, **workflow_case(case)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
