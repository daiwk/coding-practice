"""离散事件推理调度器与有界准入，不把合成时间当硬件基准。

每轮成本 = 1 ms 启动 + 0.1 ms/prefill-token + 0.5 ms/decode-token。
这是可控负载模型，不包含 attention 长度、GPU 并行与网络；结论仅用于检查
状态、资源和干扰方向。页分配复用 cache.PagePool，结束/取消都必须归还页。
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
import math

from .cache import PagePool


@dataclass(frozen=True)
class Job:
    """合成请求的不可变输入：唯一 name、非负有限 arrival_ms，以及正整数长度。

    prompt 是输入 token 数，output 是计划生成的数量；两者不是 token 数组。
    输出长度预先已知，使仿真可以保守预约完整生命周期的 KV 页。
    """
    name: str
    arrival_ms: float
    prompt: int
    output: int


@dataclass
class Running:
    """活跃请求：job 为原输入，prefetched 是已写入的提示 token 数。

    generated:[G] 存合成输出 ID，times:[G] 是同一仿真时钟的交付毫秒数；
    G=0 仍在 prefill，G>0 下轮进入 decode。两列表始终按输出顺序对齐。
    """
    job: Job
    prefetched: int = 0
    generated: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)


def simulate(jobs: list[Job], *, slots: int = 2, token_budget: int = 32,
             chunk: int = 4, continuous: bool = True, blocks: int = 128,
             block_size: int = 4) -> dict:
    """Decode 优先；余下 token 预算用于 prefill，每请求最多推进一个 chunk。

    提前保留 ceil((prompt+output-1)/block_size) 页，保护在途流增长；这里
    output 是已知合成上限，生产输出未知时应使用 max_new_tokens/保守预测。
    首 token 由最后一个 prefill 位置产生，其自身 KV 要到下一轮消费时写入。
    固定批模式只在整批结束后补位，短请求仍立即完成而不是延迟返回。

    jobs 是 Job 列表；slots 为每轮最大请求数，token_budget 为全轮可处理
    token 数（须≥slots），chunk 为每请求一次最多 prefill 数，blocks 与
    block_size 指页池页数/每页 token 数。以上整数须为正；单请求峰值页数
    不得超过池，否则抛 ValueError。continuous 决定是否迭代边界补位。
    返回 completed:{name:{arrival_ms,tokens:[output],times_ms:[output]}}、
    trace:[迭代字典]、iterations、makespan_ms、free_pages、synthetic=True。
    trace 每项记录起止 ms、两类 token 数及 (名字,阶段,本轮数) actions；
    所有时间来自模块给定成本公式而非时钟，输入 jobs 不改、局部页池最终归还。
    """
    if min(slots, token_budget, chunk, blocks, block_size) <= 0 or token_budget < slots:
        raise ValueError("预算/容量必须为正且 token_budget 至少覆盖所有 decode 槽")
    if len({j.name for j in jobs}) != len(jobs):
        raise ValueError("请求 ID 必须唯一")
    if any(j.prompt <= 0 or j.output <= 0 or not math.isfinite(j.arrival_ms) or j.arrival_ms < 0 for j in jobs):
        raise ValueError("长度必须为正，到达时间不能为负")
    # 峰值有效 KV 是 prompt+output-1：最后发出的 token 不再作为下一轮输入。
    # 对该数做整数 ceil 除法；返回“页数”，不是已分配字节或当前 KV 长度。
    reserve = lambda j: (j.prompt + j.output - 2 + block_size) // block_size
    if any(reserve(j) > blocks for j in jobs):
        raise ValueError("单请求超过整个 KV 池，不能无界等待")
    pending = deque(sorted(jobs, key=lambda j: j.arrival_ms))
    waiting, active, completed, trace = deque(), [], {}, []
    pool, now, iterations = PagePool(blocks, block_size), 0.0, 0
    while pending or waiting or active:
        while pending and pending[0].arrival_ms <= now:
            waiting.append(pending.popleft())
        if continuous or not active:
            reserved = sum(reserve(r.job) for r in active)
            while waiting and len(active) < slots and reserved + reserve(waiting[0]) <= blocks:
                job = waiting.popleft()
                pool.create(job.name)
                active.append(Running(job))
                reserved += reserve(job)
        if not active:
            if pending:
                now = max(now, pending[0].arrival_ms)
                continue
            if waiting:
                raise AssertionError("没有活跃任务却无法准入")
            break
        budget, actions = token_budget, []
        # 所有活跃 decode 都先推进，避免长 prefill 消耗所有 token 预算。
        for r in active:
            if r.generated:
                actions.append((r, "decode", 1))
                budget -= 1
        for r in active:
            if not r.generated and budget:
                n = min(chunk, r.job.prompt - r.prefetched, budget)
                actions.append((r, "prefill", n))
                budget -= n
        prefill_n = sum(n for _, kind, n in actions if kind == "prefill")
        decode_n = sum(n for _, kind, n in actions if kind == "decode")
        start = now
        # 同轮所有动作在这一合成 end 时刻交付；不能把它解释为并行 kernel 实测。
        now += 1 + .1 * prefill_n + .5 * decode_n
        for r, kind, n in actions:
            if kind == "prefill":
                pool.append(r.job.name, list(range(r.prefetched, r.prefetched + n)))
                r.prefetched += n
                emit = r.prefetched == r.job.prompt
            else:
                pool.append(r.job.name, [r.generated[-1]])
                emit = True
            if emit:
                # 合成生成器与调度独立，固定结果让固定批/连续批可逐请求对照。
                r.generated.append(1000 + len(r.generated))
                r.times.append(now)
            if len(r.generated) == r.job.output:
                completed[r.job.name] = {"arrival_ms": r.job.arrival_ms,
                                         "tokens": r.generated.copy(), "times_ms": r.times.copy()}
                pool.release(r.job.name)
        active = [r for r in active if r.job.name not in completed]
        pool.check()
        trace.append({"start_ms": start, "end_ms": now, "prefill_tokens": prefill_n,
                      "decode_tokens": decode_n,
                      "actions": [(r.job.name, kind, n) for r, kind, n in actions]})
        iterations += 1
    assert len(pool.free) == blocks
    return {"completed": completed, "trace": trace, "iterations": iterations,
            "makespan_ms": now, "free_pages": len(pool.free), "synthetic": True}


@dataclass(frozen=True)
class Demand:
    """准入需求：name/tenant 标识请求与租户，prompt/max_output 为正 token 数。

    deadline_ms 为服务端同一时钟的绝对截止，service_ms 为预测剩余执行毫秒；
    这里按整个请求完成期限判断，不是独立的首字 deadline。
    """
    name: str
    tenant: str
    prompt: int
    max_output: int
    deadline_ms: float
    service_ms: float


class Admission:
    """按租户预留 token、全局峰值 KV 页和 deadline 接受；不以 RPS 代替成本。

    这是显式预约式限制，不是生产速率预测器。排队时长由调用者传入；用同一
    服务端时钟计算 slack。输出按上限预留，完成/取消幂等释放，不偷占旧流余量。

    limits:{租户:token 上限}；live:{请求:(租户,预约 token 数,预约页数)}。
    max_queued 实际约束全部尚未 release 的请求数，包含排队与在途，非仅等待队列。
    """
    def __init__(self, max_queued: int, kv_pages: int, block_size: int,
                 tenant_tokens: dict[str, int]):
        """设正整数请求数/页数/块长和各租户 token 上限；复制配额表，初始无预约。"""
        if min(max_queued, kv_pages, block_size) <= 0 or any(v <= 0 for v in tenant_tokens.values()):
            raise ValueError("容量必须为正")
        self.max_queued, self.kv_pages, self.block_size = max_queued, kv_pages, block_size
        self.limits = tenant_tokens.copy()
        self.live: dict[str, tuple[str, int, int]] = {}

    def accept(self, d: Demand, now_ms: float, queue_ms: float = 0) -> tuple[bool, str]:
        """按租户身份、时限、token配额、KV、数量顺序检查 d；通过后登记预约，返回 (True,'accepted')。

        now_ms 是当前绝对时间，queue_ms 是非负预计排队毫秒；若
        now+queue+service>deadline 返回 (False,'deadline')，等号允许通过。
        其他拒绝原因是 unknown_tenant/tenant_tokens/kv_growth_reserve/
        queue_bound，拒绝不占资源。重复 name、无效长度/时间抛 ValueError。
        token 配额预留 prompt+max_output，KV 页只预留其中前总数-1 个位置。
        """
        if d.name in self.live:
            raise ValueError("重复请求 ID")
        if d.prompt <= 0 or d.max_output <= 0 or min(d.service_ms, queue_ms) < 0:
            raise ValueError("长度/时间不合法")
        if not all(math.isfinite(x) for x in (d.deadline_ms, now_ms, queue_ms, d.service_ms)):
            raise ValueError("时间必须有限")
        if d.tenant not in self.limits:
            return False, "unknown_tenant"
        if now_ms + queue_ms + d.service_ms > d.deadline_ms:
            return False, "deadline"
        tokens = d.prompt + d.max_output
        pages = (tokens - 2 + self.block_size) // self.block_size
        if sum(v[1] for v in self.live.values() if v[0] == d.tenant) + tokens > self.limits[d.tenant]:
            return False, "tenant_tokens"
        if sum(v[2] for v in self.live.values()) + pages > self.kv_pages:
            return False, "kv_growth_reserve"
        if len(self.live) >= self.max_queued:
            return False, "queue_bound"
        self.live[d.name] = d.tenant, tokens, pages
        return True, "accepted"

    def release(self, name: str) -> bool:
        """完成/取消时删除预约；原来存在返回 True，否则 False，重复调用不多释放资源。"""
        return self.live.pop(name, None) is not None


def deficit_round_robin(queues: dict[str, list[int]], quantum: dict[str, int]) -> list[tuple[str, int]]:
    """带权 DRR，以 token 而非请求数扣费；每次访问累加额度直到可执行队首。

    本例有限请求必然完成。长请求额度可跨轮积累，不能在轮末清零，否则
    cost>quantum 的请求永久饥饿。真实调度还要结合 deadline 与在途 decode 保留。

    queues:{租户:[正整数 token 成本,...]} 保持各租户原顺序；quantum 用相同
    租户集合指定每访问一轮新增的正额度。返回按服务顺序的 (租户,成本) 列表，
    长度为所有请求数；输入被复制为 deque，不修改原列表。集合/成本错误报错。
    """
    if set(queues) != set(quantum) or any(q <= 0 for q in quantum.values()):
        raise ValueError("租户集合和正 quantum 必须一致")
    if any(c <= 0 for costs in queues.values() for c in costs):
        raise ValueError("token 成本必须为正")
    work = {t: deque(q) for t, q in queues.items()}
    deficit, result = dict.fromkeys(work, 0), []
    while any(work.values()):
        for tenant, queue in work.items():
            if not queue:
                deficit[tenant] = 0
                continue
            deficit[tenant] += quantum[tenant]
            while queue and queue[0] <= deficit[tenant]:
                cost = queue.popleft()
                deficit[tenant] -= cost
                result.append((tenant, cost))
    return result


def demo(case: str) -> dict:
    """运行内置固定负载并返回核对字典，不测硬件，也不打印。

    batching 用输出长 2/8/2 的三个请求检查固定/连续批输出一致与等待者首字；
    chunked 用 1-token 在途提示+64-token 文档比较最坏 ITL 与文档 TTFT（ms）；
    admission 用关键/普通租户验证时限、配额拒绝及 token DRR 首轮顺序。
    batching 返回 continuous_waiting_ttft_ms/fixed_waiting_ttft_ms、
    tokens_identical/free_pages；chunked 返回大小块各自的 max_itl_ms 和
    document_ttft_ms；admission 返回 accepted 计数、两种 rejection 原因、
    first_round_tenants:[3] 和 cancel_release_idempotent。未知 case 抛 ValueError。
    """
    if case == "batching":
        jobs = [Job("short", 0, 2, 2), Job("long", 0, 2, 8), Job("waiting", 0, 2, 2)]
        fixed = simulate(jobs, continuous=False)
        rolling = simulate(jobs)
        assert all(fixed["completed"][j.name]["tokens"] == rolling["completed"][j.name]["tokens"] for j in jobs)
        # waiting 到达时刻为 0，所以首个绝对输出时间恰好也是它的 TTFT（ms）。
        first = lambda r: r["completed"]["waiting"]["times_ms"][0]
        assert first(rolling) < first(fixed)
        return {"synthetic": True, "continuous_waiting_ttft_ms": first(rolling),
                "fixed_waiting_ttft_ms": first(fixed), "tokens_identical": True,
                "free_pages": rolling["free_pages"]}
    if case == "chunked":
        jobs = [Job("stream", 0, 1, 8), Job("document", 2, 64, 2)]
        big = simulate(jobs, token_budget=80, chunk=64)
        small = simulate(jobs, token_budget=80, chunk=4)
        def gap(r):
            """从 simulate 返回值取 stream 的相邻输出间隔最大值，返回合成 ms 标量。"""
            ts = r["completed"]["stream"]["times_ms"]
            return max(b - a for a, b in zip(ts, ts[1:]))
        def ttft(r):
            """从 simulate 返回值取 document 首个输出减到达时间，返回合成 TTFT 毫秒。"""
            x = r["completed"]["document"]
            return x["times_ms"][0] - x["arrival_ms"]
        assert gap(small) < gap(big) and ttft(small) > ttft(big)
        return {"synthetic": True, "large_chunk_max_itl_ms": gap(big),
                "small_chunk_max_itl_ms": gap(small), "large_chunk_document_ttft_ms": ttft(big),
                "small_chunk_document_ttft_ms": ttft(small)}
    if case == "admission":
        gate = Admission(3, 8, 4, {"critical": 20, "normal": 12})
        a = gate.accept(Demand("a", "critical", 4, 8, 200, 120), 0, 50)
        late = gate.accept(Demand("late", "normal", 2, 2, 200, 120), 0, 150)
        quota = gate.accept(Demand("huge", "normal", 10, 10, 1000, 50), 0)
        b = gate.accept(Demand("b", "normal", 4, 8, 300, 120), 0)
        order = deficit_round_robin({"critical": [4] * 6, "normal": [4] * 3}, {"critical": 8, "normal": 4})
        assert a[0] and b[0] and late == (False, "deadline") and quota == (False, "tenant_tokens")
        assert [t for t, _ in order[:3]] == ["critical", "critical", "normal"]
        assert gate.release("a") and not gate.release("a")
        return {"accepted": 2, "deadline_rejection": late[1], "quota_rejection": quota[1],
                "first_round_tenants": [t for t, _ in order[:3]], "cancel_release_idempotent": True}
    raise ValueError(case)


def main() -> None:
    """读取 --case（默认 batching），执行局部负载断言并打印结果 JSON，返回 None。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["batching", "chunked", "admission"], default="batching")
    p.add_argument("--device", choices=["cpu", "cuda"], default=None,
                   help="显式选择真实小模型后端；省略保留标准库模拟，真实后端使用固定分块/动态批负载")
    a = p.parse_args()
    if a.device:
        if a.case == "admission":
            p.error("admission 仅有控制逻辑模拟；GPU 示例请选择 batching/chunked")
        from .gpu import scheduled_demo
        result = scheduled_demo(a.device)
    else:
        result = demo(a.case)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
