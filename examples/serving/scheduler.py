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
    name: str
    arrival_ms: float
    prompt: int
    output: int


@dataclass
class Running:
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
    """
    if min(slots, token_budget, chunk, blocks, block_size) <= 0 or token_budget < slots:
        raise ValueError("预算/容量必须为正且 token_budget 至少覆盖所有 decode 槽")
    if len({j.name for j in jobs}) != len(jobs):
        raise ValueError("请求 ID 必须唯一")
    if any(j.prompt <= 0 or j.output <= 0 or not math.isfinite(j.arrival_ms) or j.arrival_ms < 0 for j in jobs):
        raise ValueError("长度必须为正，到达时间不能为负")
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
    """
    def __init__(self, max_queued: int, kv_pages: int, block_size: int,
                 tenant_tokens: dict[str, int]):
        if min(max_queued, kv_pages, block_size) <= 0 or any(v <= 0 for v in tenant_tokens.values()):
            raise ValueError("容量必须为正")
        self.max_queued, self.kv_pages, self.block_size = max_queued, kv_pages, block_size
        self.limits = tenant_tokens.copy()
        self.live: dict[str, tuple[str, int, int]] = {}

    def accept(self, d: Demand, now_ms: float, queue_ms: float = 0) -> tuple[bool, str]:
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
        return self.live.pop(name, None) is not None


def deficit_round_robin(queues: dict[str, list[int]], quantum: dict[str, int]) -> list[tuple[str, int]]:
    """带权 DRR，以 token 而非请求数扣费；每次访问累加额度直到可执行队首。

    本例有限请求必然完成。长请求额度可跨轮积累，不能在轮末清零，否则
    cost>quantum 的请求永久饥饿。真实调度还要结合 deadline 与在途 decode 保留。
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
    if case == "batching":
        jobs = [Job("short", 0, 2, 2), Job("long", 0, 2, 8), Job("waiting", 0, 2, 2)]
        fixed = simulate(jobs, continuous=False)
        rolling = simulate(jobs)
        assert all(fixed["completed"][j.name]["tokens"] == rolling["completed"][j.name]["tokens"] for j in jobs)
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
            ts = r["completed"]["stream"]["times_ms"]
            return max(b - a for a, b in zip(ts, ts[1:]))
        def ttft(r):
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["batching", "chunked", "admission"], default="batching")
    print(json.dumps(demo(p.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
