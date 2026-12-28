"""KV 跨池交接、分层保存、连续前缀目录与负载路由的 CPU 状态模型。

payload 是不可变的标量 KV 行，copy/ACK/失败/背压是真实状态变换；不存在
RDMA、磁盘或 GPU 计时。网络时间均是 size_bytes/bandwidth_bytes_per_s。
这里的控制面应留在主机，GPU 可承接 KV gather/scatter、布局变换和重分片。
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass, field
import json
import math

from .cache import CacheIdentity


@dataclass(frozen=True)
class KVState:
    identity: CacheIdentity
    tokens: tuple[int, ...]
    rows: tuple[float, ...]
    next_position: int

    def validate(self) -> None:
        if not self.tokens or len(self.rows) != len(self.tokens) or self.next_position != len(self.tokens):
            raise ValueError("交接必须包含匹配的 KV、token 和绝对逻辑位置")
        if any(not math.isfinite(x) for x in self.rows):
            raise ValueError("无效 KV payload")


@dataclass
class DecodePool:
    identity: CacheIdentity
    slots: int
    staged: dict[str, KVState] = field(default_factory=dict)
    active: dict[str, KVState] = field(default_factory=dict)

    def stage(self, name: str, state: KVState) -> None:
        state.validate()
        if self.slots <= 0 or len(self.staged) + len(self.active) >= self.slots:
            raise BufferError("下游无 slot，回压 prefill，不接受无界 KV 积压")
        if name in self.staged or name in self.active:
            raise ValueError("重复交接 ID")
        if state.identity != self.identity:
            raise ValueError("模型/租户/adapter/位置/dtype schema 不兼容")
        self.staged[name] = state

    def commit(self, name: str) -> None:
        self.active[name] = self.staged.pop(name)

    def decode_one(self, name: str, token: int, kv_row: float) -> None:
        state = self.active[name]
        updated = KVState(state.identity, state.tokens + (token,), state.rows + (kv_row,),
                          state.next_position + 1)
        updated.validate()
        self.active[name] = updated


def handoff(source: dict[str, KVState], target: DecodePool, name: str,
            *, fail_before_ack: bool = False) -> bool:
    """源持有状态直到目标 staged 且确认可接管；失败不丢最后一份副本。

    模拟单进程同步事务。生产需要持久 transfer ID、租约和幂等 ACK 才能处理
    ACK 丢失/进程崩溃；这里没有声称解决分布式 exactly-once。
    """
    target.stage(name, source[name])
    if fail_before_ack:
        del target.staged[name]
        return False
    target.commit(name)
    del source[name]
    return True


class TieredStore:
    """两个有界层的 LRU；写入慢层成功后才移除显存层最后一份 KV。

    慢层满时拒绝卸载并保留原数据；不偷偷删除活跃状态。不模拟磁盘延迟。
    """
    def __init__(self, hot_capacity: int, cold_capacity: int):
        if min(hot_capacity, cold_capacity) <= 0:
            raise ValueError("层容量必须为正")
        self.hot_capacity, self.cold_capacity = hot_capacity, cold_capacity
        self.hot: OrderedDict[str, KVState] = OrderedDict()
        self.cold: OrderedDict[str, KVState] = OrderedDict()

    def offload(self, name: str, *, fail_copy: bool = False) -> bool:
        if fail_copy or (name not in self.cold and len(self.cold) >= self.cold_capacity):
            return False
        self.cold[name] = self.hot[name]
        del self.hot[name]
        return True

    def put(self, name: str, state: KVState) -> None:
        state.validate()
        if name not in self.hot and len(self.hot) >= self.hot_capacity:
            oldest = next(iter(self.hot))
            if not self.offload(oldest):
                raise BufferError("慢层满，不能覆盖最后一份状态")
        self.hot[name] = state
        self.hot.move_to_end(name)
        self.cold.pop(name, None)

    def load(self, name: str) -> KVState:
        if name in self.hot:
            self.hot.move_to_end(name)
            return self.hot[name]
        state = self.cold[name]  # 不先删除慢层；put 失败时仍可重试。
        # 请求项本来就在慢层，可将其槽与 hot 的 victim 原子交换。
        victim = next(iter(self.hot)) if len(self.hot) >= self.hot_capacity else None
        if victim is not None:
            victim_state = self.hot.pop(victim)
            del self.cold[name]
            self.cold[victim] = victim_state
        else:
            del self.cold[name]
        self.hot[name] = state
        return state


def prefix_keys(identity: CacheIdentity, tokens: list[int], block_size: int) -> list[tuple]:
    if block_size <= 0:
        raise ValueError("块长必须为正")
    # 每个完整块以全部祖先身份命名，改写任一 token 后后面的旧块均不匹配。
    return [(identity, tuple(tokens[:end])) for end in range(block_size, len(tokens) + 1, block_size)]


def contiguous_lookup(keys: list[tuple], locations: list[set[tuple]]) -> tuple[int, list[int]]:
    """按位置集合优先级查找，遇首个在所有层都缺失的块就停止。"""
    sources = []
    for key in keys:
        where = next((i for i, blocks in enumerate(locations) if key in blocks), None)
        if where is None:
            break
        sources.append(where)
    return len(sources), sources


@dataclass(frozen=True)
class APPCandidate:
    session: str
    position: int
    is_private_tail: bool
    invalidated: bool
    revisit_cost: float
    retention: float
    observations: int

    @property
    def score(self) -> float:
        if self.observations < 0 or self.revisit_cost < 0 or not 0 <= self.retention <= 1:
            raise ValueError("APP 观测或概率无效")
        return self.revisit_cost / max(self.retention, 1 / (self.observations + 1))


def app_victim(candidates: list[APPCandidate]) -> APPCandidate:
    """APP 私有尾块子问题：优先失效尾块，其次最大 W/max(q,1/(N+1))。

    上游应从相邻提示的 LCP 估计 8 段保留率；这里显式输入已估计的 q，未
    复现论文完整在线预测器，也不实现共享块与私有块之间的完整竞争策略。
    """
    eligible = [c for c in candidates if c.is_private_tail]
    if not eligible:
        raise ValueError("没有可淘汰的私有尾块")
    return max(eligible, key=lambda c: (c.invalidated, c.score, c.session, c.position))


@dataclass
class Worker:
    name: str
    queue_ms: float
    prefill_tokens_per_s: float
    cached: set[tuple]


def route(workers: list[Worker], identity: CacheIdentity, tokens: list[int],
          block_size: int) -> tuple[str, dict[str, float]]:
    """用预计完成时间路由，并立即预记本次剩余 prefill 工作以免热点羊群。"""
    if not workers or len({w.name for w in workers}) != len(workers):
        raise ValueError("候选 worker 必须非空且名字唯一")
    estimates, work_ms = {}, {}
    keys = prefix_keys(identity, tokens, block_size)
    for w in workers:
        if w.queue_ms < 0 or w.prefill_tokens_per_s <= 0:
            raise ValueError("负载/速率不合法")
        hit, _ = contiguous_lookup(keys, [w.cached])
        work_ms[w.name] = (len(tokens) - hit * block_size) / w.prefill_tokens_per_s * 1000
        estimates[w.name] = w.queue_ms + work_ms[w.name]
    chosen = min(workers, key=lambda w: (estimates[w.name], w.name))
    chosen.queue_ms += work_ms[chosen.name]
    return chosen.name, estimates


def transfer_ms(size_bytes: int, bandwidth_bytes_per_s: float, fixed_ms: float = 0) -> float:
    if size_bytes < 0 or bandwidth_bytes_per_s <= 0 or fixed_ms < 0:
        raise ValueError("字节/带宽/固定开销不合法")
    return size_bytes / bandwidth_bytes_per_s * 1000 + fixed_ms


def demo(case: str) -> dict:
    identity = CacheIdentity("v1", "tenant")
    state = KVState(identity, (1, 2, 3), (.1, .2, .3), 3)
    if case == "pd":
        source, downstream = {"r": state}, DecodePool(identity, 1)
        assert not handoff(source, downstream, "r", fail_before_ack=True) and source["r"] == state
        assert handoff(source, downstream, "r") and "r" not in source
        downstream.decode_one("r", 4, .4)
        assert downstream.active["r"].next_position == 4
        try:
            handoff({"s": state}, downstream, "s")
        except BufferError:
            backpressure = True
        else:
            raise AssertionError("应保护已占用的 decode slot")
        cost = transfer_ms(8192 * 128 * 1024, 50e9, 3)
        assert abs(cost - 24.47483648) < 1e-8
        return {"synthetic_transfer_ms": cost, "failed_copy_preserved_source": True,
                "decode_next_position": 4, "backpressure": backpressure}
    if case == "tiered":
        store = TieredStore(1, 1)
        store.put("a", state)
        assert not store.offload("a", fail_copy=True) and "a" in store.hot
        store.put("b", state)
        assert store.load("a") == state and "b" in store.cold and "a" in store.hot
        fast, slow = transfer_ms(512 * 2**20, 16e9), transfer_ms(512 * 2**20, 4e9)
        assert fast < 50 < slow
        return {"failed_write_preserved_last_copy": True, "hot": list(store.hot), "cold": list(store.cold),
                "synthetic_fast_restore_ms": fast, "synthetic_slow_restore_ms": slow,
                "recompute_ms": 50, "fast_path_choice": "restore", "slow_path_choice": "recompute"}
    if case == "core":
        keys = prefix_keys(identity, list(range(8)), 1)
        local = set(keys[:2] + keys[3:7])  # 第 3 块在 peer，第 8 块已改写不匹配。
        peer = {keys[2]}
        h0, _ = contiguous_lookup(keys, [local])
        h1, places = contiguous_lookup(keys, [local, peer])
        old, union = (8 - h0) * 2, .5 + places.count(1) * 1 + (8 - h1) * 2
        assert (h0, h1) == (2, 7) and abs(old - union - 8.5) < 1e-12
        candidates = [APPCandidate("active", 6, True, False, 2, .8, 9),
                      APPCandidate("old_tail", 7, True, True, 1, .2, 9),
                      APPCandidate("shared", 3, False, False, 100, .1, 9)]
        victim = app_victim(candidates)
        assert victim.session == "old_tail"
        return {"local_contiguous_blocks": h0, "union_contiguous_blocks": h1,
                "peer_blocks_transferred": places.count(1), "synthetic_saved_ms": old - union,
                "APP_private_tail_victim": victim.session}
    if case == "routing":
        tokens = list(range(8000))
        cached = set(prefix_keys(identity, tokens, 16))
        workers = [Worker("A", 300, 100000, cached), Worker("B", 20, 100000, set())]
        chosen, costs = route(workers, identity, tokens, 16)
        assert chosen == "B" and costs == {"A": 300, "B": 100}
        return {"chosen": chosen, "synthetic_expected_ttft_ms": costs, "B_reserved_queue_ms": workers[1].queue_ms}
    if case == "pool":
        keys = prefix_keys(identity, list(range(8)), 1)
        h, _ = contiguous_lookup(keys, [set(keys[:2]), set(keys[2:])])
        remote = transfer_ms(8192 * 128 * 1024, 50e9, 10)
        replay = 8192 / 100000 * 1000
        # 索引过时：实际数据少一块后只可复用两块，不能继续信任旧目录。
        actual, _ = contiguous_lookup(keys, [set(keys[:2]), set(keys[3:])])
        assert h == 8 and actual == 2 and remote < replay
        return {"indexed_blocks": h, "verified_blocks_after_eviction": actual,
                "synthetic_remote_ms": remote, "synthetic_replay_ms": replay,
                "synthetic_saved_ms": replay - remote, "missing_block_action": "recompute from first gap"}
    if case == "parallel":
        # 行分片输入特征，两个 rank 产生输出部分和；sum 模拟 all-reduce。
        # x:[D]、W:[D,O]，不是把输出拼接（后者对应另一种切分方式）。
        x, w = [1, 2, 3, 4], [[1, 0], [0, 1], [2, 0], [0, 2]]
        partials = [[sum(x[i] * w[i][j] for i in indices) for j in range(2)]
                    for indices in ([0, 1], [2, 3])]
        reduced = [sum(p[j] for p in partials) for j in range(2)]
        ref = [sum(x[i] * w[i][j] for i in range(4)) for j in range(2)]
        assert reduced == ref == [7, 10] and partials[0] != ref
        ring_bytes = 2 * (2 - 1) / 2 * 2 * 4  # P=2，Q=2 个 fp32。
        return {"local_partials": partials, "allreduce_sum": reduced,
                "ring_sent_bytes_per_rank": ring_bytes,
                "64_collectives_fixed_latency_ms_10us_each": .64,
                "communication": "CPU sum simulation, not NCCL timing"}
    raise ValueError(case)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["pd", "tiered", "core", "routing", "pool", "parallel"], default="pd")
    print(json.dumps(demo(p.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
