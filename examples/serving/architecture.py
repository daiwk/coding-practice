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
    """不可变交接包：identity 是缓存命名空间，tokens/rows 是等长 T 元组。

    tokens 存整数 ID，rows 用每 token 一个有限 float 代替真实多层 KV 张量；
    next_position=T 是下一次追加的逻辑位置。此简化布局不表示真实 GPU 字节数。
    """
    identity: CacheIdentity
    tokens: tuple[int, ...]
    rows: tuple[float, ...]
    next_position: int

    def validate(self) -> None:
        """检查 T>0、KV 行与 ID 一一对应、位置连续且行有限；错则 ValueError，成功 None。"""
        if not self.tokens or len(self.rows) != len(self.tokens) or self.next_position != len(self.tokens):
            raise ValueError("交接必须包含匹配的 KV、token 和绝对逻辑位置")
        if any(not math.isfinite(x) for x in self.rows):
            raise ValueError("无效 KV payload")


@dataclass
class DecodePool:
    """同一 identity 的有界接收池；slots 统计 staged+active 的请求数。

    两张字典都按请求名存 KVState：staged 已占下游位但尚未确认接管，active
    才允许继续 decode。本例同步修改字典，没有网络接收线程或设备计算。
    """
    identity: CacheIdentity
    slots: int
    staged: dict[str, KVState] = field(default_factory=dict)
    active: dict[str, KVState] = field(default_factory=dict)

    def stage(self, name: str, state: KVState) -> None:
        """校验交接包并预占一个 slot，登记到 staged，返回 None。

        满池抛 BufferError；重复名或身份不匹配抛 ValueError；失败前不改字典，
        因而源端可保留原副本。此时尚未把 staged 当作可运行 active 请求。
        """
        state.validate()
        if self.slots <= 0 or len(self.staged) + len(self.active) >= self.slots:
            raise BufferError("下游无 slot，回压 prefill，不接受无界 KV 积压")
        if name in self.staged or name in self.active:
            raise ValueError("重复交接 ID")
        if state.identity != self.identity:
            raise ValueError("模型/租户/adapter/位置/dtype schema 不兼容")
        self.staged[name] = state

    def commit(self, name: str) -> None:
        """把已 staged 的包移动到 active（总 slot 数不变）；缺少名字抛 KeyError。"""
        self.active[name] = self.staged.pop(name)

    def decode_one(self, name: str, token: int, kv_row: float) -> None:
        """给活跃包追加整数 token 和标量 KV 行，长度/next_position 同增 1。

        例如 T=3 的两个元组变为长度 4；新包校验通过才替换 active 中的旧包。
        该函数不生成 token 或输出 logits，token/kv_row 由调用者提供，返回 None。
        """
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

    source 是 {请求名:KVState}，target 是 DecodePool。返回 True 时已把包
    转为 target.active 并从 source 删除；fail_before_ack=True 则撤销 staged、
    保留 source 并返回 False。身份/容量错误直接向上传播，不伪装成功。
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

    hot/cold 为从旧到新排列的 OrderedDict[str,KVState]，容量按条目而非
    字节计。不可变包可安全复用对象引用；这里的“搬运”是字典迁移，不是真 IO。
    """
    def __init__(self, hot_capacity: int, cold_capacity: int):
        """用两个正整数条目上限创建空 hot/cold 层，容量非正则 ValueError。"""
        if min(hot_capacity, cold_capacity) <= 0:
            raise ValueError("层容量必须为正")
        self.hot_capacity, self.cold_capacity = hot_capacity, cold_capacity
        self.hot: OrderedDict[str, KVState] = OrderedDict()
        self.cold: OrderedDict[str, KVState] = OrderedDict()

    def offload(self, name: str, *, fail_copy: bool = False) -> bool:
        """将 hot[name] 移至 cold，成功 True；模拟复制失败/慢层无位则 False 且不移除源。"""
        if fail_copy or (name not in self.cold and len(self.cold) >= self.cold_capacity):
            return False
        self.cold[name] = self.hot[name]
        del self.hot[name]
        return True

    def put(self, name: str, state: KVState) -> None:
        """校验包后写入 hot 的 MRU 端，并去掉 cold 中同名旧副本，返回 None。

        新条目遇 hot 满则先 offload 最旧者；cold 也满时抛 BufferError，
        不覆盖最后副本。已有 hot 名字只更新包和访问次序，不增加条目数。
        """
        state.validate()
        if name not in self.hot and len(self.hot) >= self.hot_capacity:
            oldest = next(iter(self.hot))
            if not self.offload(oldest):
                raise BufferError("慢层满，不能覆盖最后一份状态")
        self.hot[name] = state
        self.hot.move_to_end(name)
        self.cold.pop(name, None)

    def load(self, name: str) -> KVState:
        """返回包并把它提升到 hot 的 MRU 端；两层均无此名则 KeyError。

        hot 命中只更新次序；cold 命中而 hot 满时，用该 cold 槽和最旧 hot
        包交换，因此两层都满仍能提升。只做本进程状态迁移，无复制时间测量。
        """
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
    """把整数 tokens:[T] 编成 floor(T/K) 个完整块身份，K=正 block_size。

    第 i 项是 (identity,截至第 i 块末尾的全部 token 元组)，不是该块独立内容；
    如 [1,2,3,4]/K=2 得两项前缀 (1,2) 与 (1,2,3,4)。输入不变，尾块不索引。
    """
    if block_size <= 0:
        raise ValueError("块长必须为正")
    # 每个完整块以全部祖先身份命名，改写任一 token 后后面的旧块均不匹配。
    return [(identity, tuple(tokens[:end])) for end in range(block_size, len(tokens) + 1, block_size)]


def contiguous_lookup(keys: list[tuple], locations: list[set[tuple]]) -> tuple[int, list[int]]:
    """按位置集合优先级查找，遇首个在所有层都缺失的块就停止。

    keys 是有序块身份列表 [N]；locations:[L 个 set] 按本地/peer/主机等
    优先级存实际可达身份。返回 (h,sources)，h 为连续命中的块数，sources
    长 h、每项是命中层下标；不是 token 数。空目录返回 (0,[])，不改目录。
    """
    sources = []
    for key in keys:
        where = next((i for i, blocks in enumerate(locations) if key in blocks), None)
        if where is None:
            break
        sources.append(where)
    return len(sources), sources


@dataclass(frozen=True)
class APPCandidate:
    """APP 私有尾块的观测输入，不含 payload：session/position 标记所属块。

    is_private_tail 表示有资格参选，invalidated 标记提示改写后失效；
    revisit_cost 是非负回访代价 W（各候选同单位），retention 是保留概率
    q∈[0,1]，observations=N 为非负历史请求计数。它们不是毫秒实测结果。
    """
    session: str
    position: int
    is_private_tail: bool
    invalidated: bool
    revisit_cost: float
    retention: float
    observations: int

    @property
    def score(self) -> float:
        """返回 W/max(q,1/(N+1)) 标量，越大越先淘汰；下界防新会话 q=0 时除零。"""
        if self.observations < 0 or self.revisit_cost < 0 or not 0 <= self.retention <= 1:
            raise ValueError("APP 观测或概率无效")
        return self.revisit_cost / max(self.retention, 1 / (self.observations + 1))


def app_victim(candidates: list[APPCandidate]) -> APPCandidate:
    """APP 私有尾块子问题：优先失效尾块，其次最大 W/max(q,1/(N+1))。

    上游应从相邻提示的 LCP 估计 8 段保留率；这里显式输入已估计的 q，未
    复现论文完整在线预测器，也不实现共享块与私有块之间的完整竞争策略。

    输入任意长度候选列表，返回其中一个原 APPCandidate，不删除块。
    先过滤非私有尾块，再按失效标记、分数排序；同分以会话/位置确定顺序。
    无合格候选抛 ValueError。
    """
    eligible = [c for c in candidates if c.is_private_tail]
    if not eligible:
        raise ValueError("没有可淘汰的私有尾块")
    return max(eligible, key=lambda c: (c.invalidated, c.score, c.session, c.position))


@dataclass
class Worker:
    """路由候选：name 唯一，queue_ms 为已排工作毫秒，prefill_tokens_per_s 为速率。

    cached 是实际可读的完整前缀身份集合；route 会增加获选 worker 的
    queue_ms，但不会自动补写 cached，也不建模 decode 资源压力。
    """
    name: str
    queue_ms: float
    prefill_tokens_per_s: float
    cached: set[tuple]


def route(workers: list[Worker], identity: CacheIdentity, tokens: list[int],
          block_size: int) -> tuple[str, dict[str, float]]:
    """用预计完成时间路由，并立即预记本次剩余 prefill 工作以免热点羊群。

    workers 为非空且名字唯一的 Worker 列表；identity/tokens:[T]/正块长
    定义本次提示。返回 (worker_name,{各名字:预计毫秒})，时间为原 queue_ms
    加未命中 token/速率；如 8000/100000 token/s=80 ms，不是 0.08 ms。
    获选者 queue_ms 增加此次剩余工作，其他对象不变；非法容量/速率报错。
    """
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
    """非负字节/正 bytes/s×1000+固定 ms，返回传输预算标量；不执行网络 IO。

    例如 1 GiB/(50 GB/s)=21.47483648 ms；GiB 用 2**30，GB 用 10**9，
    两者不可混同。负大小/固定耗时或非正带宽抛 ValueError。
    """
    if size_bytes < 0 or bandwidth_bytes_per_s <= 0 or fixed_ms < 0:
        raise ValueError("字节/带宽/固定开销不合法")
    return size_bytes / bandwidth_bytes_per_s * 1000 + fixed_ms


def demo(case: str) -> dict:
    """用固定小状态运行 pd/tiered/core/routing/pool/parallel 中一种验证。

    pd/tiered 用 tokens=(1,2,3)、三行标量 KV 检查失败保源/满池回压；
    core/pool 用 8 块目录检查首缺口；routing 给 8000-token 请求比较 A/B；
    parallel 用 x:[4]、W:[4,2] 比较两片部分和与完整乘法。
    返回字典：含状态布尔值/计数/名字，成本字段显式以 synthetic_*_ms
    标记；parallel 的 local_partials:[2,2]、allreduce_sum:[2] 是数值列表。
    pd 的 decode_next_position=4、backpressure=True；tiered 的 hot/cold
    是各一项的名字列表。core 返回 local/union_contiguous_blocks=2/7 和
    APP_private_tail_victim；routing 给 chosen 及各worker的预计TTFT字典；
    pool 对比 indexed_blocks=8 与 verified_blocks_after_eviction=2。
    只修改局部对象、执行断言，无通信或打印；未知 case 抛 ValueError。
    """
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
    """解析 --case（默认 pd），把该架构状态/预算实验的字典打印为 JSON，返回 None。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["pd", "tiered", "core", "routing", "pool", "parallel"], default="pd")
    print(json.dumps(demo(p.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
