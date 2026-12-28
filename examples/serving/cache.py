"""真实页表、引用计数、写时复制和 LRU 前缀缓存（CPU 内存数据结构）。

payload 用整数代替一行 KV 向量，地址分配和生命周期是真实实现；本模块不
计算注意力。GPU 上 page table gather、尾页复制、KV append 可换成 kernel，
引用计数/缓存租约仍需由控制面与异步设备事件协调，不能直接并发照搬。
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import json


@dataclass
class Sequence:
    pages: list[int] = field(default_factory=list)
    length: int = 0


class PagePool:
    def __init__(self, blocks: int, block_size: int):
        if blocks <= 0 or block_size <= 0:
            raise ValueError("物理块数和块长必须为正")
        self.block_size = block_size
        self.data = [[None] * block_size for _ in range(blocks)]
        self.refs = [0] * blocks
        self.free = list(reversed(range(blocks)))
        self.sequences: dict[str, Sequence] = {}

    def create(self, name: str) -> None:
        if name in self.sequences:
            raise ValueError("重复序列名")
        self.sequences[name] = Sequence()

    def _allocate(self) -> int:
        page = self.free.pop()
        self.refs[page] = 1
        self.data[page] = [None] * self.block_size
        return page

    def append(self, name: str, values: list[int]) -> None:
        """先计算整个追加所需的空闲页，再修改，容量不足时操作完全不生效。

        共享尾页即使只写尚未使用的槽也先 COW：两个分支可能在同一逻辑位置
        写不同值。只复制有效/无效槽均可，但读路径只能读 length 范围内数据。
        """
        seq = self.sequences[name]
        if not values:
            return
        k = self.block_size
        tail = seq.length % k
        cow = bool(tail and self.refs[seq.pages[-1]] > 1)
        new_blocks = (seq.length + len(values) + k - 1) // k - len(seq.pages)
        if new_blocks + cow > len(self.free):
            raise MemoryError("KV 页不足；原页表、长度与内容未改变")
        if cow:
            old = seq.pages[-1]
            new = self._allocate()
            self.data[new] = self.data[old].copy()
            self.refs[old] -= 1
            seq.pages[-1] = new
        for value in values:
            if seq.length % k == 0:
                seq.pages.append(self._allocate())
            physical = seq.pages[seq.length // k]
            self.data[physical][seq.length % k] = value
            seq.length += 1

    def fork(self, source: str, target: str, length: int | None = None) -> None:
        if target in self.sequences:
            raise ValueError("目标序列已存在")
        parent = self.sequences[source]
        n = parent.length if length is None else length
        if not 0 <= n <= parent.length:
            raise ValueError("非法前缀长度")
        pages = parent.pages[:(n + self.block_size - 1) // self.block_size]
        for page in pages:
            self.refs[page] += 1
        self.sequences[target] = Sequence(pages, n)

    def read(self, name: str) -> list[int]:
        seq = self.sequences[name]
        return [self.data[seq.pages[i // self.block_size]][i % self.block_size]
                for i in range(seq.length)]

    def release(self, name: str) -> None:
        for page in self.sequences.pop(name).pages:
            self.refs[page] -= 1
            if self.refs[page] == 0:
                self.data[page] = [None] * self.block_size
                self.free.append(page)

    def check(self) -> None:
        """逐页对账比只断言剩余容量更强，可发现多释放和悬挂引用。"""
        expected = Counter(p for s in self.sequences.values() for p in s.pages)
        assert self.refs == [expected[i] for i in range(len(self.refs))]
        assert len(set(self.free)) == len(self.free)
        assert set(self.free) == {p for p, r in enumerate(self.refs) if r == 0}
        for s in self.sequences.values():
            assert len(s.pages) == (s.length + self.block_size - 1) // self.block_size


@dataclass(frozen=True)
class CacheIdentity:
    """所有影响本例 KV 的身份字段；真实引擎还要纳入多模态等实际条件。"""
    model: str
    tenant: str
    adapter: str = "base"
    position_schema: str = "absolute-v1"
    dtype: str = "fp32"


class PrefixCache:
    """只索引完整块，键包含完整祖先 token，不把相同中间片段当相同 KV。

    entry 自己持有 pool 序列引用；命中时 fork 给请求。LRU 驱逐只丢缓存
    引用，不会破坏还在 decode 的请求。本例用 tuple 精确比较，不实现哈希目录。
    """
    def __init__(self, pool: PagePool, max_entries: int):
        if max_entries <= 0:
            raise ValueError("至少保留一个缓存条目")
        self.pool, self.max_entries = pool, max_entries
        self.entries: OrderedDict[tuple, str] = OrderedDict()
        self.serial = 0

    def insert(self, identity: CacheIdentity, tokens: list[int], source: str) -> None:
        if self.pool.sequences[source].length != len(tokens):
            raise ValueError("token 数与缓存行数不匹配")
        n = len(tokens) // self.pool.block_size * self.pool.block_size
        if not n:
            return
        key = identity, tuple(tokens[:n])
        if key in self.entries:
            self.entries.move_to_end(key)
            return
        name = f"__prefix_{self.serial}"
        self.pool.fork(source, name, n)
        self.serial += 1
        self.entries[key] = name
        while len(self.entries) > self.max_entries:
            self.evict()

    def lookup(self, identity: CacheIdentity, tokens: list[int], target: str) -> int:
        # 一个长缓存条目也能提供较短的完整前缀。若只查完全相等的整条键，
        # [1,2,3,4] 遇到新请求 [1,2,9,9] 会错误漏掉 [1,2] 的命中。
        # 本参考实现线性扫描 LCP，O(entries * prompt_length)；生产可用块目录/radix tree。
        best_key, best_n = None, 0
        for key in self.entries:
            namespace, old_tokens = key
            if namespace != identity:
                continue
            common = 0
            for a, b in zip(tokens, old_tokens):
                if a != b:
                    break
                common += 1
            n = common // self.pool.block_size * self.pool.block_size
            if n > best_n:
                best_key, best_n = key, n
        if best_key is not None:
            self.pool.fork(self.entries[best_key], target, best_n)
            self.entries.move_to_end(best_key)
            return best_n
        self.pool.create(target)
        return 0

    def evict(self) -> None:
        _, name = self.entries.popitem(last=False)
        self.pool.release(name)


@dataclass
class ResumableRequest:
    """抢占不允许重采样已交付 token；本例 snapshot 模拟 CPU swap。"""
    name: str
    delivered: list[int] = field(default_factory=list)
    snapshot: list[int] | None = None

    def suspend(self, pool: PagePool) -> None:
        if self.snapshot is not None:
            raise ValueError("请求已经暂停")
        self.snapshot = pool.read(self.name)
        pool.release(self.name)

    def resume(self, pool: PagePool) -> None:
        if self.snapshot is None:
            raise ValueError("请求没有暂停")
        pool.create(self.name)
        try:
            pool.append(self.name, self.snapshot)
        except MemoryError:
            pool.release(self.name)
            raise
        self.snapshot = None


def demo(case: str) -> dict:
    if case == "pages":
        pool = PagePool(5, 2)
        pool.create("a")
        pool.append("a", [10, 11, 12])
        pool.fork("a", "b")
        pool.append("b", [99])
        assert pool.read("a") == [10, 11, 12] and pool.read("b") == [10, 11, 12, 99]
        assert pool.sequences["a"].pages[0] == pool.sequences["b"].pages[0]
        assert pool.sequences["a"].pages[-1] != pool.sequences["b"].pages[-1]
        pool.check()
        used = sum(r > 0 for r in pool.refs)
        pool.release("a")
        pool.release("b")
        pool.check()
        return {"cow_isolated": True, "physical_pages_before_release": used,
                "free_pages_after_release": len(pool.free)}
    if case == "prefix":
        pool = PagePool(8, 2)
        cache = PrefixCache(pool, 1)
        who = CacheIdentity("v1", "alice")
        pool.create("seed")
        pool.append("seed", [10, 20, 30, 40, 50])
        cache.insert(who, [1, 2, 3, 4, 5], "seed")
        hit = cache.lookup(who, [1, 2, 3, 4, 8], "hit")
        miss = cache.lookup(CacheIdentity("v1", "bob"), [1, 2, 3, 4], "miss")
        pool.release("seed")
        cache.evict()
        assert hit == 4 and miss == 0 and pool.read("hit") == [10, 20, 30, 40]
        pool.check()
        return {"reused_tokens": hit, "cross_tenant_reused_tokens": miss,
                "live_request_survives_eviction": True}
    if case == "preempt":
        pool = PagePool(2, 2)
        pool.create("r")
        pool.append("r", [10, 20, 30])
        request = ResumableRequest("r", delivered=[7, 8])
        request.suspend(pool)
        freed = len(pool.free)
        request.resume(pool)
        pool.append("r", [40])
        pool.check()
        assert request.delivered == [7, 8] and pool.read("r") == [10, 20, 30, 40]
        return {"free_pages_while_suspended": freed, "restored_kv": pool.read("r"),
                "already_delivered_tokens": request.delivered, "duplicate_tokens_sent": 0}
    raise ValueError(case)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["pages", "prefix", "preempt"], default="pages")
    print(json.dumps(demo(p.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
