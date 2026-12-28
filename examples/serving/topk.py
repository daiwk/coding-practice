"""按 (-score, global_id) 合并有序分片，包含去重和候选覆盖反例。

主算法 O(M+L log M) 时间、O(M) 堆空间；L 是实际弹出条数，有去重时可能
大于 K；去重另需 O(K) 已交付 ID 集合。为检测输入排序而做的 O(N) 验证
可关闭，不能算成免费。GPU 端可做
局部 top-k 和分层归并，但全局比较规则、去重及缺片语义仍须保持一致。
"""
import argparse
import heapq
import json
import math


def order(row: tuple[float, str]) -> tuple[float, str]:
    return -row[0], row[1]


def sharded_topk(shards: list[list[tuple[float, str]]], k: int,
                 *, deduplicate: bool = False, validate: bool = True) -> list[tuple[float, str]]:
    if k < 0:
        raise ValueError("k 不能为负")
    if validate:
        for shard in shards:
            if any(not math.isfinite(s) for s, _ in shard):
                raise ValueError("分数必须有限")
            if any(order(a) > order(b) for a, b in zip(shard, shard[1:])):
                raise ValueError("所有分片必须按同一规则排序")
    heap = [(order(shard[0]), s, 0) for s, shard in enumerate(shards) if shard]
    heapq.heapify(heap)
    result, seen = [], set()
    while heap and len(result) < k:
        _, s, i = heapq.heappop(heap)
        row = shards[s][i]
        if not deduplicate or row[1] not in seen:
            result.append(row)
            if deduplicate:
                seen.add(row[1])
        if i + 1 < len(shards[s]):
            heapq.heappush(heap, (order(shards[s][i + 1]), s, i + 1))
    return result


def demo() -> dict:
    shards = [[(98, "a"), (96, "b"), (93, "c")],
              [(95, "d"), (88, "e"), (84, "f")],
              [(92, "g"), (87, "h"), (83, "i")]]
    ref = sorted(sum(shards, []), key=order)[:5]
    got = sharded_topk(shards, 5)
    truncated = sharded_topk([s[:2] for s in shards], 5)
    tied = sharded_topk([[(1, "a"), (1, "c")], [], [(1, "a"), (1, "b")]], 3, deduplicate=True)
    assert got == ref and truncated != ref and [r[0] for r in got] == [98, 96, 95, 93, 92]
    assert [r[1] for r in tied] == ["a", "b", "c"]
    return {"exact_scores": [r[0] for r in got], "insufficient_upload_scores": [r[0] for r in truncated],
            "deduplicated_tie_ids": [r[1] for r in tied], "missing_shard_policy": "调用方必须显式拒绝或标记部分结果"}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(demo(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
