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
    """把 (分数,全局ID) 转为 (-分数,ID) 排序键：高分在先，同分按字符串ID升序。"""
    return -row[0], row[1]


def sharded_topk(shards: list[list[tuple[float, str]]], k: int,
                 *, deduplicate: bool = False, validate: bool = True) -> list[tuple[float, str]]:
    """从 M 个已按 order 排序的可变长分片中，合并最多 k 条 (score,id) 元组。

    shards:[M,可变 Ns]，score 是有限实数，id 为可比较的全局字符串；k≥0。
    validate=True 先线性检查排序/分数，否则调用者保证；不满足抛 ValueError。
    deduplicate=True 按ID只保留首次弹出（也就是最高分）条目，重复项不占k，
    继续拉取后继。返回列表长度≤k，分片耗尽可能不足；不修改输入/补找缺分片。
    """
    if k < 0:
        raise ValueError("k 不能为负")
    if validate:
        for shard in shards:
            if any(not math.isfinite(s) for s, _ in shard):
                raise ValueError("分数必须有限")
            if any(order(a) > order(b) for a, b in zip(shard, shard[1:])):
                raise ValueError("所有分片必须按同一规则排序")
    # 堆只存各片当前头：(全局排序键,分片下标,片内游标)。弹出哪片就只补那片，
    # 避免把所有候选再排一遍；s/i 也保证分数和ID完全相同时比较仍确定。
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
    """用内置3×3候选对照完整排序，展示每片少传候选无法精确合并的反例。

    返回 exact_scores:[5]=[98,96,95,93,92]、截断后的5分数（漏93）、
    deduplicated_tie_ids:[3]=[a,b,c] 及缺片策略文字。执行断言、不打印；
    分数固定且含额外并列/重复ID样本，无随机数或网络检索。
    """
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
    """无业务 CLI 参数，打印完整/截断/去重三种合并结果的 JSON，返回 None。"""
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(demo(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
