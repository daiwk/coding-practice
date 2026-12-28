"""社招页七道手写题的标准库验收，不导入或执行原网页代码。

这里检验命题给出的边界和数字；知识解释、岗位判断仍回到原文。
从仓库根运行 python -m examples.interview_cases --case sql。
"""
import argparse
from collections import deque
from itertools import groupby
import json
import math
import sqlite3


def auc(rows):
    """升序扫描同分组：低分负例算一胜，同分负例只算半胜。"""
    positive = negative = credit = 0
    for score, same_score in groupby(sorted(rows), key=lambda item: item[0]):
        labels = [label for _, label in same_score]
        if not math.isfinite(score) or any(y not in (0, 1) for y in labels):
            raise ValueError('要求有限分数和二元标签')
        p = sum(labels)
        n = len(labels) - p
        credit += p * (negative + n / 2)
        positive += p
        negative += n
    # 没有正负配对不应伪造 AUC=0 或 1。
    return credit / (positive * negative) if positive and negative else None


def token_loss(rows, labels):
    """输入已完成 next-token 对齐；分母只计有效目标，先减最大值防溢出。"""
    if len(rows) != len(labels):
        raise ValueError('行数与标签数不一致')
    losses = []
    for row, label in zip(rows, labels):
        if label == -100:
            continue
        if not 0 <= label < len(row) or not all(math.isfinite(x) for x in row):
            raise ValueError('非法目标或 logit')
        maximum = max(row)
        # 不先 softmax 再 log，极小概率不会先下溢成 0。
        losses.append(maximum - row[label] + math.log(math.fsum(math.exp(x - maximum) for x in row)))
    return math.fsum(losses) / len(losses) if losses else None


def attend(queries, keys, values):
    """单头、无位置编码的因果参考；Q/K 须已使用一致的绝对位置。"""
    history = len(keys) - len(queries)
    if history < 0 or len(keys) != len(values) or not keys or not values[0]:
        raise ValueError('非法缓存')
    dim = len(keys[0])
    if not dim or any(len(x) != dim for x in [*queries, *keys]) or any(len(x) != len(values[0]) for x in values):
        raise ValueError('维度不一致')
    output = []
    for index, query in enumerate(queries):
        # 新段第 i 个 token 的绝对位置是 H+i，不能从左上角画三角。
        end = history + index + 1
        logits = [math.fsum(a * b for a, b in zip(query, key)) / math.sqrt(dim) for key in keys[:end]]
        peak = max(logits)
        weights = [math.exp(x - peak) for x in logits]
        mass = math.fsum(weights)
        output.append([math.fsum(w * value[col] for w, value in zip(weights, values[:end])) / mass
                       for col in range(len(values[0]))])
    return output


def batches(lengths, maximum_items, token_budget):
    """保序离线右填充分批，不是线上连续批处理；发现非法输入整体拒绝。"""
    if min(maximum_items, token_budget) <= 0 or any(not 0 < n <= token_budget for n in lengths):
        raise ValueError('非法批预算或长度')
    result, current, longest = [], [], 0
    for length in lengths:
        # 收费是批大小×最长长度，而不是原始长度之和。
        if current and (len(current) == maximum_items or (len(current) + 1) * max(longest, length) > token_budget):
            result.append(current)
            current, longest = [], 0
        current.append(length)
        longest = max(longest, length)
    return result + ([current] if current else [])


def conversion(assigned, orders, cut):
    """真实 SQLite：先检验跨组，再把订单压成用户级 0/1，保留零支付者。"""
    with sqlite3.connect(':memory:') as db:
        db.executescript('CREATE TABLE assigned(uid,arm,ts); CREATE TABLE orders(uid,oid,ts,paid); '
                         'CREATE INDEX orders_user_time ON orders(uid,ts);')
        db.executemany('INSERT INTO assigned VALUES(?,?,?)', assigned)
        db.executemany('INSERT INTO orders VALUES(?,?,?,?)', orders)
        if db.execute('SELECT uid FROM assigned GROUP BY uid HAVING COUNT(DISTINCT arm)>1').fetchone():
            raise ValueError('分流冲突，不可用去重掩盖')
        # EXISTS 天然不受重复订单行影响；闭开窗口防止第七天整被重复归因。
        return db.execute('''WITH cohort AS (
            SELECT uid,arm,MIN(ts) AS start FROM assigned GROUP BY uid,arm
            HAVING MIN(ts)+604800<=:cut
        ), outcomes AS (
            SELECT c.arm, EXISTS(SELECT 1 FROM orders o WHERE o.uid=c.uid AND o.paid=1
                AND o.ts>=c.start AND o.ts<c.start+604800) AS y FROM cohort c
        ) SELECT arm,COUNT(*),AVG(1.0*y) FROM outcomes GROUP BY arm ORDER BY arm''', {'cut': cut}).fetchall()


def nucleus(probabilities, threshold):
    """稳定同分次序；保留跨过阈值的一项；p=1 不可提前丢弃正概率项。"""
    if not 0 < threshold <= 1 or any(not math.isfinite(x) or x < 0 for x in probabilities) or not math.isclose(math.fsum(probabilities), 1):
        raise ValueError('非法概率分布或阈值')
    kept = []
    for index in sorted(range(len(probabilities)), key=lambda i: (-probabilities[i], i)):
        if probabilities[index] == 0:
            break
        kept.append(index)
        if threshold < 1 and math.fsum(probabilities[i] for i in kept) >= threshold:
            break
    mass = math.fsum(probabilities[i] for i in kept)
    return [(i, probabilities[i] / mass) for i in kept]


def makespan(times, edges):
    """无限执行槽的关键路径；前驱完成取 max 而非累加，环返回 None。"""
    if any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError('非法工期')
    successors = [[] for _ in times]
    indegree, starts = [0] * len(times), [0] * len(times)
    for parent, child in edges:
        if not (0 <= parent < len(times) and 0 <= child < len(times)):
            raise ValueError('非法节点')
        successors[parent].append(child)
        indegree[child] += 1
    ready = deque(i for i, degree in enumerate(indegree) if degree == 0)
    processed = finish = 0
    while ready:
        parent = ready.popleft()
        processed += 1
        end = starts[parent] + times[parent]
        finish = max(finish, end)
        for child in successors[parent]:
            starts[child] = max(starts[child], end)
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    return finish if processed == len(times) else None


def check(case):
    """题设数字和边界共同作断言，输出不是仅打印一个手设答案。"""
    if case == 'auc':
        result = auc([(1, 1), (2, 1), (1, 0), (0, 0)])
        assert result == .875 and auc([(1, 1), (1, 0)]) == .5 and auc([]) is None
    elif case == 'tokens':
        result = token_loss([[999, 999], [0, 1]], [1, -100])
        assert math.isclose(result, math.log(2)) and token_loss([[1000, -1000]], [1]) == 2000
        assert token_loss([[1]], [-100]) is None
    elif case == 'attention':
        keys, values = [[0], [0], [0]], [[2], [4], [9]]
        result = attend(keys, keys, values)
        assert result == [[2], [3], [5]]
        assert attend(keys[1:], keys, values) == result[1:] and attend(keys[-1:], keys, values) == [[5]]
    elif case == 'batch':
        result = batches([2, 3, 5, 1], 3, 9)
        assert result == [[2, 3], [5], [1]] and batches([4, 4, 4], 2, 8) == [[4, 4], [4]]
        assert batches([], 2, 8) == []
    elif case == 'sql':
        cohort = [('a', 'A', 0), ('a', 'A', 1), ('b', 'A', 0), ('c', 'A', 0), ('d', 'A', 1)]
        orders = [('a', 'one', 10, 1), ('a', 'two', 11, 1), ('c', 'late', 604800, 1)]
        result = conversion(cohort, orders, 604800)
        assert result == [('A', 3, 1 / 3)] and conversion(cohort, orders * 2, 604800) == result
    elif case == 'sampling':
        result = nucleus([.5, .3, .2], .7)
        assert [i for i, _ in result] == [0, 1] and all(math.isclose(x, y) for (_, x), y in zip(result, [.625, .375]))
        assert nucleus([.5, .5], .5) == [(0, 1)] and len(nucleus([0, .5, .5], 1)) == 2
    elif case == 'dag':
        result = makespan([2, 5, 3], [(0, 2), (1, 2)])
        assert result == 8 and makespan([1], [(0, 0)]) is None and makespan([], []) == 0
    else:
        raise ValueError(case)
    return {'case': case, 'result': result, 'assertions': 'passed', 'scope': '社招页手写题；非生产性能'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=['auc', 'tokens', 'attention', 'batch', 'sql', 'sampling', 'dag'])
    print(json.dumps(check(parser.parse_args().case), ensure_ascii=False, indent=2))
