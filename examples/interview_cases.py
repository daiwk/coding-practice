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
    """按正例分数高于负例的配对比例计算AUC，分数相同计半胜。

    rows是可迭代的(score,label)二元组，score有限、label只能0/1；
    分数越大越倾向正例。返回[0,1]的float；没有正例或负例（含空输入）
    返回None。先排序不改原列表，时间O(N log N)，不构造正负配对矩阵。
    例如正例分数[1,2]、负例[1,0]共有4对，计3.5胜，AUC=.875。
    """
    positive = negative = credit = 0
    for score, same_score in groupby(sorted(rows), key=lambda item: item[0]):
        labels = [label for _, label in same_score]
        if not math.isfinite(score) or any(y not in (0, 1) for y in labels):
            raise ValueError('要求有限分数和二元标签')
        p = sum(labels)
        n = len(labels) - p
        # negative仅含严格低于当前分数的负例；本组p个正例都胜过它们。
        # 本组另有p*n个同分正负配对，各计半胜；若先更新negative会误计全胜。
        credit += p * (negative + n / 2)
        positive += p
        negative += n
    # 没有正负配对不应伪造 AUC=0 或 1。
    return credit / (positive * negative) if positive and negative else None


def token_loss(rows, labels):
    """对已完成next-token对齐的logits逐行算负对数似然，再平均有效目标。

    rows为N行实数logit列表，第i行长度V_i是词表宽度；labels为长度N的
    整数目标列表，有效ID在[0,V_i)，-100跳过且不检查该行logit。
    返回float均值，全部忽略或无行则None；不在这里移动标签、不修改输入。
    例如[999,999]目标1的loss为log(2)，[1000,-1000]目标1仍可稳定算出2000。
    """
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
    """用Python嵌套列表计算缓存后新查询的单头因果注意力，不做位置编码。

    queries布局[L,Dk]，keys布局[H+L,Dk]，values布局[H+L,Dv]，
    各行是数值列表；Dk/Dv>0、H>=0，键和值行数一致，Q/K须已使用一致位置。
    返回新列表[L,Dv]，第i行只能看键0..H+i；queries为空时输出[]，但缓存
    仍须非空。不是张量，无batch/head广播；维度不齐或非法缓存抛ValueError。
    例如全部logit相等、V=[2,4,9]，完整前向输出[2,3,5]的单列列表。
    """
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
        # weights有end项，每个输出通道col都对同样的end个值加权。
        # 先累加未归一化权重、最后除mass，等价于softmax后乘V，输出一行[Dv]。
        output.append([math.fsum(w * value[col] for w, value in zip(weights, values[:end])) / mass
                       for col in range(len(values[0]))])
    return output


def batches(lengths, maximum_items, token_budget):
    """保留顺序，把整数长度列表切成满足右填充预算的连续批次。

    lengths须是可重复遍历的整数序列，每项在1..token_budget；maximum_items是每批最大
    项数，token_budget是每批padding后的token槽数，二者应为正整数。返回二维列表，
    每个子列表仍是长度值而非样本ID；空输入返回[]，不修改lengths。
    例如[2,3,5,1]、最多3项/9槽得到[[2,3],[5],[1]]，不是按原长度之和收费。
    非法长度整体抛ValueError，不会先交付部分批次；这不是在线连续调度器。
    """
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
    """在临时内存SQLite中计算完整7天观测用户的支付转化率，不按订单行计分母。

    assigned为(uid,arm,分流秒数)序列，orders为(uid,oid,订单秒数,paid)序列，
    paid=1才算支付；cut是观测截止的同一时间坐标秒数。每用户用最早分流时间，
    仅纳入start+604800<=cut的成熟用户；窗口为[start,start+604800)。
    返回按arm升序的[(arm,用户数int,转化率float)]，无成熟组则[]。
    同用户跨arm抛ValueError，重复订单不重复计成功、零支付者仍计分母。
    只创建内存数据库，不落盘、不改输入；查询和SQL参数错误原样抛出。
    with负责事务提交/回滚，不显式关闭连接；连接随对象生命周期释放。
    """
    with sqlite3.connect(':memory:') as db:
        db.executescript('CREATE TABLE assigned(uid,arm,ts); CREATE TABLE orders(uid,oid,ts,paid); '
                         'CREATE INDEX orders_user_time ON orders(uid,ts);')
        db.executemany('INSERT INTO assigned VALUES(?,?,?)', assigned)
        db.executemany('INSERT INTO orders VALUES(?,?,?,?)', orders)
        if db.execute('SELECT uid FROM assigned GROUP BY uid HAVING COUNT(DISTINCT arm)>1').fetchone():
            raise ValueError('分流冲突，不可用去重掩盖')
        # EXISTS 天然不受重复订单行影响；闭开窗口防止第七天整被重复归因。
        # cohort先按用户/组去重并过滤未满7天者；outcomes为每个用户产一个0/1。
        # 最后COUNT数用户、AVG对0/1取均值；不是INNER JOIN订单后再平均付款行。
        return db.execute('''WITH cohort AS (
            SELECT uid,arm,MIN(ts) AS start FROM assigned GROUP BY uid,arm
            HAVING MIN(ts)+604800<=:cut
        ), outcomes AS (
            SELECT c.arm, EXISTS(SELECT 1 FROM orders o WHERE o.uid=c.uid AND o.paid=1
                AND o.ts>=c.start AND o.ts<c.start+604800) AS y FROM cohort c
        ) SELECT arm,COUNT(*),AVG(1.0*y) FROM outcomes GROUP BY arm ORDER BY arm''', {'cut': cut}).fetchall()


def nucleus(probabilities, threshold):
    """按累计质量筛选nucleus，返回概率降序的[(原token下标,重归一化概率)]。

    probabilities为长度V的非负有限概率序列且总和约为1；threshold在(0,1]。
    平局按token下标升序，只保留正概率项，跨过阈值的当前项也必须留下。
    与模型采样模块返回词表原序的稠密列表不同，这里返回支持集的稀疏排序列表；
    例如[.5,.3,.2]、.7返回[(0,.625),(1,.375)]。不改输入、不实际抽样。
    """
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
    """按无限执行槽的依赖图求关键路径工期；不是有限worker的任务调度。

    times长度N，第i项为节点i的有限非负工期，单位由调用者统一（示例为秒）；
    edges是(parent,child)整数下标对，表示parent完成后child才能开始。
    返回数值总工期，空图0，有环则None；非法时间/越界节点抛ValueError。
    例如时长[2,5,3]，0和1都指向2，则2在第5秒开始、总工期8，而非2+5+3。
    不启动任务、不sleep；只建立本地邻接表、入度及最早开始时间数组。
    """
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
            # starts[child]保存已完成前驱的最晚结束时刻；入度归0才可真正就绪。
            starts[child] = max(starts[child], end)
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    return finish if processed == len(times) else None


def check(case):
    """运行一个固定手写题算例及边界断言，返回结果字典而不打印或写盘。

    case为auc/tokens/attention/batch/sql/sampling/dag之一；输入均在各分支
    内显式构造。返回case字符串、result、assertions='passed'和scope字符串。
    result依次可为AUC/loss标量、[L,Dv]列表、分批列表、SQL分组元组列表、
    采样支持集元组列表或DAG工期标量；未知case抛ValueError，错误实现触发断言。
    """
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
    # 仅直接作为模块执行时读取--case并打印check返回的JSON；导入不会跑题目。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=['auc', 'tokens', 'attention', 'batch', 'sql', 'sampling', 'dag'])
    print(json.dumps(check(parser.parse_args().case), ensure_ascii=False, indent=2))
