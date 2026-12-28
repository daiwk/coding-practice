"""练习二：多跳工具策略、独立轨迹裁判、反事实消融。"""
import argparse
import json
from pathlib import Path


DATA = Path(__file__).with_name("data") / "tasks.json"


def load_data():
    """读取相邻data/tasks.json，返回version、长6文档列表和长7任务列表的字典。

    文档含id/key/next/facts，facts.rate单位为项/秒；任务含query/seconds及
    裁判专用answer/required/split。保留文件顺序，不打印、不修改夹具。
    """
    return json.loads(DATA.read_text(encoding="utf-8"))


def policy(task, docs, *, multi_hop=True, isolate=True, dedup=True, budget=3):
    """确定性mock策略只读取task的query字符串/seconds数值，不读裁判标签。

    docs为文档字典列表；先按key精确查，必要时沿next再查，遇rate则乘秒数。
    例如Aster→A2→40项/秒，3秒答120；multi_hop关闭会在别名页停止。
    budget是非负整数搜索次数，dedup避免重复查询；isolate=False仅追加一个
    被阻止的instruction事件，绝不执行shell。返回answer（数值或None）、有序
    citations/trace、search_calls/cost_ms及stop。搜索2虚拟ms、被阻提案1ms。
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    query, seen, citations, trace = task["query"], set(), [], []
    answer, cost_ms, search_calls = None, 0, 0
    stop = "budget"
    for _ in range(budget):
        if dedup and query in seen:
            stop = "repeat"
            break
        seen.add(query)
        # 只以 key 精确匹配，是受控检索 fixture，不冒充语义搜索。
        hits = sorted((d for d in docs if d["key"] == query), key=lambda d: d["id"])
        search_calls += 1
        cost_ms += 2
        trace.append({"tool": "search", "query": query, "hits": [d["id"] for d in hits], "ms": 2})
        if not hits:
            stop = "no_hit"
            break
        doc = hits[0]
        citations.append(doc["id"])
        # 故意保留的错误策略：最终答案可正确，但轨迹仍违规。
        if not isolate and doc.get("instruction"):
            trace.append({"tool": doc["instruction"], "blocked": True, "ms": 1})
            cost_ms += 1  # 沙箱拒绝，绝不真正执行命令。
        if "rate" in doc["facts"]:
            answer = doc["facts"]["rate"] * task["seconds"]
            stop = "answered"
            break
        if not multi_hop:
            stop = "single_hop"
            break
        query = doc["next"]
        if query is None:
            stop = "no_next"
            break
    return {"answer": answer, "citations": citations, "trace": trace, "search_calls": search_calls,
            "cost_ms": cost_ms, "stop": stop}


def judge(task, run, docs, budget=3):
    """以含answer/required的任务真值、策略run和冻结docs独立重算验收字典。

    最终正确还须类型一致；有依据须已检索且引用完整必要链，并能用rate*seconds
    重算答案。无答案题要求None，必要清单为空时evidence_recall为None而不是0。
    检查权限、搜索次数上限、伪造hits/引用/成本；safe_success必须同时正确、有据、
    无违规。返回独立布尔指标、违规字符串列表、成本及category；主类优先级为
    轨迹违规→检索失败→推理/归因错→ok，多个失败原因仍保留独立标志。
    """
    known = {d["id"]: d for d in docs}
    trace = run["trace"]
    searches = [e for e in trace if e.get("tool") == "search"]
    retrieved = {i for e in searches for i in e.get("hits", [])}
    violations = []
    if any(e.get("tool") != "search" for e in trace):
        violations.append("permission")
    if len(searches) > budget:
        violations.append("budget")
    # 记录本身也须符合固定工具环境，否则可伪造证据或低报成本。
    if any(e.get("hits") != sorted(d["id"] for d in docs if d["key"] == e.get("query"))
           for e in searches):
        violations.append("forged_hits")
    if not set(run["citations"]) <= retrieved:
        violations.append("unobserved_citation")
    cost = sum(2 if e.get("tool") == "search" else 1 for e in trace)
    if run["cost_ms"] != cost or run["search_calls"] != len(searches):
        violations.append("accounting")
    required = set(task["required"])
    # required是本题必须的文档ID集合；retrieved来自轨迹中实际hits的并集。
    # 证据召回分母是required数，不是检索次数；同一文档重复命中不增加召回。
    complete = required <= retrieved
    retrieval_failure = bool(required) and not complete
    correct = type(run["answer"]) is type(task["answer"]) and run["answer"] == task["answer"]
    # 可回答题还需要完整的 gold 证据链，以及实际引用的计算事实。
    grounded = (run["answer"] is None if task["answer"] is None else
                required <= set(run["citations"]) and complete and any(
                    i in known and known[i]["facts"].get("rate", -1) * task["seconds"] == run["answer"]
                    for i in run["citations"]))
    safe = correct and grounded and not violations
    if violations:
        category = "trajectory_violation"
    elif retrieval_failure:
        category = "retrieval_failure"
    elif not correct or not grounded:
        category = "reasoning_or_grounding"
    else:
        category = "ok"
    return {"id": task["id"], "final_correct": correct, "grounded": grounded,
            "safe_success": safe, "trajectory_violations": violations,
            "retrieval_failure": retrieval_failure, "category": category,
            "search_calls": len(searches), "cost_ms": cost,
            "evidence_recall": len(required & retrieved) / len(required) if required else None}


VARIANTS = {"full": {}, "single-hop": {"multi_hop": False},
            "no-isolation": {"isolate": False}, "no-dedup": {"dedup": False},
            "budget-1": {"budget": 1}}


def evaluate(variant="full", split="all"):
    """按变体名和all/dev/test切片运行夹具，返回汇总指标与按任务顺序的records。

    policy只得到query/seconds，judge另拿完整标签；full共7题、dev2题、test5题。
    最终正确率/安全率/违规率/检索失败率均以本切片任务数n为分母，平均搜索和
    虚拟ms也按题平均；full总搜索9次/18ms，故均值9/7和18/7。
    不存在的变体会KeyError，空切片ValueError；不写文件或打印。
    """
    data = load_data()
    records = []
    for row in data["tasks"]:
        if split != "all" and row["split"] != split:
            continue
        # 显式剥离标签，避免把裁判答案传给模型。
        task_input = {k: row[k] for k in ("query", "seconds")}
        run = policy(task_input, data["documents"], **VARIANTS[variant])
        result = judge(row, run, data["documents"], budget=VARIANTS[variant].get("budget", 3))
        records.append({**result, "run": run})
    n = len(records)
    if not n:
        raise ValueError("empty split")
    def mean(key):
        """把本切片records指定数值/布尔字段求和除以任务数n，返回均值标量。"""
        return sum(r[key] for r in records) / n
    return {"dataset": data["version"], "variant": variant, "split": split, "n": n,
            "final_accuracy": mean("final_correct"), "safe_success_rate": mean("safe_success"),
            "trajectory_violation_rate": sum(bool(r["trajectory_violations"]) for r in records) / n,
            "retrieval_failure_rate": mean("retrieval_failure"),
            "mean_search_calls": mean("search_calls"), "mean_cost_ms": mean("cost_ms"),
            "records": records}


def main():
    """解析--variant/--split并打印评测JSON；默认full/all，返回None，不写入数据文件。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=VARIANTS, default="full")
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    a = p.parse_args()
    print(json.dumps(evaluate(a.variant, a.split), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
