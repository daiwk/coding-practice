"""确定性任务图、交接与停止。并行只计算时间，不启动后台 Agent。"""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Task:
    name: str
    dependencies: tuple[str, ...]
    ms: int


def execute_dag(tasks, failed=()):
    """拓扑调度并求最早完成时间；失败节点的后继标 BLOCKED，独立分支继续。

    end(v)=duration(v)+max(end(parent))。这个最大值而非求和体现无限执行槽的
    教学假设；不含共享工具限流、排队和真实 CPU 并行。排序让相同输入可回放。
    """
    table = {t.name: t for t in tasks}
    if len(table) != len(tasks):
        raise ValueError("duplicate_task")
    if any(type(t.ms) is not int or t.ms < 0 or not set(t.dependencies) <= table.keys() for t in tasks):
        raise ValueError("dependency_or_duration")
    if not set(failed) <= table.keys():
        raise ValueError("unknown_failure")
    pending, result, layers = set(table), {}, []
    while pending:
        ready = sorted(n for n in pending if set(table[n].dependencies) <= result.keys())
        if not ready:
            raise ValueError("cycle")
        layers.append(ready)
        for name in ready:
            task = table[name]
            start = max((result[p]["end_ms"] for p in task.dependencies), default=0)
            blocked = any(result[p]["state"] != "DONE" for p in task.dependencies)
            state = "BLOCKED" if blocked else "FAILED" if name in failed else "DONE"
            result[name] = {"state": state, "start_ms": start,
                            "end_ms": start + (0 if blocked else task.ms)}
            pending.remove(name)
    return {"layers": layers, "tasks": result,
            "critical_ms": max((r["end_ms"] for r in result.values()), default=0),
            "serial_ms": sum(t.ms for t in tasks)}


def merge_evidence(workers):
    """不同来源可以并集；同一事实的冲突保留所有候选，不能按最后一个覆盖。"""
    merged = {}
    for owner, facts in sorted(workers.items()):
        for key, value in facts.items():
            merged.setdefault(key, []).append({"owner": owner, "value": value})
    conflicts = sorted(k for k, rows in merged.items() if len({r["value"] for r in rows}) > 1)
    return {"evidence": merged, "conflicts": conflicts, "accepted": not conflicts}


def accept_handoff(package, expected_version, allowed_evidence):
    """版本、业务身份、待办和证据都必填；权限由接收宿主另授，不从包里继承。"""
    fields = {"version", "goal", "operation_id", "done", "todo", "constraints", "evidence"}
    if type(package) is not dict or set(package) != fields:
        raise ValueError("handoff_fields")
    if type(package["version"]) is not int or package["version"] != expected_version:
        raise ValueError("stale_handoff")
    if any(type(package[k]) is not str or not package[k] for k in ("goal", "operation_id")):
        raise ValueError("handoff_identity")
    if any(type(package[k]) is not list or any(type(x) is not str or not x for x in package[k])
           for k in ("done", "todo", "evidence")):
        raise ValueError("handoff_lists")
    if type(package["constraints"]) is not dict or not package["constraints"]:
        raise ValueError("handoff_constraints")
    if not set(package["evidence"]) <= set(allowed_evidence):
        raise ValueError("unread_evidence")
    if set(package["done"]) & set(package["todo"]):
        raise ValueError("ambiguous_progress")
    return {"operation_id": package["operation_id"], "next": package["todo"][:1],
            "grants": [], "needs_authorization": True}


def next_action(*, remaining, cost, repair_probability, value, repeated):
    """成本和值都用同一教学货币；硬上限和重复观测优先于软收益。"""
    remaining, cost, p, value = map(lambda x: Fraction(str(x)),
                                     (remaining, cost, repair_probability, value))
    if remaining < 0 or cost < 0 or value < 0 or not 0 <= p <= 1:
        raise ValueError("decision_inputs")
    if cost > remaining:
        return "BUDGET"
    if repeated:
        return "NO_PROGRESS"
    return "CONTINUE" if p * value > cost else "LOW_VALUE"
