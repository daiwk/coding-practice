"""确定性任务图、交接与停止。并行只计算时间，不启动后台 Agent。"""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Task:
    """不可变任务：name 为唯一字符串，dependencies 为前置名元组，ms 为非负虚拟毫秒。"""
    name: str
    dependencies: tuple[str, ...]
    ms: int


def execute_dag(tasks, failed=()):
    """拓扑调度并求最早完成时间；失败节点的后继标 BLOCKED，独立分支继续。

    end(v)=duration(v)+max(end(parent))。这个最大值而非求和体现无限执行槽的
    教学假设；不含共享工具限流、排队和真实 CPU 并行。排序让相同输入可回放。
    tasks 是 Task 列表，failed 是人为指定失败名集合。返回 layers（拓扑层名列表）、
    tasks（名→state/start_ms/end_ms）、critical_ms 和 serial_ms；缺前置、重名或
    环抛 ValueError。例独立 A=4ms、B=6ms 后 merge=3ms，汇总等6而不是4+6。
    BLOCKED 节点不执行、耗时记0，不能因独立分支 DONE 就认为整体交付成功。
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
    """把 工作者名→事实键值字典 合成证据，事实值须可哈希以检测不一致。

    返回 evidence（事实键→按工作者名排序的 owner/value 列表）、排序 conflicts
    和 bool accepted。两人对 deadline 分别报 05-01/05-15 时两条都保留且拒收，
    不按最后一个覆盖；值相同仍保留两条来源，避免把一致与独立证明混为一谈。
    """
    merged = {}
    for owner, facts in sorted(workers.items()):
        for key, value in facts.items():
            merged.setdefault(key, []).append({"owner": owner, "value": value})
    conflicts = sorted(k for k, rows in merged.items() if len({r["value"] for r in rows}) > 1)
    return {"evidence": merged, "conflicts": conflicts, "accepted": not conflicts}


def accept_handoff(package, expected_version, allowed_evidence):
    """验证交接字典并返回最小续接信息，不代替业务执行或授权。

    package 含整数 version、非空 goal/operation_id 字符串、done/todo/evidence
    字符串列表和非空 constraints 字典；版本须等于 expected_version，证据须在
    allowed_evidence 中且 done/todo 不重叠，否则抛 ValueError。返回同一业务 ID、
    next（todo 的首项列表或 []）、grants=[]、needs_authorization=True，绝不继承权限。
    """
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
    """按余额、成本、修复概率、错误价值和是否重复观测，返回一个停止/继续字符串。

    四个数转成 Fraction；remaining/cost/value 须同币种，p 在 [0,1]。先查 BUDGET，
    再查 NO_PROGRESS，只有 p*value>cost 才 CONTINUE，否则 LOW_VALUE。
    例 .1*5-.2=.3>0 值得继续，但余额只有 .1 时仍必须停；非法范围抛 ValueError。
    """
    remaining, cost, p, value = map(lambda x: Fraction(str(x)),
                                     (remaining, cost, repair_probability, value))
    if remaining < 0 or cost < 0 or value < 0 or not 0 <= p <= 1:
        raise ValueError("decision_inputs")
    if cost > remaining:
        return "BUDGET"
    if repeated:
        return "NO_PROGRESS"
    return "CONTINUE" if p * value > cost else "LOW_VALUE"
