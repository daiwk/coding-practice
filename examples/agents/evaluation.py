"""独立验收与成本口径；离线 fixture 不能推断线上模型质量或产品因果收益。"""

import importlib.util
from math import comb
from pathlib import Path


def old_evaluator():
    """只读复用旧多跳策略和裁判，不复制脚本、不改带连字符的旧目录。

    固定到仓库内 evaluate.py，而不是执行从网络取得的内容。延迟加载，导入本
    模块时不读取数据；整合者保留旧目录时可直接复用，移动它则需调整此适配点。
    """
    path = Path(__file__).resolve().parents[2] / "interview/agents/evaluate.py"
    spec = importlib.util.spec_from_file_location("_agents_old_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ablation_report():
    module = old_evaluator()
    return {variant: {k: v for k, v in module.evaluate(variant).items() if k != "records"}
            for variant in ("full", "single-hop", "no-isolation")}


def checklist_reward(correct, checklist, final_facts, compressions):
    """Cirrus 讲义终态门控的机制切片，不做题目生成、SFT 或 RL。

    每次压缩输入为 (当时可得到的事实, 保留的事实)，损失统一除以完整清单大小。
    不能把未来新证据倒扣到上次压缩；答错时证据辅助项无权抬高终态奖励。
    """
    checklist = set(checklist)
    if type(correct) is not bool or not checklist or not set(final_facts) <= checklist:
        raise ValueError("checklist_inputs")
    losses = []
    for available, retained in compressions:
        available, retained = set(available), set(retained)
        if not retained <= available <= checklist:
            raise ValueError("future_evidence")
        losses.append(len(available - retained) / len(checklist))
    missing = len(checklist - set(final_facts)) / len(checklist)
    loss = sum(losses) / len(losses) if losses else 0
    return {"missing": missing, "compression_loss": loss,
            "reward": int(correct) * (1 - .2 * missing - .1 * loss)}


def repeat_metrics(matrix, k):
    """按任务行先算无放回估计，再宏平均；不把平均成功率直接取 k 次方。

    至少一次 = 1-C(n-c,k)/C(n,k)，全部成功 = C(c,k)/C(n,k)。组合数不是
    概率独立性的假设；要推广到未来运行，仍需独立重置和代表性采样。
    """
    if not matrix or type(k) is not int or k < 1:
        raise ValueError("repeat_inputs")
    rows = []
    for row in matrix:
        if len(row) < k or any(type(v) is not int or v not in (0, 1) for v in row):
            raise ValueError("binary_trials_at_least_k")
        n, c = len(row), sum(row)
        rows.append({"at_least_one": 1 - comb(n - c, k) / comb(n, k),
                     "all_success": comb(c, k) / comb(n, k), "single": c / n})
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}


def trace_summary(spans):
    """跨度用 ms；父 span 包含子 span，不能把重叠的 span 耗时相加当墙钟。

    self_ms 仅扣直接子 span 的区间并集，避免父子嵌套重复扣。这里只检查同一
    trace 的封闭小树，不包含跨机器时钟偏差；不记录提示词或用户内容。
    """
    table = {s["id"]: s for s in spans}
    if len(table) != len(spans) or not spans:
        raise ValueError("span_identity")
    roots = [s for s in spans if s["parent"] is None]
    if len(roots) != 1 or len({s["trace_id"] for s in spans}) != 1:
        raise ValueError("trace_root")
    children = {key: [] for key in table}
    for span in spans:
        if span["start"] < 0 or span["end"] < span["start"]:
            raise ValueError("span_interval")
        if span["parent"] is not None:
            parent = table.get(span["parent"])
            if parent is None or not parent["start"] <= span["start"] <= span["end"] <= parent["end"]:
                raise ValueError("span_parent")
            children[span["parent"]].append(span)
    # 先完成所有直接父引用校验，再追溯祖先；否则输入顺序可能让缺失的祖父节点
    # 提前触发 KeyError，而不是稳定的结构错误。验证结果不应依赖 span 到达顺序。
    for span in spans:
        seen, current = set(), span
        while current["parent"] is not None:
            if current["id"] in seen:
                raise ValueError("span_cycle")
            seen.add(current["id"])
            current = table[current["parent"]]
    exclusive = {}
    for ident, span in table.items():
        covered, end = 0, span["start"]
        for child in sorted(children[ident], key=lambda s: s["start"]):
            covered += max(0, child["end"] - max(end, child["start"]))
            end = max(end, child["end"])
        exclusive[ident] = span["end"] - span["start"] - covered
    root = roots[0]
    return {"wall_ms": root["end"] - root["start"],
            "child_sum_ms": sum(s["end"] - s["start"] for s in spans if s["parent"] == root["id"]),
            "self_ms": exclusive}


def route_expression(expression):
    """确定性假模型：便宜路径只能读首项，强路径可求和；纯本地数字字符串。"""
    parts = expression.split("+")
    if not all(p.isdecimal() for p in parts):
        raise ValueError("expression_grammar")
    cheap = int(parts[0])
    escalate = len(parts) > 1  # 只用决策时可见输入，不读取标签或强模型输出。
    return {"answer": sum(map(int, parts)) if escalate else cheap,
            "escalated": escalate, "cost_units": 1 + 9 * int(escalate)}


def product_value(records, baseline_minutes=10):
    """分母必须包括失败尝试；成功仍花复核，失败花接管和诊断时间。

    records 的 minute/cents 来自模拟实账，等待时间不自动当作人工时间。
    没有成功时每成功任务成本记 None（不可定义），而不是假装免费。
    """
    if not records or baseline_minutes < 0:
        raise ValueError("value_inputs")
    if any(type(r["success"]) is not bool or any(r[k] < 0 for k in ("human_minutes", "cost_cents"))
           for r in records):
        raise ValueError("value_record")
    success = sum(r["success"] for r in records)
    labor = sum(r["human_minutes"] for r in records) / len(records)
    return {"tasks": len(records), "qualified": success, "human_minutes": labor,
            "saved_minutes": baseline_minutes - labor,
            "cents_per_success": sum(r["cost_cents"] for r in records) / success if success else None}
