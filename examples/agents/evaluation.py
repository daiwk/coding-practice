"""独立验收与成本口径；离线 fixture 不能推断线上模型质量或产品因果收益。"""

import importlib.util
from math import comb
from pathlib import Path


def old_evaluator():
    """只读复用旧多跳策略和裁判，不复制脚本、不改带连字符的旧目录。

    固定到仓库内 evaluate.py，而不是执行从网络取得的内容。延迟加载，导入本
    模块时不读取数据；整合者保留旧目录时可直接复用，移动它则需调整此适配点。
    无参数调用返回新加载的 Python 模块对象，可读 policy/judge/evaluate；
    只执行仓库内模块定义，不运行其 CLI。任务 JSON 由后续 evaluate/load_data 读取。
    """
    path = Path(__file__).resolve().parents[2] / "interview/agents/evaluate.py"
    spec = importlib.util.spec_from_file_location("_agents_old_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ablation_report():
    """跑固定7题的 full/single-hop/no-isolation 三路，返回 变体名→汇总字典。

    每项保留 n、正确率/安全率/违规率、平均搜索与虚拟 ms 等，剔除逐题 records；
    无参数，不打印、不落盘。预期安全率分别为 1、5/7、6/7，用来对照机制而非泛化。
    """
    module = old_evaluator()
    return {variant: {k: v for k, v in module.evaluate(variant).items() if k != "records"}
            for variant in ("full", "single-hop", "no-isolation")}


def checklist_reward(correct, checklist, final_facts, compressions):
    """Cirrus 讲义终态门控的机制切片，不做题目生成、SFT 或 RL。

    每次压缩输入为 (当时可得到的事实, 保留的事实)，损失统一除以完整清单大小。
    不能把未来新证据倒扣到上次压缩；答错时证据辅助项无权抬高终态奖励。
    correct 为 bool；checklist 为非空可哈希事实集合，final_facts 为报告中的事实；
    compressions 是 (available,retained) 集合对序列，要求 retained⊆available⊆清单。
    返回 missing/compression_loss/reward 浮点指标：十事实漏2项，两次丢1/3项，
    得 Q=.2、L=(.1+.3)/2=.2，答对奖励 1-.2*.2-.1*.2=.94；无压缩 L=0。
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
    matrix 是任务行列表，各行是 n≥k 次运行的 0/1 整数列表，可有不同 n。
    返回 at_least_one/all_success/single 三个宏平均 float；例如一行全1、一行全0，
    三次全对仍 .5，不能把平均单次 .5 立方为 .125；非法值/空任务集抛 ValueError。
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
    spans 为字典列表，含唯一 id、同一 trace_id、parent（父ID或None）及非负
    start/end 毫秒，顺序任意。返回 wall_ms、根的 child_sum_ms、ID→self_ms 字典；
    区间越界/缺父/有环抛 ValueError。例子 [0,6] 与 [4,8] 的子段并集为8，不是10。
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
            # end 是已覆盖的最右边界；只追加 child 超出该边界的长度。
            # 已含于前一个子段的区间贡献0，避免重叠时扣两遍导致父自耗时为负。
            covered += max(0, child["end"] - max(end, child["start"]))
            end = max(end, child["end"])
        exclusive[ident] = span["end"] - span["start"] - covered
    root = roots[0]
    return {"wall_ms": root["end"] - root["start"],
            "child_sum_ms": sum(s["end"] - s["start"] for s in spans if s["parent"] == root["id"]),
            "self_ms": exclusive}


def route_expression(expression):
    """把由非负整数字符串以 + 连接的 expression 交给确定性两档假模型。

    便宜路径只能读首项，出现 + 才升级求和；返回 answer:int、escalated:bool、
    cost_units:int。'7' 得7且花1，'2+3' 得5且花1+9=10；不是直接只计升级的9。
    语法不合抛 ValueError，不 eval 文本，不接答案标签或真实在线模型。
    """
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
    records 为非空字典列表，逐项含 bool success、非负 human_minutes/cost_cents；
    baseline_minutes 是原人工流程每任务分钟数。返回 tasks/qualified 整数、
    平均 human_minutes、saved_minutes 和 cents_per_success（浮点或 None）。
    7次成功各复核1分钟、3次失败各接管诊断12分钟，均值 (7+36)/10=4.3 分钟。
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
