"""逐条检查本组映射并从仓库根运行所有非空 argv；不执行 shell 字符串。"""

import ast
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
CATALOG = Path(__file__).with_name("catalog.json")

# 固定任务清单独立于 catalog，避免“删掉一条后计数仍自洽”的假通过。
SOURCES = """agents/agent-basics/agent-loop.html
agents/agent-basics/agent-workflow.html
practice/design-debug/deep-dives/technical-decisions-collaboration.html
agents/agent-tools/deep-dives/self-improving-search-agents.html
agents/agent-tools/deep-dives/agent-tools-reliability.html
agents/agent-basics/agent-planning-dag.html
agents/agent-tools/agent-tool-design.html
agents/agent-tools/agent-retries.html
agents/agent-context/agent-context-budget.html
agents/agent-context/agent-memory.html
agents/agent-context/agent-leto-utility.html
agents/agent-context/agent-rag-evidence.html
agents/agent-context/agent-skills.html
agents/agent-collaboration/agent-multiagent.html
agents/agent-collaboration/agent-handoff.html
agents/agent-collaboration/agent-mcp.html
agents/agent-collaboration/agent-a2a.html
agents/agent-control/agent-model-routing.html
agents/agent-control/agent-budget-stop.html
agents/agent-control/agent-checkpoint.html
agents/agent-control/agent-sandbox.html
agents/agent-applications/agent-prompt-injection.html
agents/agent-applications/agent-human-review.html
agents/agent-applications/agent-browser.html
agents/agent-applications/agent-coding.html
agents/agent-quality/agent-evaluation.html
agents/agent-quality/agent-tracing.html
agents/agent-quality/agent-reflection.html
agents/agent-quality/agent-product-value.html
practice/coding/implement-lru.html""".splitlines()


def validate_catalog():
    """读取本目录 catalog，验证30篇精确映射、字段、入口文件与真实顶层定义。

    无参数返回原记录列表；reading 须空入口，其余 argv 固定五项，末项对应
    scenarios 的一个 case。使用 Counter 检查恰好各一次，不能只比较集合漏掉重复。
    失败抛 AssertionError，不运行场景或改写目录索引。
    """
    rows = json.loads(CATALOG.read_text(encoding="utf-8"))
    assert type(rows) is list and len(rows) == 30
    assert Counter(r["source"] for r in rows) == Counter(SOURCES)
    assert len({r["id"] for r in rows}) == 30
    fields = {"id", "source", "title", "kind", "file", "argv", "focus", "expect", "note"}
    for row in rows:
        assert set(row) == fields
        assert row["id"] == Path(row["source"]).stem
        assert row["kind"] in {"runnable", "shared", "reading"}
        assert all(type(row[k]) is str and row[k] for k in ("title", "note"))
        if row["kind"] == "reading":
            assert all(row[k] == "" for k in ("file", "focus", "expect")) and row["argv"] == []
            continue
        assert type(row["argv"]) is list and all(type(a) is str for a in row["argv"])
        assert row["argv"][:4] == ["python", "-m", "examples.agents.scenarios", "--case"]
        assert len(row["argv"]) == 5 and row["focus"] == "case_" + row["argv"][4]
        assert row["expect"] and type(row["expect"]) is str
        path = (ROOT / row["file"]).resolve()
        assert path.is_relative_to(ROOT / "examples/agents") and path.is_file()
        definitions = {n.name for n in ast.parse(path.read_text(encoding="utf-8")).body
                       if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        assert row["focus"] in definitions
    from .scenarios import CASES
    assert {r["argv"][4] for r in rows if r["argv"]} == set(CASES)
    return rows


def verify_commands(rows):
    """对目录记录列表的每条非空 argv 从根运行两次，返回逐条 PASS/IDENTICAL 记录。

    每个进程最多20秒，固定 PYTHONHASHSEED=0、禁用 shell；要求退出0、stderr空、
    两次 stdout 逐字一致且可解析为正确 case 的 JSON。返回列表不含 reading；
    子进程会创建场景各自的临时库/文件并自动清理，超时/断言失败立即向外传播。
    """
    records = []
    for row in rows:
        if not row["argv"]:
            continue
        # 使用任务要求的原样 argv；不换成 shell 命令，不把文本交给 eval。
        runs = [subprocess.run(row["argv"], cwd=ROOT, capture_output=True, text=True,
                               timeout=20, env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"})
                for _ in range(2)]
        for run in runs:
            assert run.returncode == 0, (row["id"], run.stdout, run.stderr)
            assert not run.stderr, (row["id"], run.stderr)
        assert runs[0].stdout == runs[1].stdout, (row["id"], "nonreproducible")
        output = json.loads(runs[0].stdout)
        assert output["case"] == row["argv"][4]
        records.append({"id": row["id"], "status": "PASS", "replay": "IDENTICAL"})
    return records


def verify_imports():
    """在独立 Python 进程禁建库/网络并捕获 stdout，导入八模块应无副作用。

    不接参数，成功返回 None；连接或打印会触发子进程失败，20秒未退出也失败。
    内嵌 program 只定义模块名元组和检查流程，不包含任意用户代码或全面 IO 沙箱。
    """
    # 独立进程中禁用常见副作用入口，再导入每个模块；这不是对任意代码的沙箱。
    program = """
import contextlib, importlib, io, sqlite3, socket
from unittest.mock import patch
modules = ('toolbox','context','planning','protocols','applications','evaluation','scenarios','verify')
output=io.StringIO()
with patch.object(sqlite3, 'connect', side_effect=AssertionError('import opened DB')), \\
     patch.object(socket, 'socket', side_effect=AssertionError('import opened network')), \\
     contextlib.redirect_stdout(output):
    for name in modules: importlib.import_module('examples.agents.'+name)
assert output.getvalue() == ''
"""
    subprocess.run([sys.executable, "-c", program], cwd=ROOT, check=True, timeout=20)


def main():
    """无额外参数地验证目录/导入/58次场景进程，打印汇总 JSON，返回 None。

    mapping/kinds 为文章映射统计，passed_commands 数不同入口而非重放总次数；
    任一步失败会抛异常，只有全部通过才打印 failed/unverified=0，报告不写文件。
    """
    rows = validate_catalog()
    verify_imports()
    records = verify_commands(rows)
    report = {"mapping": "30/30", "passed_commands": len(records), "failed_commands": 0,
              "unverified_commands": 0, "replay_runs": len(records),
              "kinds": dict(Counter(r["kind"] for r in rows)), "import_side_effect_check": "PASS",
              "records": records,
              "scope_limits": ["协议为机制切片，未测真实互操作", "无真实模型、浏览器或操作系统沙箱",
                               "未实现搜索任务合成和模型训练", "离线账本不能证明线上价值"]}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
