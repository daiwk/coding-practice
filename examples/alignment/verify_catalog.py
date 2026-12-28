"""从仓库根逐条运行 catalog 非空 argv（共享条目也实际执行，不复用缓存结果）。"""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
import sys


def verify(root, entries):
    """校验文章记录并逐条启动其 argv，捕获结果而非遇到首错就退出。

    root 是仓库根的绝对 Path，entries 是 catalog 的 dict 列表：每项需
    id/source/title/kind/file/argv/focus/expect/note 九字段。reading 明确
    留空入口，其余必须指向本组真实Python定义和5项 python -m 命令数组。
    返回 dict：counts含通过/失败/未验证数，kinds含3种条目数，records与
    输入等长、每项记录id/status及可得的退出码/错误；actual_outputs按命令
    字符串映射解析后的JSON，unique_commands为其键数。共享命令也每次真跑，
    只在报告中合并重复输出。启动子进程（每条限30秒），不使用shell、不写文件；
    expect文字不在这里自动解析，数值核对靠被调用入口断言和独立单测。
    """
    records, outputs = [], {}
    fields = {"id", "source", "title", "kind", "file", "argv", "focus", "expect", "note"}
    seen_ids, seen_sources = set(), set()
    for entry in entries:
        record = {"id": entry.get("id", "<missing>"), "status": "failed"}
        records.append(record)
        try:
            if set(entry) != fields or entry["id"] in seen_ids or entry["source"] in seen_sources:
                raise ValueError("字段不匹配或出现重复文章")
            seen_ids.add(entry["id"])
            seen_sources.add(entry["source"])
            if Path(entry["source"]).stem != entry["id"] or not entry["title"] or not entry["note"]:
                raise ValueError("id/标题/注记不合法")
            if entry["kind"] == "reading":
                if (entry["file"], entry["focus"], entry["argv"], entry["expect"]) != ("", "", [], ""):
                    raise ValueError("reading 字段必须明确留空")
                record["status"] = "unverified_reading"
                continue
            if entry["kind"] not in ("runnable", "shared"):
                raise ValueError("未知 kind")
            path = (root/entry["file"]).resolve()
            if not path.is_relative_to(root/"examples/alignment") or path.suffix != ".py":
                raise ValueError("源码必须在本组目录")
            names = {node.name for node in ast.walk(ast.parse(path.read_text()))
                     if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
            if entry["focus"] not in names or not entry["expect"]:
                raise ValueError("focus不存在或缺少验证预期")
            argv = entry["argv"]
            if (not isinstance(argv, list) or len(argv) != 5 or any(not isinstance(x, str) for x in argv)
                    or argv[:2] != ["python", "-m"] or argv[3] != "--case"
                    or argv[2].replace(".", "/")+".py" != entry["file"]):
                raise ValueError("argv需要真实 python -m 入口和单独参数，不能是shell字符串")
            run = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=30)
            record["exit_code"] = run.returncode
            if run.returncode:
                raise RuntimeError(run.stderr or run.stdout)
            result = json.loads(run.stdout)
            output_key = " ".join(argv)
            # 只压缩报告中的重复输出；上面的每条 subprocess 都已真正运行。
            outputs[output_key] = result
            record.update(status="passed", command=output_key)
            if run.stderr:
                record["stderr"] = run.stderr
        except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            record["error"] = str(error)
    counts = Counter(r["status"] for r in records)
    kinds = Counter(e.get("kind", "missing") for e in entries)
    return {"counts": {k: counts[k] for k in ("passed", "failed", "unverified_reading")},
            "kinds": {k: kinds[k] for k in ("runnable", "shared", "reading")},
            "unique_commands": len(outputs), "records": records, "actual_outputs": outputs}


def main():
    """读取本组catalog并打印验证报告JSON，可用 --with-tests 再跑本组unittest。

    无返回值；记录Python/PyTorch版本、时间及逐命令结果，不主动保存报告。
    --with-tests 的子进程限120秒，测试输出存入 unit_tests 字典；任何已捕获
    命令或测试失败时以状态1退出，否则0。入口必须在可信本地catalog上运行。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-tests", action="store_true", help="入口全部运行后，再执行本组 unittest 并记录结果")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    entries = json.loads((Path(__file__).parent/"catalog.json").read_text())
    report = verify(root, entries)
    failed = bool(report["counts"]["failed"])
    if args.with_tests:
        argv = [sys.executable, "-m", "unittest", "examples.alignment.test_alignment", "-v"]
        tests = subprocess.run(argv, cwd=root, capture_output=True, text=True, timeout=120)
        match = re.search(r"Ran (\d+) tests", tests.stderr)
        report["unit_tests"] = {"argv": ["python"]+argv[1:], "exit_code": tests.returncode,
                                "tests_run": int(match[1]) if match else None,
                                "stdout": tests.stdout, "stderr": tests.stderr}
        failed = failed or tests.returncode != 0
    report.update(python=platform.python_version(), pytorch=version("torch"),
                  checked_at_utc=datetime.now(timezone.utc).isoformat(),
                  command_execution="每条非空argv分别执行，共享条目不跳过",
                  mapping_scope="核对字段、唯一性、真实文件/函数及入口；数学预期由入口断言与unittest检验")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
