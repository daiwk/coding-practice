"""从仓库根逐条执行 catalog argv，检查映射、真实符号及 JSON 输出。

不合并共享命令：每个来源条目都独立执行并报告结果，以免掩盖逐条映射错误。
这是本地可信 catalog 的验证器，不应拿来执行互联网上提供的任意命令。
"""
from __future__ import annotations

import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import subprocess


EXPECTED_SOURCES = set("""serving/serving-execution/serving-kv-cache.html
serving/serving-architecture/serving-capacity.html
serving/recent-serving-systems/serving-core-app.html
serving/serving-execution/deep-dives/inference-cache-deployment.html
serving/serving-execution/serving-prefill-decode.html
serving/serving-scheduler/deep-dives/serving-cost.html
serving/serving-operations/deep-dives/inference-compilation-debugging.html
serving/serving-execution/serving-paged-attention.html
serving/serving-execution/serving-prefix-cache.html
serving/serving-execution/serving-flash-decode.html
serving/serving-execution/serving-sliding-window.html
serving/serving-scheduler/serving-continuous-batching.html
serving/serving-scheduler/serving-chunked-prefill.html
serving/serving-scheduler/serving-kv-preemption.html
serving/serving-scheduler/serving-admission-control.html
serving/serving-scheduler/serving-cuda-graphs.html
serving/serving-optimization/serving-weight-quantization.html
serving/serving-optimization/serving-kv-quantization.html
serving/serving-optimization/serving-speculative-decoding.html
serving/serving-optimization/serving-parallel-inference.html
serving/serving-architecture/serving-pd-disaggregation.html
serving/serving-architecture/serving-cache-routing.html
serving/serving-architecture/serving-autoscaling.html
serving/serving-operations/serving-streaming-metrics.html
serving/serving-operations/serving-trace-diagnosis.html
serving/serving-operations/serving-release-rollout.html
serving/recent-serving-systems/serving-mooncake-pool.html
serving/recent-serving-systems/serving-kv-tiered-offload.html
practice/coding/implement-sharded-topk.html
practice/design-debug/design-streaming-admission.html""".split())
EXPECTED_IDS = {Path(p).stem for p in EXPECTED_SOURCES}
ROOT = Path(__file__).resolve().parents[2]
CATALOG = Path(__file__).with_name("catalog.json")


def check_catalog(rows: list[dict]) -> dict:
    """验证内存中的30条 catalog 记录，返回条目/唯一命令及三种 kind 的计数字典。

    rows 来自本地 JSON 数组，每条含 source、file、argv、focus 等字段；
    核对指定来源不重漏、命令是参数数组、文件存在、focus 真是函数/类，以及
    同命令复用须标 shared。会 import 示例模块来取符号，但不运行其 main；
    不修改 rows、不启动子进程。契约错误 ValueError，虚构 focus 可抛 AttributeError。
    """
    fields = {"id", "source", "title", "kind", "file", "argv", "focus", "expect", "note"}
    if not isinstance(rows, list) or any(not isinstance(r, dict) or set(r) != fields for r in rows):
        raise ValueError("catalog 必须是完整记录的 JSON 数组")
    for r in rows:
        if any(not isinstance(r[k], str) for k in fields - {"argv"}):
            raise ValueError("文本字段类型不符合契约")
        if not isinstance(r["argv"], list) or any(not isinstance(a, str) for a in r["argv"]):
            raise ValueError("argv 必须是字符串数组")
    if len(rows) != 30 or {r["id"] for r in rows} != EXPECTED_IDS:
        raise ValueError("必须恰好包含指定的 30 个来源，不能重复或遗漏")
    sources = [r["source"] for r in rows]
    if len(set(sources)) != len(sources) or set(sources) != EXPECTED_SOURCES:
        raise ValueError("source 重复或不在指定完整路径集合中")
    command_counts = Counter(tuple(r["argv"]) for r in rows if r["argv"])
    for r in rows:
        if Path(r["source"]).stem != r["id"] or not r["source"].endswith(".html"):
            raise ValueError("来源文件名与 ID 不一致")
        if not all(r[k] for k in ("id", "source", "title", "note")):
            raise ValueError("基础字段不能为空")
        if r["kind"] == "reading":
            if any(r[k] for k in ("file", "focus", "argv", "expect")):
                raise ValueError("reading 不可有伪造可运行入口")
            continue
        if r["kind"] not in ("runnable", "shared"):
            raise ValueError("未知 kind")
        args = r["argv"]
        module_name = r["file"].removesuffix(".py").replace("/", ".")
        if args[:3] != ["python", "-m", module_name] or len(args) not in (3, 5):
            raise ValueError("必须使用 python -m 实际源码模块")
        if len(args) == 5 and args[3] != "--case":
            raise ValueError("参数不是显式 case")
        if not r["file"].startswith("examples/serving/") or not (ROOT / r["file"]).is_file():
            raise ValueError("实现文件不存在或越出本目录")
        if not r["expect"] or not r["focus"]:
            raise ValueError("非 reading 必须有具体结果与阅读符号")
        symbol = import_module(module_name)
        for part in r["focus"].split("."):
            symbol = getattr(symbol, part)
        if not callable(symbol):
            raise ValueError("focus 不是实际函数或类")
        if (command_counts[tuple(args)] > 1) != (r["kind"] == "shared"):
            raise ValueError("同入口复用须如实标为 shared")
    return {"entries": len(rows), "unique_commands": len(command_counts),
            "runnable_records": sum(r["kind"] == "runnable" for r in rows),
            "shared_records": sum(r["kind"] == "shared" for r in rows),
            "reading_records": sum(r["kind"] == "reading" for r in rows)}


def run_catalog(rows: list[dict]) -> dict:
    """先校验清单，再从仓库根逐条以 argv 数组启动子进程（不经过 shell）。

    rows 的结构同 check_catalog；每条最多30秒，要求退出0且 stdout 为
    非空 JSON 对象。返回计数字典加 results:[30]，每项含 id/status 与
    output 或 error；reading 记 not_run，共享入口也各跑一次。
    子进程失败/超时记入报告后继续，不改清单；校验失败直接抛异常。
    """
    summary = check_catalog(rows)
    results = []
    for row in rows:
        if not row["argv"]:
            results.append({"id": row["id"], "status": "not_run", "reason": "reading"})
            continue
        try:
            process = subprocess.run(row["argv"], cwd=ROOT, capture_output=True, text=True,
                                     timeout=30, check=False)
            if process.returncode:
                raise RuntimeError(f"exit={process.returncode}: {process.stderr.strip()}")
            output = json.loads(process.stdout)
            if not isinstance(output, dict) or not output:
                raise ValueError("入口必须输出非空 JSON 对象")
            results.append({"id": row["id"], "status": "passed", "output": output})
        except (subprocess.TimeoutExpired, ValueError, RuntimeError, OSError) as error:
            results.append({"id": row["id"], "status": "failed", "error": str(error)})
    return {**summary, "passed": sum(r["status"] == "passed" for r in results),
            "failed": sum(r["status"] == "failed" for r in results),
            "not_run": sum(r["status"] == "not_run" for r in results), "results": results}


def main() -> None:
    """读取固定 catalog，打印逐条运行报告；--output 可另写独立 .json 文件。

    无函数参数，默认仅 stdout；禁止覆盖 catalog、非 .json 路径转 argparse
    错误。报告有失败时 SystemExit(1)，否则 None；会执行清单中的本地示例，
    因而这不是用来运行未知外部清单的沙箱。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="可选 JSON 验证报告路径，不覆盖源码")
    args = parser.parse_args()
    report = run_catalog(json.loads(CATALOG.read_text(encoding="utf-8")))
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        target = args.output.resolve()
        # 报告不允许意外覆盖本目录源码、catalog 或说明。
        if target.suffix != ".json" or target == CATALOG.resolve():
            parser.error("报告使用独立的 .json 文件，不能覆盖 catalog")
        target.write_text(text, encoding="utf-8")
    print(text, end="")
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
