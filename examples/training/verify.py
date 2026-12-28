"""逐条运行 catalog 的全部非空 argv（含重复共享入口），再运行本组测试。"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def run_command(argv, root, timeout=120):
    """从仓库根路径root执行argv字符串数组，timeout单位秒，不拼接shell串。

    首项python换为当前解释器，子进程限制CPU线程并隐藏GPU；返回argv、status、
    exit_code、stdout/stderr字典。0退出码为passed，超时为failed且exit_code=None；
    超时输出按str记录，不保证与正常路径的解码格式相同。捕获输出而非即时打印，
    子命令本身可写文件；命令不存在等非超时启动错误仍向调用者抛出。
    """
    # catalogue 中保留可复制的 python；当前验证使用同一解释器，避免跨虚拟环境。
    command = [sys.executable if x == "python" and i == 0 else x for i, x in enumerate(argv)]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    try:
        result = subprocess.run(command, cwd=root, env=env, capture_output=True,
                                text=True, timeout=timeout)
        return {"argv": argv, "status": "passed" if result.returncode == 0 else "failed",
                "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except subprocess.TimeoutExpired as exc:
        return {"argv": argv, "status": "failed", "exit_code": None,
                "stdout": str(exc.stdout or ""), "stderr": "timeout"}


def main():
    """无Python入参：读catalog逐条跑非空argv（共享记录也跑），再跑本组unittest。

    每条打印passed/failed和id，最后打印计数摘要，正常返回None；命令或测试失败
    退出1，空argv记unverified而非passed。--report给定时将完整结果写到指定路径，
    未指定则不写报告；报告含每条stdout/stderr、汇总与时间，避免只看总数漏掉失败。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", help="可选 JSON 结果路径，相对仓库根")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    rows = json.loads((root / "examples/training/catalog.json").read_text())
    records = []
    for row in rows:
        if not row["argv"]:
            records.append({"id": row["id"], "status": "unverified", "reason": row["note"]})
            continue
        result = {"id": row["id"], **run_command(row["argv"], root)}
        records.append(result)
        print(f"{result['status']:6} {row['id']}", flush=True)
    tests = run_command(["python", "-m", "unittest", "discover", "-s", "examples/training", "-p", "test_*.py", "-v"], root, 180)
    print("tests:", tests["status"], flush=True)
    counts = Counter(r["status"] for r in records)
    report = {"verified_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "gpu_used": False,
              "source_master_reviewed": "b58da553d69289b293397d508300c2f636d96c68",
              "base_commit": "b6990c7e99dd51cf30d97582877a84bce02f161b",
              "summary": {"records": len(rows), "passed": counts["passed"],
                          "failed": counts["failed"], "unverified": counts["unverified"],
                          "shared_records": sum(r["kind"] == "shared" for r in rows),
                          "unique_commands": len({tuple(r["argv"]) for r in rows if r["argv"]}),
                          "tests": tests["status"]},
              "commands": records, "tests": tests}
    if args.report:
        path = root / args.report
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if counts["failed"] or tests["status"] != "passed":
        if tests["status"] != "passed":
            print(tests["stderr"], file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
