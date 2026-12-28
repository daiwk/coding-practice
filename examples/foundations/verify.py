"""从仓库根逐条执行非空catalog.argv；重复命令也不会跳过验收。"""
import json
import subprocess
import sys

from .test_catalog import ROOT, validate_catalog


def main():
    """无形参：读取并校验本目录catalog，从仓库根逐条启动声明的Python入口。

    每个子进程限60秒并须输出JSON对象；打印逐条状态及计数汇总，不写报告文件。
    返回退出码int：任一执行失败为1，否则0；reading仅记录、不启动子进程。
    """
    rows = validate_catalog()
    passed, failed, reading = [], [], []
    for row in rows:
        if not row["argv"]:
            reading.append(row["id"])
            print("READING", row["id"])
            continue
        # catalog保留用户照抄的python命令；验收使用当前解释器，避免虚拟环境歧义。
        argv = [sys.executable, *row["argv"][1:]]
        try:
            result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=60)
            if result.returncode:
                raise RuntimeError(result.stdout+result.stderr)
            value = json.loads(result.stdout)
            if not isinstance(value, dict):
                raise ValueError("入口必须打印可核对的JSON对象")
        except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
            failed.append({"id": row["id"], "error": str(error)})
            print("FAIL", row["id"], error)
        else:
            passed.append(row["id"])
            print("PASS", row["id"])
    print(json.dumps({"entries": len(rows), "passed": len(passed), "failed": failed,
                      "unverified_runnable": 0, "reading": reading,
                      "shared_records": sum(r["kind"] == "shared" for r in rows),
                      "unique_nonempty_commands": len({tuple(r["argv"]) for r in rows if r["argv"]})},
                     ensure_ascii=False, indent=2))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
