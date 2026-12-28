"""逐条运行本目录catalog中的argv，并打印真实通过/失败/未验证与共享统计。"""

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys


def verify_catalog():
    root = Path(__file__).resolve().parents[2]
    catalog = json.loads(Path(__file__).with_name("catalog.json").read_text())
    results = []
    for row in catalog:
        if not row["argv"]:
            results.append({"id": row["id"], "status": "unverified", "note": row["note"]})
            continue
        if row["argv"][:2] != ["python", "-m"]:
            raise ValueError("只接受python模块入口，不执行shell串")
        module = importlib.import_module(row["argv"][2])
        if (Path(module.__file__).resolve() != (root / row["file"]).resolve() or
                not callable(getattr(module, row["focus"]))):
            raise ValueError(f"映射位置不匹配: {row['id']}")
        # 使用当前解释器以免环境中python指到其他安装；其余参数原样，不走shell。
        try:
            process = subprocess.run([sys.executable, *row["argv"][1:]], cwd=root,
                                     capture_output=True, text=True, timeout=60, check=False)
            status = "passed" if process.returncode == 0 else "failed"
            output = json.loads(process.stdout) if process.returncode == 0 else process.stdout
            results.append({"id": row["id"], "status": status, "returncode": process.returncode,
                            "output": output, "stderr": process.stderr})
        except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            results.append({"id": row["id"], "status": "failed", "error": str(exc)})
    summary = {status: sum(result["status"] == status for result in results)
               for status in ["passed", "failed", "unverified"]}
    summary.update({"records": len(catalog), "shared_records": sum(row["kind"] == "shared" for row in catalog),
                    "shared_implementations": len({(row["file"], row["focus"]) for row in catalog
                                                    if row["kind"] == "shared"})})
    return {"summary": summary, "results": results}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = verify_catalog()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(int(report["summary"]["failed"] > 0))


if __name__ == "__main__":
    main()
