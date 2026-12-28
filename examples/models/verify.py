"""逐条运行本目录catalog中的argv，并打印真实通过/失败/未验证与共享统计。"""

import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys


def verify_catalog():
    """读取同目录catalog，逐条校验实际file/focus并用当前解释器运行非空argv。

    无参数；导入案例模块、从仓库根启动限时60秒的子进程，但不执行shell串。
    返回dict包含summary与results：前者计passed/failed/unverified、记录数、
    shared记录/实现数；后者每条含id/status，运行成功还含returncode、解析后
    JSON output与stderr，运行失败则保留文本或error。空命令标unverified。
    不打印或写文件；入口/映射不符直接抛错，超时和输出非JSON记为失败。
    """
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
    """无自定义CLI参数，打印验证JSON；有失败时SystemExit(1)，否则SystemExit(0)。"""
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = verify_catalog()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(int(report["summary"]["failed"] > 0))


if __name__ == "__main__":
    main()
