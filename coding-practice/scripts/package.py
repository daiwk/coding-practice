"""打包可迁移源码，排除本地环境、权重、运行结果与缓存；只依赖Python标准库。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile


ROOT_FILES = {".gitignore", "README.md", "pyproject.toml",
              "requirements.txt", "requirements-hf.txt"}
SOURCE_DIRS = {"llm_lab", "scripts", "configs", "chapters", "docs", "data"}
SUFFIXES = {".py", ".sh", ".md", ".json", ".jsonl", ".txt", ".toml"}


def included(relative):
    """使用白名单，避免未来新增的模型缓存/输出意外进入分发包。"""
    parts = relative.parts
    if len(parts) == 1:
        return relative.name in ROOT_FILES
    return parts[0] in SOURCE_DIRS and relative.suffix in SUFFIXES and \
        not any(p.startswith(".") or p in {"__pycache__", "local"} for p in parts)


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=root.parent / "coding-practice-portable.zip")
    a = p.parse_args()
    output = a.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    # 排序让文件清单稳定；每个源码文件计算SHA256，方便迁移后逐项核验。
    files = sorted(path for path in root.rglob("*") if included(path.relative_to(root)) and path.is_file())
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            if path.is_symlink():
                raise ValueError(f"源码路径不能是符号链接: {path.relative_to(root)}")
            relative = path.relative_to(root).as_posix()
            content = path.read_bytes()
            records.append({"path": relative, "bytes": len(content),
                            "sha256": hashlib.sha256(content).hexdigest()})
            archive.writestr("coding-practice/" + relative, content)
        manifest = {"format": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "package": "llm-coding-practice", "version": "0.2.0",
                    "contains_virtualenv_or_weights": False, "files": records}
        archive.writestr("coding-practice/PACKAGE_MANIFEST.json",
                         json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(f"{checksum}  {output.name}\n")
    print(json.dumps({"zip": str(output), "source_files": len(records),
                      "bytes": output.stat().st_size, "sha256": checksum}, indent=2))


if __name__ == "__main__":
    main()
