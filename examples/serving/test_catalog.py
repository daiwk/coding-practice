"""清单契约和无副作用导入；入口全量执行由 validate 单独负责。"""
from copy import deepcopy
import json
import subprocess
import sys
import unittest

from .validate import CATALOG, ROOT, check_catalog


class CatalogTests(unittest.TestCase):
    """测试本地清单契约与冷导入；每例重读副本，失败变异不污染原catalog。"""
    def setUp(self):
        """每例从catalog读取30条字典到self.rows；只读磁盘，不执行其argv。"""
        self.rows = json.loads(CATALOG.read_text(encoding="utf-8"))

    def test_exact_thirty_sources_real_files_and_focus(self):
        """要求30条指定来源、27个命令和24 runnable/6 shared，且源码与focus确实存在。"""
        result = check_catalog(self.rows)
        self.assertEqual(result, {"entries": 30, "unique_commands": 27,
                                  "runnable_records": 24, "shared_records": 6, "reading_records": 0})

    def test_duplicate_source_and_missing_mapping_fail(self):
        """删/增/重复记录与同ID错目录均须拒绝，避免只凭条数宣称覆盖完整。"""
        for bad in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                check_catalog(bad)
        wrong_path = deepcopy(self.rows)
        wrong_path[0]["source"] = "wrong-directory/serving-kv-cache.html"
        with self.assertRaises(ValueError):
            check_catalog(wrong_path)
        self.rows[1] = deepcopy(self.rows[0])
        with self.assertRaises(ValueError):
            check_catalog(self.rows)

    def test_fake_focus_and_shell_string_fail(self):
        """虚构函数名须AttributeError，用shell命令代argv数组须ValueError。"""
        self.rows[0]["focus"] = "does_not_exist"
        with self.assertRaises(AttributeError):
            check_catalog(self.rows)
        self.rows[0]["focus"] = "KVLayout"
        self.rows[0]["argv"] = ["sh", "-c", "true"]
        with self.assertRaises(ValueError):
            check_catalog(self.rows)

    def test_cold_imports_have_no_output_or_global_random_side_effect(self):
        """在新Python子进程导入所有非测试模块，捕获stdout/stderr并核对全局RNG未变。"""
        modules = [p.stem for p in CATALOG.parent.glob("*.py") if not p.stem.startswith("test_")]
        # 内嵌脚本的buffer是StringIO文本收集器，before是全局RNG状态元组；
        # 把模块列表字面量代入后仅import，不调用CLI，任一断言失败都会使子进程非零。
        code = """import contextlib, importlib, io, random, sys
before = random.getstate()
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
    for name in MODULES:
        importlib.import_module('examples.serving.' + name)
assert not buffer.getvalue(), buffer.getvalue()
assert random.getstate() == before
assert 'torch' not in sys.modules, 'serving冷导入不应加载可选torch依赖'
""".replace("MODULES", repr(modules))
        p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, "")


if __name__ == "__main__":
    unittest.main()
