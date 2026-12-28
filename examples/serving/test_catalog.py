"""清单契约和无副作用导入；入口全量执行由 validate 单独负责。"""
from copy import deepcopy
import json
import subprocess
import sys
import unittest

from .validate import CATALOG, ROOT, check_catalog


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(CATALOG.read_text(encoding="utf-8"))

    def test_exact_thirty_sources_real_files_and_focus(self):
        result = check_catalog(self.rows)
        self.assertEqual(result, {"entries": 30, "unique_commands": 27,
                                  "runnable_records": 24, "shared_records": 6, "reading_records": 0})

    def test_duplicate_source_and_missing_mapping_fail(self):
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
        self.rows[0]["focus"] = "does_not_exist"
        with self.assertRaises(AttributeError):
            check_catalog(self.rows)
        self.rows[0]["focus"] = "KVLayout"
        self.rows[0]["argv"] = ["sh", "-c", "true"]
        with self.assertRaises(ValueError):
            check_catalog(self.rows)

    def test_cold_imports_have_no_output_or_global_random_side_effect(self):
        modules = [p.stem for p in CATALOG.parent.glob("*.py") if not p.stem.startswith("test_")]
        code = """import contextlib, importlib, io, random
before = random.getstate()
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
    for name in MODULES:
        importlib.import_module('examples.serving.' + name)
assert not buffer.getvalue(), buffer.getvalue()
assert random.getstate() == before
""".replace("MODULES", repr(modules))
        p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, "")


if __name__ == "__main__":
    unittest.main()
