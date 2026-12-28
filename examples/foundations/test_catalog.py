"""索引契约与导入副作用检查；逐条CLI由verify独立执行，不隐藏在单测计数里。"""
import ast
import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = Path(__file__).resolve().parent
# 独立列出派发清单，避免“catalog漏了文章，测试仍只遍历剩下记录”的自证循环。
EXPECTED_SOURCES = """foundations/first-steps/foundation-next-token.html
foundations/first-steps/foundation-embedding.html
foundations/first-steps/foundation-softmax.html
algorithm/01-transformer/tokenizer-bpe.html
algorithm/01-transformer/causal-attention.html
foundations/learning-memory/foundation-context.html
foundations/product-decisions/foundation-cost.html
foundations/product-decisions/foundation-evaluation.html
algorithm/01-transformer/cross-entropy-perplexity.html
algorithm/01-transformer/rope-position.html
algorithm/03-pretraining/muon-optimizer.html
foundations/first-steps/foundation-vectors.html
foundations/learning-memory/foundation-gradient.html
foundations/learning-memory/foundation-backprop.html
foundations/learning-memory/foundation-training-inference.html
foundations/learning-memory/foundation-hallucination.html
foundations/product-decisions/foundation-prompt.html
algorithm/03-pretraining/deep-dives/pretraining-data-scaling.html
algorithm/01-transformer/deep-dives/transformer-attention.html
algorithm/01-transformer/norm-residual.html
algorithm/01-transformer/deep-dives/rope-long-context.html
algorithm/01-transformer/swiglu-ffn.html
algorithm/01-transformer/gqa-mqa.html
algorithm/02-architectures/multi-head-latent-attention.html
algorithm/02-architectures/scaling-law.html
algorithm/02-architectures/moe-routing.html
algorithm/02-architectures/deep-dives/moe-routing-expert-parallel.html
algorithm/02-architectures/linear-attention.html
algorithm/02-architectures/gated-delta-net.html
algorithm/03-pretraining/data-mixture.html
algorithm/03-pretraining/adamw.html
algorithm/03-pretraining/deep-dives/optimization-stability.html
algorithm/03-pretraining/lr-token-schedule.html
algorithm/03-pretraining/sequence-packing.html
practice/coding/implement-masked-softmax.html""".splitlines()


def validate_catalog():
    """读本目录JSON数组，断言35篇清单、字段、真实定义与argv一致，返回记录列表。

    每记录为id/source/title/kind/file/argv/focus/expect/note字典；reading的文件、
    定义、预期为空字符串，argv为空列表。只解析源码AST，不导入或执行实验。
    失败抛AssertionError，文件/JSON解析错误直接传播，不写文件或打印。
    """
    rows = json.loads((DIRECTORY/"catalog.json").read_text())
    assert isinstance(rows, list) and len(rows) == len(EXPECTED_SOURCES)
    assert sorted(row["source"] for row in rows) == sorted(EXPECTED_SOURCES)
    assert len({row["id"] for row in rows}) == len(rows)
    for row in rows:
        assert set(row) == {"id", "source", "title", "kind", "file", "argv", "focus", "expect", "note"}
        assert row["id"] == Path(row["source"]).stem
        assert row["title"] and row["note"]
        assert row["kind"] in ("runnable", "shared", "reading")
        if row["kind"] == "reading":
            assert row["file"] == row["focus"] == row["expect"] == "" and row["argv"] == []
            continue
        assert row["file"].startswith("examples/foundations/") and row["file"].endswith(".py")
        path = ROOT/row["file"]
        tree = ast.parse(path.read_text())
        definitions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        assert row["focus"] in definitions, (row["id"], row["focus"])
        assert row["expect"]
        argv = row["argv"]
        assert len(argv) == 5 and argv[:2] == ["python", "-m"] and argv[3] == "--case"
        assert argv[2] == row["file"][:-3].replace("/", ".")
        assert all(isinstance(arg, str) and arg for arg in argv)
    return rows


class CatalogTests(unittest.TestCase):
    """核对目录契约及模块导入无训练/线程/输出副作用，不代替逐命令数值验收。"""
    def test_all_35_source_mappings_and_real_focus(self):
        # 用独立35篇路径清单防止catalog漏项却通过自遍历测试；无返回值。
        validate_catalog()

    def test_declared_reading_and_shared_counts(self):
        # 核对1条reading、0条shared和34个不同非空命令，避免重复挂页凑覆盖。
        rows = validate_catalog()
        self.assertEqual(sum(r["kind"] == "reading" for r in rows), 1)
        self.assertEqual(sum(r["kind"] == "shared" for r in rows), 0)
        self.assertEqual(len({tuple(r["argv"]) for r in rows if r["argv"]}), 34)

    def test_imports_do_not_change_rng_threads_or_print(self):
        # 新Python进程导入8个模块，捕获双流并比较RNG/线程数；返回码须为0。
        # 全新进程，确保不是重复import命中sys.modules而漏掉模块初始化副作用。
        code = '''
import contextlib, importlib, io
import torch
torch.manual_seed(97)
before_rng = torch.random.get_rng_state().clone()
before_threads = torch.get_num_threads()
captured = io.StringIO()
with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
    for module in ("basics", "tokenizer", "attention", "structures", "recurrent", "moe", "pretraining", "optimizers"):
        importlib.import_module("examples.foundations."+module)
assert captured.getvalue() == "", captured.getvalue()
assert torch.equal(before_rng, torch.random.get_rng_state())
assert before_threads == torch.get_num_threads()
'''
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
