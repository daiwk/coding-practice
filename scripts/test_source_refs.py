"""静态引用回归：只解析内存文本，不加载示例或第三方依赖。"""
import unittest
import ast
import json
from html.parser import HTMLParser

from source_refs import References, related_panel
from site_syntax import source_code


class CodeText(HTMLParser):
    """只收集源码 code 的文本，排除外部工具与清单。"""
    def __init__(self, value):
        super().__init__()
        self.inside = False
        self.text = ''
        self.feed(value)

    def handle_starttag(self, tag, attrs):
        if tag == 'code' and dict(attrs).get('id') == 'source-code':
            self.inside = True

    def handle_endtag(self, tag):
        if tag == 'code':
            self.inside = False

    def handle_data(self, value):
        if self.inside:
            self.text += value


class ReferenceTests(unittest.TestCase):
    def index(self, text, extras=None):
        files = {'pkg/__init__.py': '', 'pkg/impl.py': 'class Thing:\n    pass\n\ndef work():\n    pass\n',
                 'pkg/demo.py': text, 'pkg/export.py': 'from .impl import Thing as Public\n'}
        files.update(extras or {})
        index = References(files)
        links, related = index.links('pkg/demo.py')
        return index, links, related

    def uses(self, text, extras=None):
        _, links, _ = self.index(text, extras)
        return [(text[a:b], line, target.file, target.symbol) for a, b, target, line in links]

    def test_imports_aliases_unicode_and_exact_text(self):
        text = 'from .impl import (\n Thing as T,\n work,\n)\n中文 = T()\nwork()\n# Thing work\ns = "T work"\n'
        _, links, related = self.index(text)
        self.assertEqual({target.symbol for target, _ in related}, {'Thing', 'work'})
        self.assertIn(('T', 5, 'pkg/impl.py', 'Thing'), self.uses(text))
        self.assertFalse(any(line > 6 for _, line, _, _ in self.uses(text)))
        rendered = source_code(text, 'python', links, 'pkg/demo.py')
        self.assertEqual(CodeText(rendered).text, text)
        self.assertIn('impl.py.html#L1', rendered)
        self.assertIn('impl.py.html#L4', related_panel('pkg/demo.py', related))

    def test_modules_reexports_and_relative_levels(self):
        text = 'import pkg.impl as mod\nfrom pkg import impl\nfrom .export import Public\nmod.Thing()\nimpl.work()\nPublic()\n'
        uses = self.uses(text)
        self.assertIn(('Thing', 4, 'pkg/impl.py', 'Thing'), uses)
        self.assertIn(('work', 5, 'pkg/impl.py', 'work'), uses)
        self.assertIn(('Public', 6, 'pkg/impl.py', 'Thing'), uses)
        files = {'pkg/sub/demo.py': 'from ..impl import Thing\nThing()\n',
                 'pkg/impl.py': 'class Thing: pass\n'}
        self.assertEqual(References(files).links('pkg/sub/demo.py')[0][-1][2].file, 'pkg/impl.py')

    def test_shadowing_and_unknowns(self):
        text = '''from .impl import Thing, work
import math
import torch
def a(Thing):
    Thing()
def b():
    work()
    work = lambda: None
    work()
def c():
    Thing()
math.sqrt(2)
torch.Thing()
obj.Thing()
"Thing()"
# Thing()
'''
        uses = self.uses(text)
        self.assertEqual([(name, line) for name, line, _, _ in uses if line > 3], [('Thing', 11)])

    def test_scope_comprehension_lambda_exception_pattern_and_class(self):
        text = '''from .impl import Thing
xs = [Thing() for Thing in ()]
ys = [Thing() for x in ()]
f = lambda Thing: Thing()
class C:
    Thing = 1
    value = Thing
    def method(self):
        return Thing()
def local():
    try: pass
    except Exception as Thing: pass
    Thing()
def pattern(x):
    match x:
        case {'x': Thing}: pass
    Thing()
'''
        uses = self.uses(text)
        self.assertEqual([line for name, line, _, symbol in uses if line > 1 and symbol == 'Thing'], [3, 9])

    def test_ambiguous_conditional_global_mutation_cycle_and_external(self):
        for text in ['from .impl import Thing\nThing = other\nThing()\n',
                     'if flag:\n from .impl import Thing\nThing()\n',
                     'from .impl import Thing\ndef f():\n global Thing\n Thing()\n',
                     'import pkg.impl as m\nm.Thing = other\nm.Thing()\n']:
            uses = self.uses(text)
            self.assertFalse(any(line == len(text.splitlines()) for _, line, _, _ in uses))
        text = 'from math import sqrt\nfrom torch import Tensor\nfrom .loop import Missing\nsqrt(2)\nTensor()\nMissing()\n'
        self.assertEqual(self.uses(text, {'pkg/loop.py': 'from .loop import Missing\n'}), [])

    def test_real_screenshot_six_symbols_and_callsite(self):
        from build_site import ROOT
        files = {str(p.relative_to(ROOT)): p.read_text() for folder in ('examples/foundations', 'llm_lab', 'interview/foundations')
                 for p in (ROOT/folder).glob('*.py')}
        index = References(files)
        links, related = index.links('examples/foundations/structures.py')
        self.assertEqual({t.symbol for t, _ in related}, {'Block', 'ModelConfig', 'RMSNorm', 'rotate', 'visible_mask', 'run'})
        self.assertTrue(any(line == 20 and t.symbol == 'RMSNorm' for _, _, t, line in links))
        self.assertTrue(all(t.file in files for _, _, t, _ in links))
        from topic_catalog import load
        from topic_site import topic
        rows, _, _ = load()
        row = next(row for row in rows if row['file'] == 'examples/foundations/structures.py')
        page = topic(row, rows, ROOT, index)
        self.assertIn('related-implementations', page)
        rms = next(target for target, _ in related if target.symbol == 'RMSNorm')
        self.assertIn(f'../../{rms.file}.html#L{rms.line}', page)
        self.assertEqual(CodeText(page).text, files[row['file']])

    def test_local_imports_same_names_and_deduplication(self):
        text = '''from .impl import Thing as A
from .impl import Thing as B
from .other import Thing
def f():
    from .impl import work as action
    action()
A()
B()
Thing()
'''
        _, _, related = self.index(text, {'pkg/other.py': 'class Thing: pass\n'})
        self.assertEqual(len(related), 3)
        uses = self.uses(text, {'pkg/other.py': 'class Thing: pass\n'})
        self.assertIn(('action', 6, 'pkg/impl.py', 'work'), uses)
        self.assertIn(('Thing', 9, 'pkg/other.py', 'Thing'), uses)

    def test_class_comprehension_and_defaults_have_distinct_scopes(self):
        text = '''from .impl import Thing
class C:
    Thing = 1
    values = [Thing() for x in ()]
    def f(self, x=Thing):
        return Thing()
'''
        self.assertEqual([line for _, line, _, symbol in self.uses(text) if line > 1 and symbol == 'Thing'], [4, 6])

    def test_unpublished_invalid_and_same_file_definitions(self):
        text = 'from absent import Thing\ndef local(): pass\nlocal()\nThing()\n'
        self.assertEqual(self.uses(text), [('local', 3, 'pkg/demo.py', 'local')])
        self.assertEqual(References({'bad.py': 'not valid python!'}).links('bad.py'), ([], []))
        # 名字相同不够，动态实例 / 方法 / 字符串属性都不能推断为模块定义。
        text = 'from .impl import Thing\nx = Thing()\nx.work()\ngetattr(x, "work")()\n'
        self.assertEqual([name for name, line, _, _ in self.uses(text) if line > 1], ['Thing'])

    def test_all_published_targets_match_actual_ast_definitions(self):
        from build_site import ROOT
        from topic_catalog import load
        rows, _, _ = load()
        paths = set(json.loads((ROOT/'site-manifest.json').read_text())['files'])
        paths.update(path for row in rows for path in row['python_files'])
        files = {path: (ROOT/path).read_text() for path in paths if path.endswith('.py')}
        index = References(files)
        definitions = {path: {(node.lineno, node.name) for node in ast.walk(tree)
                              if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
                       for path, tree in index.trees.items()}
        checked = 0
        for path in files:
            links, related = index.links(path)
            self.assertEqual(len(related), len({target for target, _ in related}))
            for start, end, target, origin in links:
                self.assertLess(start, end)
                self.assertNotIn('\n', files[path][start:end])
                self.assertGreater(origin, 0)
                self.assertIn(target.file, files)
                if target.symbol:
                    self.assertIn((target.line, target.symbol), definitions[target.file])
                    checked += 1
        self.assertGreater(checked, 100)


if __name__ == '__main__':
    unittest.main()
