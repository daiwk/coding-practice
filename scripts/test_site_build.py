"""Focused invariants for publication and URL rewriting (no ML dependency)."""
import json
from pathlib import Path
import unittest
from html.parser import HTMLParser
import html
import re

import markdown

from build_site import FORBIDDEN, ROOT, VIEW_EXT, href_for_view, rewrite, slug, source_path, run_panel
from example_catalog import EXAMPLES, profile_for
from site_syntax import highlight_blocks, source_code, stylesheet, tokens
from check_site import Page
from topic_site import GPU_FOCUS, gpu_reference
from topic_catalog import locate
import ast


class Text(HTMLParser):
    """把 HTML 片段的可见文本收集到 text，用于检查高亮前后原文不变。"""
    def __init__(self, value):
        """输入 HTML 字符串并立即解析；实体由 HTMLParser 自动解码。"""
        super().__init__()
        self.text = ''
        self.feed(value)
    def handle_data(self, value):
        """按事件顺序累积文本，不把标签或属性混入原文。"""
        self.text += value


class BuildTests(unittest.TestCase):
    """站点发布与阅读器回归；读真实清单，但渲染只在内存中，不构建 _site。"""
    # 测试方法用普通注释而非 docstring，避免改变 unittest -v 的既有输出。
    def test_gpu_links_locate_real_symbols_without_ml_imports(self):
        for ident, (file, symbol) in GPU_FOCUS.items():
            start, _ = locate(ast.parse((ROOT/file).read_text()), symbol)
            rendered = gpu_reference(ident, ROOT, '../../')
            self.assertIn(f'{file}.html#L{start}', rendered)
            self.assertIn('docs/GPU_EXAMPLES.md.html', rendered)
        self.assertEqual(gpu_reference('unrelated', ROOT, ''), '')

    def test_runtime_resources_are_distinct_from_source_links(self):
        # 外部讲义导航可存在，但脚本、样式和图片应另收集为运行资源。
        page = Page()
        page.feed('<a href="https://example.org/lecture">原文</a><script src="local.js"></script><link rel="stylesheet" href="local.css"><img src="plot.png">')
        self.assertEqual(page.resources, ['local.js', 'local.css', 'plot.png'])
        self.assertIn('https://example.org/lecture', page.links)

    def test_relative_url_rewrite(self):
        # 本地源码链接转阅读页，外链、查询串和已有 HTML 锚点保持原样。
        self.assertEqual(href_for_view('../README.md#标题'),'../README.md.html#标题')
        self.assertEqual(href_for_view('lab.py'),'lab.py.html')
        self.assertEqual(href_for_view('https://example.org/x.md'),'https://example.org/x.md')
        self.assertEqual(href_for_view('index.html?id=F1#review'),'index.html?id=F1#review')

    def test_no_code_sample_rewrite(self):
        # 只改 a 的导航地址，不改代码示例文本、stylesheet 或 script 的加载地址。
        self.assertEqual(rewrite('<pre>README.md</pre><a href="a.py">x</a>'),'<pre>README.md</pre><a href="a.py.html">x</a>')
        self.assertEqual(rewrite('<link rel="stylesheet" href="a.css"><a href="a.css">CSS</a>'),
                         '<link rel="stylesheet" href="a.css"><a href="a.css.html">CSS</a>')
        self.assertEqual(rewrite('<script src="app.js"></script><a href="app.js">JS</a>'),
                         '<script src="app.js"></script><a href="app.js.html">JS</a>')

    def test_explicit_reviewed_manifest(self):
        # 核对实际清单唯一、路径安全且无 ZIP/私密文本，并拒绝非规范输入路径。
        files=json.loads((ROOT/'site-manifest.json').read_text())['files']
        self.assertEqual(len(files),len(set(files)))
        self.assertIn('llm_lab/model.py',files)
        self.assertIn('interview/index.html',files)
        self.assertNotIn('coding-practice-portable.zip',files)
        for invalid in (str(ROOT/'README.md'),'chapters/../README.md','./README.md','..\\README.md'):
            with self.assertRaises(AssertionError):
                source_path(invalid)
        for rel in files:
            path=ROOT/rel
            self.assertTrue(path.is_file(),rel)
            self.assertTrue(path.resolve().is_relative_to(ROOT),rel)
            self.assertFalse(path.is_symlink(),rel)
            self.assertFalse(any(p.startswith('.') for p in Path(rel).parts),rel)
            self.assertIn(path.suffix,VIEW_EXT|{'.html','.css','.js','.cjs'},rel)
            self.assertIsNone(FORBIDDEN.search(path.read_text()),rel)

    def test_private_content_guard(self):
        # 敏感路径/令牌/私钥标记应被扫描命中，普通本地运行命令不应误报。
        for text in ('/'+ 'home/user/private', 'ghp_'+'a'*30, '-----BEGIN PRIVATE KEY-----'):
            self.assertIsNotNone(FORBIDDEN.search(text))
        self.assertIsNone(FORBIDDEN.search('python -m llm_lab.checks'))

    def test_cjk_slug(self):
        # 含中文及标点的标题仍生成与旧链接一致的可用锚点。
        self.assertEqual(slug('3. 练习二：最终答案正确，Agent 就好吗？（中高阶）','-'),'3-练习二最终答案正确agent-就好吗中高阶')

    def test_highlight_exact_roundtrip(self):
        # 多语言、未知语言和空串高亮后文本逐字符还原，且 HTML 示例不成为标签。
        samples = [('python', '# 注释\n\tprint("<script>&\\n")\n\n'),
                   ('bash', 'echo "$PWD" && test 1 -lt 2\n'), ('json', '{"x": [1, true]}\n'),
                   ('toml', '[project]\nname = "中文"'), ('javascript', 'const x = "<&>";\n'),
                   ('css', 'a {color: red}\n'), ('text', '<img src=x onerror=alert(1)>\t\n'),
                   ('never-a-known-language', '<script>alert(1)</script>\n'), ('python', '')]
        for language, value in samples:
            with self.subTest(language=language, value=value):
                rendered = '\n'.join(tokens(value, language))
                self.assertEqual(Text(rendered).text, value)
                self.assertNotIn('<script>', rendered)
                if language not in ('text', 'never-a-known-language') and value:
                    self.assertIn('<span class=', rendered)

    def test_line_anchors_not_in_source_text(self):
        # 带 tab 的三行源码有 L3 锚点，行号不进入复制用的纯文本。
        value = 'import torch\n# 保留制表符\t\nlast'
        rendered = source_code(value, 'python')
        code = rendered.split('<code id="source-code">', 1)[1].split('</code>', 1)[0]
        self.assertEqual(Text(code).text, value)
        self.assertIn('id="L3" data-line="3"', code)
        self.assertNotIn('>3<', code)

    def test_markdown_fences_preserve_heading_and_code_attributes(self):
        # Markdown 中文标题、代码块属性和原始文本在二次高亮后均保留。
        body = markdown.markdown('# 标题\n\n```python\nprint("<script>")\n```', extensions=['toc', 'fenced_code'],
                                 extension_configs={'toc': {'slugify': slug}})
        result = highlight_blocks(body)
        self.assertIn('id="标题"', result)
        self.assertIn('class="language-python"', result)
        self.assertIn('class="nb"', result)
        self.assertNotIn('<script>', result)
        before = '<pre id="old-anchor"><code id="old-code" class="language-bash">echo &quot;&lt;&amp;&gt;&quot;\n</code></pre>'
        after = highlight_blocks(before)
        self.assertIn('id="old-anchor"', after)
        self.assertIn('id="old-code"', after)
        self.assertEqual(Text(before).text, Text(after).text)

    def test_unknown_and_unmarked_not_guessed(self):
        # 未知语言安全按纯文本显示，没有语言标记的代码块完全不猜测或改写。
        body = '<pre><code class="language-unregistered-test">&lt;b&gt; &amp;\n</code></pre>'
        self.assertEqual(Text(highlight_blocks(body)).text, '<b> &\n')
        self.assertNotIn('class="k"', highlight_blocks(body))
        body = '<pre><code>import torch\n</code></pre>'
        self.assertEqual(highlight_blocks(body), body)

    def test_profiles_and_run_panel_are_specific(self):
        # 真实白名单文件匹配已知运行者，专题面板使用记录的命令、来源和精确行号。
        self.assertEqual(profile_for('llm_lab/model.py'), 'attention')
        self.assertEqual(profile_for('interview/post-training/losses.py'), 'post-losses')
        self.assertEqual(profile_for('llm_lab/distributed.py'), 'train')
        self.assertEqual(profile_for('configs/smoke.json'), 'train')
        self.assertNotEqual(profile_for('llm_lab/retrieval.py'), profile_for('llm_lab/attention.py'))
        for rel in json.loads((ROOT/'site-manifest.json').read_text())['files']:
            if Path(rel).suffix in VIEW_EXT - {'.md'}:
                self.assertIn(profile_for(rel), EXAMPLES)
                if rel == 'examples/interview_cases.py':
                    self.assertIn('python -m examples.interview_cases --case sql', run_panel(rel))
                    self.assertIn('interview/GUIDE.md.html', run_panel(rel))
                else:
                    self.assertIn('docs/RUNNING.md.html', run_panel(rel))
        panel = run_panel('llm_lab/attention.py')
        self.assertIn('python -m llm_lab.attention --device cpu', panel)
        self.assertIn('../chapters/b01_attention/README.md.html', panel)
        row = dict(id='causal-attention', title='因果注意力与 QKV', file='llm_lab/attention.py',
                   origin='https://example.org/causal-attention.html', start=5, end=12, focus='main',
                   argv=['python', '-m', 'llm_lab.attention', '--device', 'cpu'], expect='passed', note='数值测试')
        panel = run_panel(row['file'], [row])
        self.assertIn('../topics/causal-attention/', panel)
        self.assertIn('https://example.org/causal-attention.html', panel)
        self.assertIn('href="#L5"', panel)
        self.assertIn('python -m llm_lab.attention --device cpu', panel)

    def test_example_dependency_panels_do_not_invent_cli_or_line_numbers(self):
        # 包标记和共用依赖只引导到实际专题，不伪造独立命令或 #L 定位。
        init = run_panel('examples/__init__.py')
        self.assertIn('不是独立实验', init)
        row = dict(id='causal-attention', title='因果注意力', file='examples/foundations/attention.py',
                   python_files=['examples/foundations/_runner.py'])
        panel = run_panel('examples/foundations/_runner.py', [row])
        self.assertIn('topics/causal-attention/', panel)
        self.assertNotIn('#L', panel)
        self.assertNotIn('scripts/build_site.py', panel)

    def test_syntax_palette_contrast(self):
        # 检查生成 CSS 的每种 token 前景与背景对比度不低于 WCAG AA 的 4.5。
        def luminance(color):
            """将 #RRGGBB 的 sRGB 通道线性化，再加权成范围 [0,1] 的相对亮度。"""
            rgb = [int(color[i:i+2], 16)/255 for i in (1, 3, 5)]
            linear = [x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4 for x in rgb]
            return sum(x*y for x, y in zip(linear, (.2126, .7152, .0722)))
        background = luminance('#f0f0f0')
        colors = re.findall(r'(?<!background-)color:\s*(#[0-9a-fA-F]{6})', stylesheet())
        self.assertTrue(colors)
        for color in colors:
            foreground = luminance(color)
            self.assertGreaterEqual((max(background, foreground)+.05)/(min(background, foreground)+.05), 4.5, color)


if __name__=='__main__':
    unittest.main(verbosity=2)
