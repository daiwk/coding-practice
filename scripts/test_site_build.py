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


class Text(HTMLParser):
    def __init__(self, value):
        super().__init__()
        self.text = ''
        self.feed(value)
    def handle_data(self, value): self.text += value


class BuildTests(unittest.TestCase):
    def test_runtime_resources_are_distinct_from_source_links(self):
        page = Page()
        page.feed('<a href="https://example.org/lecture">原文</a><script src="local.js"></script><link rel="stylesheet" href="local.css"><img src="plot.png">')
        self.assertEqual(page.resources, ['local.js', 'local.css', 'plot.png'])
        self.assertIn('https://example.org/lecture', page.links)

    def test_relative_url_rewrite(self):
        self.assertEqual(href_for_view('../README.md#标题'),'../README.md.html#标题')
        self.assertEqual(href_for_view('lab.py'),'lab.py.html')
        self.assertEqual(href_for_view('https://example.org/x.md'),'https://example.org/x.md')
        self.assertEqual(href_for_view('index.html?id=F1#review'),'index.html?id=F1#review')

    def test_no_code_sample_rewrite(self):
        self.assertEqual(rewrite('<pre>README.md</pre><a href="a.py">x</a>'),'<pre>README.md</pre><a href="a.py.html">x</a>')
        self.assertEqual(rewrite('<link rel="stylesheet" href="a.css"><a href="a.css">CSS</a>'),
                         '<link rel="stylesheet" href="a.css"><a href="a.css.html">CSS</a>')
        self.assertEqual(rewrite('<script src="app.js"></script><a href="app.js">JS</a>'),
                         '<script src="app.js"></script><a href="app.js.html">JS</a>')

    def test_explicit_reviewed_manifest(self):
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
        for text in ('/'+ 'home/user/private', 'ghp_'+'a'*30, '-----BEGIN PRIVATE KEY-----'):
            self.assertIsNotNone(FORBIDDEN.search(text))
        self.assertIsNone(FORBIDDEN.search('python -m llm_lab.checks'))

    def test_cjk_slug(self):
        self.assertEqual(slug('3. 练习二：最终答案正确，Agent 就好吗？（中高阶）','-'),'3-练习二最终答案正确agent-就好吗中高阶')

    def test_highlight_exact_roundtrip(self):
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
        value = 'import torch\n# 保留制表符\t\nlast'
        rendered = source_code(value, 'python')
        code = rendered.split('<code id="source-code">', 1)[1].split('</code>', 1)[0]
        self.assertEqual(Text(code).text, value)
        self.assertIn('id="L3" data-line="3"', code)
        self.assertNotIn('>3<', code)

    def test_markdown_fences_preserve_heading_and_code_attributes(self):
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
        body = '<pre><code class="language-unregistered-test">&lt;b&gt; &amp;\n</code></pre>'
        self.assertEqual(Text(highlight_blocks(body)).text, '<b> &\n')
        self.assertNotIn('class="k"', highlight_blocks(body))
        body = '<pre><code>import torch\n</code></pre>'
        self.assertEqual(highlight_blocks(body), body)

    def test_profiles_and_run_panel_are_specific(self):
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
        init = run_panel('examples/__init__.py')
        self.assertIn('不是独立实验', init)
        row = dict(id='causal-attention', title='因果注意力', file='examples/foundations/attention.py',
                   python_files=['examples/foundations/_runner.py'])
        panel = run_panel('examples/foundations/_runner.py', [row])
        self.assertIn('topics/causal-attention/', panel)
        self.assertNotIn('#L', panel)
        self.assertNotIn('scripts/build_site.py', panel)

    def test_syntax_palette_contrast(self):
        def luminance(color):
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
