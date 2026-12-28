"""Focused invariants for publication and URL rewriting (no ML dependency)."""
import json
from pathlib import Path
import unittest

from build_site import FORBIDDEN, ROOT, VIEW_EXT, href_for_view, rewrite, slug, source_path


class BuildTests(unittest.TestCase):
    def test_relative_url_rewrite(self):
        self.assertEqual(href_for_view('../README.md#标题'),'../README.md.html#标题')
        self.assertEqual(href_for_view('lab.py'),'lab.py.html')
        self.assertEqual(href_for_view('https://example.org/x.md'),'https://example.org/x.md')
        self.assertEqual(href_for_view('index.html?id=F1#review'),'index.html?id=F1#review')

    def test_no_code_sample_rewrite(self):
        self.assertEqual(rewrite('<pre>README.md</pre><a href="a.py">x</a>'),'<pre>README.md</pre><a href="a.py.html">x</a>')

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


if __name__=='__main__':
    unittest.main(verbosity=2)
