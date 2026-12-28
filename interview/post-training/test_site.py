"""静态站完整性与 Python/JavaScript 数值互操作（Node 缺失时只跳过后者）。"""
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import unittest
from urllib.parse import unquote, urlsplit

from examples import run


ROOT = Path(__file__).parent


class Page(HTMLParser):
    """收集静态HTML元数据，不渲染页面。

    ids/links 是按遇到顺序累积的字符串列表；lang 初始为 None，遇到html
    标签后取其lang属性（仍可能缺失）；viewport 初始False，遇到对应meta
    即置True。重复ID保留供测试发现，不在解析时去重或检查链接目标。
    """

    def __init__(self):
        """初始化HTMLParser和空收集状态，不读文件或访问外网；返回 None。"""
        super().__init__()
        self.ids = []
        self.links = []
        self.lang = None
        self.viewport = False

    def handle_starttag(self, tag, attrs):
        """消费标签名及(属性名,值)对列表，累积id/链接和语言/视口字段；返回 None。"""
        attrs = dict(attrs)
        if 'id' in attrs: self.ids.append(attrs['id'])
        if tag == 'html': self.lang = attrs.get('lang')
        if tag == 'meta' and attrs.get('name') == 'viewport': self.viewport = True
        for key in ('href', 'src'):
            if key in attrs: self.links.append(attrs[key])


class SiteTests(unittest.TestCase):
    """只读页面文件和子进程输出检查可移植性，不保存浏览器或网络连接。"""

    def test_local_links_ids_and_portable_assets(self):
        """解析真实HTML核对中文元信息、唯一ID及本地相对资源，且JS无fetch请求。"""
        page = Page()
        page.feed((ROOT/'index.html').read_text())
        self.assertEqual(page.lang,'zh-CN')
        self.assertTrue(page.viewport)
        self.assertEqual(len(page.ids),len(set(page.ids)))
        for link in page.links:
            url = urlsplit(link)
            if url.scheme: continue
            self.assertFalse(url.path.startswith('/'),link)
            if not url.path:
                self.assertIn(unquote(url.fragment),page.ids)
            elif url.path != '../index.html':  # 整合者提供的上级导航，不伪造文件
                self.assertTrue((ROOT/unquote(url.path)).is_file(),link)
        self.assertNotIn('fetch(', (ROOT/'demo.js').read_text())

    @unittest.skipUnless(shutil.which('node'), 'Node 未安装：网页跨语言验证未运行')
    def test_javascript_matches_python_default_fixture(self):
        """Node重算默认DPO/GRPO各3项指标并与Python比到12位，缺Node时明确跳过。"""
        # 内嵌脚本先传chosen=-2、rejected=-3，再传两奖励/两ratio；只输出两组JSON。
        command = "const d=require('./demo.js');console.log(JSON.stringify({dpo:d.dpo(-2,-3,0,.2),grpo:d.grpo(1,0,1.5,.5,0)}))"
        browser = json.loads(subprocess.check_output(['node','-e',command],cwd=ROOT,text=True))
        python = run()
        for js,py in [('loss','loss'),('margin','margin'),('chosenGrad','chosen_grad')]:
            self.assertAlmostEqual(browser['dpo'][js],python['dpo'][py],places=12)
        for js,py in [('pgLoss','pg_loss'),('sampledK3','sampled_k3'),('clipFraction','clip_fraction')]:
            self.assertAlmostEqual(browser['grpo'][js],python['grpo'][py],places=12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
