"""静态入口/相对链接契约；不冒充真实浏览器端到端测试。"""
from html.parser import HTMLParser
from pathlib import Path
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parent


class Page(HTMLParser):
    """静态HTML收集器；字段分别记录id、href/src、脚本src和meta属性，不运行JS。"""
    def __init__(self, text):
        """接收HTML字符串并立即解析，四个列表保存扫描结果；不访问网络。"""
        super().__init__()
        self.ids, self.links, self.scripts, self.metas = [], [], [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        """解析器回调：tag为标签名，attrs为属性对列表；向对应字段追加，返回None。"""
        attrs = dict(attrs)
        if "id" in attrs: self.ids.append(attrs["id"])
        if "href" in attrs: self.links.append(attrs["href"])
        if "src" in attrs: self.links.append(attrs["src"])
        if tag == "script": self.scripts.append(attrs.get("src", ""))
        if tag == "meta": self.metas.append(attrs)


class StaticSiteContracts(unittest.TestCase):
    """验证静态入口可移植性与交互控件存在，不代替浏览器实际事件测试。"""
    def setUp(self):
        """每例读取同目录index.html并建Page，不产生站点文件。"""
        self.page = Page((ROOT / "index.html").read_text())

    def test_relative_links_and_anchors(self):
        # 外链须HTTPS，内链须兼容子路径并命中本地文件或本页锚点。
        for link in self.page.links:
            with self.subTest(link=link):
                parsed = urlsplit(link)
                if parsed.scheme:
                    self.assertEqual(parsed.scheme, "https")
                    continue
                self.assertFalse(parsed.path.startswith("/"), "root absolute link breaks Pages subpath")
                if not parsed.path:
                    self.assertIn(parsed.fragment, self.page.ids)
                elif parsed.path == "../index.html":
                    pass  # 任务约定：整合者负责提供父方向入口，不创建占位文件。
                else:
                    self.assertTrue((ROOT / unquote(parsed.path)).is_file())

    def test_local_assets_mobile_and_unique_ids(self):
        # 核对id唯一、viewport和脚本顺序，拒绝脚本中的联网/存储/动态执行入口。
        self.assertEqual(len(self.page.ids), len(set(self.page.ids)))
        self.assertTrue(any(m.get("name") == "viewport" for m in self.page.metas))
        self.assertEqual(self.page.scripts, ["demo.js", "page.js"])
        for script in self.page.scripts:
            text = (ROOT / script).read_text()
            for forbidden in ("fetch(", "XMLHttpRequest", "localStorage", "eval("):
                self.assertNotIn(forbidden, text)
        self.assertNotIn("@import", (ROOT / "style.css").read_text())

    def test_expected_interactive_controls_exist(self):
        # 确认JS依赖的选择器id都在HTML中，避免脚本绑定到不存在的元素。
        expected = {"offset", "chunk", "wrong-offset", "empty-row", "isolate", "boundary",
                    "count-one", "count-two", "quiz", "quiz-result", "cache-mask", "pack-mask"}
        self.assertTrue(expected.issubset(self.page.ids))


if __name__ == "__main__":
    unittest.main(verbosity=2)
