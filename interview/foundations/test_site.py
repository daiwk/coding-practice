"""静态入口/相对链接契约；不冒充真实浏览器端到端测试。"""
from html.parser import HTMLParser
from pathlib import Path
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parent


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids, self.links, self.scripts, self.metas = [], [], [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs: self.ids.append(attrs["id"])
        if "href" in attrs: self.links.append(attrs["href"])
        if "src" in attrs: self.links.append(attrs["src"])
        if tag == "script": self.scripts.append(attrs.get("src", ""))
        if tag == "meta": self.metas.append(attrs)


class StaticSiteContracts(unittest.TestCase):
    def setUp(self):
        self.page = Page((ROOT / "index.html").read_text())

    def test_relative_links_and_anchors(self):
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
        self.assertEqual(len(self.page.ids), len(set(self.page.ids)))
        self.assertTrue(any(m.get("name") == "viewport" for m in self.page.metas))
        self.assertEqual(self.page.scripts, ["demo.js", "page.js"])
        for script in self.page.scripts:
            text = (ROOT / script).read_text()
            for forbidden in ("fetch(", "XMLHttpRequest", "localStorage", "eval("):
                self.assertNotIn(forbidden, text)
        self.assertNotIn("@import", (ROOT / "style.css").read_text())

    def test_expected_interactive_controls_exist(self):
        expected = {"offset", "chunk", "wrong-offset", "empty-row", "isolate", "boundary",
                    "count-one", "count-two", "quiz", "quiz-result", "cache-mask", "pack-mask"}
        self.assertTrue(expected.issubset(self.page.ids))


if __name__ == "__main__":
    unittest.main(verbosity=2)
