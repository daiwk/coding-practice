"""纯标准库静态资源检查；整合者负责的 ../index.html 允许暂缺。"""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    """只收集HTML的id与href/src字符串：ids/links按文档出现顺序保存，不访问资源。"""

    def __init__(self):
        """初始化HTMLParser及两个空列表，交由feed逐标签填入。"""
        super().__init__()
        self.links, self.ids = [], []

    def handle_starttag(self, tag, attrs):
        """接收标签名与属性对列表，收集id/链接；不校验目标、不执行脚本，返回None。"""
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        for name in ("href", "src"):
            if name in attrs:
                self.links.append(attrs[name])


def main():
    """解析相邻index.html，断言id唯一、页内锚点存在及相对本地资源存在。

    无参数，跳过外链探测及整合者的../index.html，打印检查数量和边界说明；
    缺本地目标或以/开头的非子路径安全链接抛AssertionError，不修改HTML。
    """
    root = Path(__file__).resolve().parent
    page = Page()
    page.feed((root / "index.html").read_text(encoding="utf-8"))
    assert len(page.ids) == len(set(page.ids)), "duplicate HTML id"
    checked = 0
    for link in page.links:
        u = urlsplit(link)
        if u.scheme or u.netloc:
            continue
        assert not u.path.startswith("/"), f"not subpath-safe: {link}"
        if u.path == "../index.html":
            continue  # 由整合者提供。
        if not u.path:
            assert unquote(u.fragment) in page.ids, f"missing fragment: {link}"
        else:
            assert (root / unquote(u.path)).is_file(), f"missing local resource: {link}"
        checked += 1
    print(f"PASS: {checked} local links/resources; unique IDs; relative subpath-safe URLs")
    print("NOTE: ../index.html is an integrator-owned link; external URLs are not probed")


if __name__ == "__main__":
    main()
