"""纯标准库静态资源检查；整合者负责的 ../index.html 允许暂缺。"""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.ids = [], []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        for name in ("href", "src"):
            if name in attrs:
                self.links.append(attrs[name])


def main():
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
