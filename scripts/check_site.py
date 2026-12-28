"""Check the actual Pages output, including subpath safety and local anchors."""
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.ids, self.root, self.viewport = [], set(), False, False
        self.stack = []
        self.in_source = False
        self.source_text = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'code' and a.get('id') == 'source-code':
            self.in_source = True
            self.source_text = ''
        if 'id' in a:
            assert a['id'] not in self.ids, ('duplicate id',a['id'])
            self.ids.add(a['id'])
        if tag == 'html': self.root = a.get('lang') == 'zh-CN'
        if tag == 'meta' and a.get('name') == 'viewport': self.viewport = True
        for attr in ('href','src'):
            if attr in a: self.links.append(a[attr])
        if tag not in {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag == 'code': self.in_source = False
        assert self.stack and self.stack[-1] == tag, ('unbalanced HTML',tag,self.stack)
        self.stack.pop()

    def handle_data(self, value):
        if self.in_source: self.source_text += value


def check(output):
    pages = {}
    for path in output.rglob('*.html'):
        page = Page(); page.feed(path.read_text()); pages[path.resolve()] = page
        assert page.root and page.viewport, path
        assert not page.stack, (path,page.stack)
    checked = 0
    for path, page in pages.items():
        if page.source_text is not None:
            raw = Path(str(path)[:-5])
            assert raw.is_file() and page.source_text == raw.read_text(), ('source roundtrip mismatch', path)
        for url in page.links:
            parsed = urlsplit(url)
            if parsed.scheme or parsed.netloc:
                assert parsed.scheme in ('https','http','mailto'), (path,url)
                continue
            assert not parsed.path.startswith('/'), ('root-relative path breaks Pages prefix',path,url)
            target = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            assert target.is_relative_to(output.resolve()), (path,url)
            if target.is_dir(): target = target / 'index.html'
            assert target.is_file(), ('missing asset',str(path.relative_to(output)),url)
            if parsed.fragment and target in pages:
                assert unquote(parsed.fragment) in pages[target].ids, ('missing anchor',str(path.relative_to(output)),url)
            checked += 1
    # Dynamic links are data-driven, so inspect every catalog item too.
    import runpy
    catalog = runpy.run_path(str(ROOT/'scripts/generate_catalog.py'))['catalog']()
    assert len(catalog)==32 and len({x['id'] for x in catalog})==32
    for item in catalog:
        for field in ('doc','code','lab'):
            url = item[field]
            if not url: continue
            parsed = urlsplit(url)
            target = (output/'interview'/parsed.path).resolve()
            if target.suffix in ('.md','.py'): target=Path(str(target)+'.html')
            assert target.is_file(), (item['id'],url)
            if parsed.fragment: assert unquote(parsed.fragment) in pages[target].ids, (item['id'],url)
    manifest = json.loads((output/'asset-manifest.json').read_text())
    actual = {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}
    assert actual == set(manifest['sha256']) | {'.nojekyll','asset-manifest.json'}
    for rel, digest in manifest['sha256'].items():
        assert hashlib.sha256((output/rel).read_bytes()).hexdigest() == digest, ('asset integrity mismatch',rel)
    assert not any(p.endswith(('.zip','.pt','.env')) or '/.git/' in p for p in actual)
    for css in output.rglob('*.css'):
        for url in re.findall(r'url\([\"\']?([^\)\"\']+)',css.read_text()):
            assert not url.startswith(('/','http','data:')), (css,url)
            assert (css.parent/url).is_file(), (css,url)
    print(f'PASS {len(pages)} HTML pages, {checked} local links/anchors, 32 dynamic records, {len(actual)} allowlisted files; /coding-practice/ safe')


if __name__ == '__main__':
    check(ROOT/'_site')
