"""Check the actual Pages output, including subpath safety and local anchors."""
from html.parser import HTMLParser
import html
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class Page(HTMLParser):
    """检查单页的结构与链接，并提取源码纯文本，不执行脚本。

    links 收集 href/src，resources 只收集运行资源，ids 用来查重复和锚点；
    stack 检查非空元素的闭合顺序。source_path 来自专题 main，source_text
    为 None 或源码区累计文本，in_source 标记当前是否位于该 code 内。
    """
    def __init__(self):
        """初始化空收集器；root/viewport 分别记录中文 lang 和视口声明是否存在。"""
        super().__init__()
        self.links, self.ids, self.root, self.viewport = [], set(), False, False
        self.resources = []
        self.stack = []
        self.in_source = False
        self.source_text = None
        self.source_path = None

    def handle_starttag(self, tag, attrs):
        """记录链接、资源与 ID，进入源码区并压栈；重复 ID 当场触发断言。"""
        a = dict(attrs)
        if tag == 'main' and 'data-source-path' in a:
            self.source_path = a['data-source-path']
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
        if tag in {'script', 'img', 'iframe', 'source', 'audio', 'video'} and 'src' in a:
            self.resources.append(a['src'])
        if tag == 'link' and 'stylesheet' in a.get('rel', '').split() and 'href' in a:
            self.resources.append(a['href'])
        if tag not in {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        """退出源码区并校验结束标签与栈顶相符；不闭合/错序结构触发断言。"""
        if tag == 'code': self.in_source = False
        assert self.stack and self.stack[-1] == tag, ('unbalanced HTML',tag,self.stack)
        self.stack.pop()

    def handle_data(self, value):
        """仅在源码 code 内累积已解实体的文本，用于与原文件逐字符比较。"""
        if self.in_source: self.source_text += value


def check(output):
    """只读检查 output 生成站点，打印统计，成功返回 None；失败抛出异常。

    output 是 _site 的 Path：核对 HTML 结构、相对链接/锚点、离线运行资源、
    源码原文、catalog 映射及资产清单 SHA256，并排除归档与私密文件。
    不访问外站、不运行教学示例；只运行本仓库旧目录生成器以取得期望记录。
    """
    pages = {}
    for path in output.rglob('*.html'):
        page = Page(); page.feed(path.read_text()); pages[path.resolve()] = page
        assert page.root and page.viewport, path
        assert not page.stack, (path,page.stack)
    checked = 0
    for path, page in pages.items():
        for url in page.resources:
            parsed = urlsplit(url)
            assert not parsed.scheme and not parsed.netloc, ('external runtime resource', path, url)
        if page.source_text is not None:
            # 普通阅读页去掉末尾 .html 即是原文件；专题则用显式的相对 source_path。
            raw = (path.parent / page.source_path).resolve() if page.source_path else Path(str(path)[:-5])
            assert raw.is_relative_to(output.resolve()), ('outside raw source', path)
            assert raw.is_file() and page.source_text == raw.read_text(), ('source roundtrip mismatch', path)
        for url in page.links:
            parsed = urlsplit(url)
            if parsed.scheme or parsed.netloc:
                assert parsed.scheme in ('https','http','mailto'), (path,url)
                continue
            # 不能用 /assets 这样的站根地址：Pages 实际部署在 /coding-practice/ 下。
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
    assert catalog and len({x['id'] for x in catalog}) == len(catalog)
    for item in catalog:
        for field in ('doc','code','lab'):
            url = item[field]
            if not url: continue
            parsed = urlsplit(url)
            target = (output/'interview'/parsed.path).resolve()
            if target.suffix in ('.md','.py'): target=Path(str(target)+'.html')
            assert target.is_file(), (item['id'],url)
            if parsed.fragment: assert unquote(parsed.fragment) in pages[target].ids, (item['id'],url)
    # Check the same validated data that powers CLI and static topic generation.
    from topic_catalog import load, mapping
    topics, missing, index = load()
    actual_map = json.loads((output / 'topic-map.json').read_text())
    assert actual_map == mapping(topics, missing, index), 'topic map drift'
    assert {p.parent.name for p in output.glob('topics/*/index.html')} == {r['id'] for r in topics}, 'missing/extra topic page'
    for row in topics:
        page = (output / f'topics/{row["id"]}/index.html').resolve()
        text = page.read_text()
        assert row['origin'] in pages[page].links, ('missing original source backlink', row['id'])
        if row['file']:
            assert f'L{row["start"]}' in pages[page].ids and f'L{row["end"]}' in pages[page].ids, ('focus span missing', row['id'])
            assert pages[page].source_text == (ROOT / row['file']).read_text(), ('topic source drift', row['id'])
            assert 'run-example' in pages[page].ids and 'source-code' in pages[page].ids
        else:
            assert pages[page].source_text is None and row['note'] in html.unescape(text)
        for homepage in (output / 'index.html', output / 'interview/index.html'):
            assert f'data-topic="{row["id"]}"' in homepage.read_text(), ('missing static directory record', row['id'])
    manifest = json.loads((output/'asset-manifest.json').read_text())
    # 集合相等同时抓漏发与多发；摘要再检查同名文件内容，清单自身与 .nojekyll 特列。
    actual = {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}
    assert actual == set(manifest['sha256']) | {'.nojekyll','asset-manifest.json'}
    for rel, digest in manifest['sha256'].items():
        assert hashlib.sha256((output/rel).read_bytes()).hexdigest() == digest, ('asset integrity mismatch',rel)
    assert not any(p.endswith(('.zip','.pt','.env')) or '/.git/' in p for p in actual)
    for css in output.rglob('*.css'):
        for url in re.findall(r'url\([\"\']?([^\)\"\']+)',css.read_text()):
            assert not url.startswith(('/','http','data:')), (css,url)
            assert (css.parent/url).is_file(), (css,url)
    print(f'PASS {len(pages)} HTML pages, {checked} local links/anchors, {len(topics)} topics + {len(catalog)} preserved legacy records, {len(actual)} reviewed files; /coding-practice/ safe')


if __name__ == '__main__':
    check(ROOT/'_site')
