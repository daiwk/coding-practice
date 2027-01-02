"""Build an allowlisted static site. Never copy the repository wholesale.

Source paths are explicit in site-manifest.json. Output is fixed at _site/;
existing output is refused (use a fresh checkout or clean it deliberately).
"""
import hashlib
import html
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit, urlunsplit

import markdown
from example_catalog import EXAMPLES, SETUP, profile_for
from site_syntax import LANGUAGES, highlight_blocks, source_code, stylesheet
from source_refs import References, related_panel
from topic_catalog import command, load as load_topics
from topic_site import artifacts, rope_reference
from generate_catalog import catalog as legacy_catalog

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_site"
VIEW_EXT = {".md", ".py", ".sh", ".json", ".jsonl", ".toml", ".txt", ".js", ".cjs", ".css"}
FORBIDDEN = re.compile(r"/(?:home|opt|mnt|root|Users|tmp)/|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{24,}")


def slug(text, separator):
    """为 Markdown 标题生成小写锚点字符串；保留中文，去标点，空白换 separator。"""
    return re.sub(r"\s", separator, re.sub(r"[^\w\-\s]", "", text.lower())).strip(separator)


def href_for_view(url):
    """将本地文本文件链接加 .html，保留查询/锚点；外链和纯锚点原样返回。"""
    parsed = urlsplit(url)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return url
    path = unquote(parsed.path)
    if Path(path).suffix in VIEW_EXT:
        path += ".html"
    return urlunsplit(("", "", path, parsed.query, parsed.fragment))


def rewrite(text):
    """只改 HTML 的 a[href] 导航为阅读页链接，返回字符串，不改运行资源地址。"""
    def attr(m):
        """处理一个正则匹配：属性先解实体再改 URL，最后转义并保留原引号。"""
        return m[1] + m[2] + html.escape(href_for_view(html.unescape(m[3])), quote=True) + m[2]
    # Only navigation links, never <link rel=stylesheet> / runtime resources.
    return re.sub(r"(<a\b[^>]*?\bhref\s*=\s*)([\"'])(.*?)(?:\2)", attr, text, flags=re.IGNORECASE)


def source_path(rel):
    """将白名单中的仓库相对路径变为真实文件 Path；非法或链接路径触发断言。

    禁止绝对路径、..、隐藏分量及符号链接，避免发布目录越界或覆盖源码。
    只检查文件和祖先，不读取内容。
    """
    # Absolute manifest entries could otherwise make OUT / rel overwrite a source.
    assert isinstance(rel, str), "manifest path must be a string"
    path = Path(rel)
    assert not path.is_absolute() and '..' not in path.parts and '\\' not in rel, rel
    assert rel == path.as_posix() and not any(part.startswith('.') for part in path.parts), rel
    source = ROOT / path
    assert not any(p.is_symlink() for p in [source, *source.parents]), rel
    assert source.is_file() and source.resolve().is_relative_to(ROOT), rel
    return source


def wrapper(rel, body, raw):
    """用导航和本地资源包装已渲染 body，返回完整阅读页 HTML 字符串。

    rel 是仓库相对源文件名；阅读页与原文件同目录，raw 只取文件名作下载链接。
    每层子目录增加一个 ../；body 是可信生成的 HTML，不在这里整段转义。
    """
    depth = len(Path(rel).parts) - 1
    prefix = "../" * depth
    title = html.escape(rel)
    raw_url = html.escape(Path(raw).name)
    return f'''<!doctype html>
<html lang="zh-CN" data-built="true"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} · Coding Practice</title><link rel="stylesheet" href="{prefix}assets/directory.css"><link rel="stylesheet" href="{prefix}interview/assets/syntax.css"><script defer src="{prefix}interview/assets/code-reader.js"></script></head><body><a class="skip" href="#main">跳到正文</a><nav class="lab-shell" aria-label="全站导航"><a class="shell-title" href="{prefix}index.html">coding-practice</a><a href="{prefix}index.html#library">知识点代码</a><a href="{prefix}interview/GUIDE.md.html">运行说明</a><a href="https://daiwk.github.io/collections/learning/llm-interview/index.html">知识主站 ↗</a><a href="{raw_url}" download>下载原始文件</a></nav><main id="main" class="doc-page"><p class="breadcrumb">文件 / {title}</p>{rope_reference(rel, ROOT, prefix)}{body}<footer><a href="{prefix}index.html">返回代码目录</a> · 下载代码后在本地按说明运行，不在浏览器执行。</footer></main></body></html>'''


def run_panel(rel, topics=()):
    """按仓库相对文件名生成运行说明 HTML，不执行其中命令。

    topics 是 load 返回的记录序列：优先展示本文件的真实 argv、符号和行号；
    包标记与闭包依赖只链接调用专题，不捏造 CLI。社招入口单独列 case，
    其余旧文件回退到 example_catalog 的已知运行配置。相对链接从源文件目录起算。
    """
    prefix = '../' * (len(Path(rel).parts) - 1)
    if rel == 'examples/interview_cases.py':
        from social_report import load_social
        entries = ''.join(f'''<li><a href="{prefix}docs/SOCIAL_INTERVIEW.md.html#{row['id']}">{html.escape(row['title'])}</a><pre><code class="language-bash">python -m examples.interview_cases --case {row['case']}</code></pre><p>预期：{html.escape(row['expect'])}</p><p><a href="https://daiwk.github.io/collections/learning/llm-interview/{row['source']}">返回准确原题 ↗</a></p></li>''' for row in load_social() if row['case'])
        return f'<section class="topic-run" id="run-example"><h2>社招手写题：真实调用命令</h2><p>Python 标准库，无需 torch；仓库根目录执行。<a href="{prefix}interview/GUIDE.md.html">首次运行说明</a></p><ul>{entries}</ul></section>'
    matches = [row for row in topics if row['file'] == rel]
    if rel.startswith('examples/') and not matches:
        if rel.endswith('/__init__.py'):
            return f'<section id="run-example"><h2>包声明，不是独立实验</h2><p>此文件不需要直接执行。请从<a href="{prefix}index.html">代码目录</a>选择实际模块与参数；<a href="{prefix}interview/GUIDE.md.html">安装与运行说明</a>。</p></section>'
        callers = [row for row in topics if rel in row['python_files']]
        if callers:
            links = ''.join(f'<li><a href="{prefix}topics/{row["id"]}/">{html.escape(row["title"])}</a></li>' for row in callers)
            return f'<section id="run-example"><h2>共用依赖，不是独立 CLI</h2><p>由以下实际专题调用；进入专题复制命令并核对结果。<a href="{prefix}interview/GUIDE.md.html">依赖与运行说明</a></p><ul>{links}</ul></section>'
    if matches:
        entries = ''.join(f'''<li><a href="{prefix}topics/{row['id']}/">{html.escape(row['title'])}</a> · <a href="{html.escape(row['origin'])}">准确原文 ↗</a><p><a href="#L{row['start']}"><code>{html.escape(row['focus'])}</code> · L{row['start']}–{row['end']}</a></p><pre><code class="language-bash">{html.escape(command(row))}</code></pre><p>预期：{html.escape(row['expect'])}</p><p>{html.escape(row['note'])}</p></li>''' for row in matches)
        return f'<section class="topic-run" id="run-example"><h2>此源码对应的知识点</h2><p>从仓库根目录运行。<a href="{prefix}interview/GUIDE.md.html">依赖与运行说明</a></p><ul>{entries}</ul></section>'
    item = EXAMPLES[profile_for(rel)]
    dependency = {'torch': '先完成 CPU torch 安装', 'stdlib': '本例只需 Python 标准库，可跳过 torch 安装',
                  'site': '本例需站点依赖，不需要 torch', 'node': '本例需 Node ≥18，不需要 torch'}[item['dependency']]
    legacy_command = html.escape('\n'.join(item['commands']))
    return f'''<section class="run-example" id="run-example" aria-labelledby="run-title"><h2 id="run-title">在本地运行：{html.escape(item['title'])}</h2>
<p><strong>在 git clone 后的仓库根目录执行，不是在网页中运行。</strong>{dependency}。这是源码 / 输入文件；函数库由下列真实入口调用。</p>
<details><summary>首次使用？展开从 git clone 到 CPU 环境的完整步骤</summary><pre><code class="language-bash">{html.escape(SETUP)}</code></pre></details>
<pre><code class="language-bash">{legacy_command}</code></pre><p><strong>结果判据：</strong>{html.escape(item['expected'])}</p><p>{html.escape(item['note'])}</p>
<p><a href="{prefix}docs/RUNNING.md.html">完整安装 / 排错 / 可选 GPU 前提</a> · <a href="{prefix}{item['doc']}.html">对应讲义</a> · <a href="#source-code">跳到源码</a></p></section>'''


def build():
    """在全新的仓库根 _site/ 写出白名单静态站，打印数量，返回 None。

    先合并显式清单与 catalog 的 Python 闭包，逐文件校验路径/文本后再创建目录。
    原始文本和高亮阅读页同时发布，另生成目录、专题、映射和逐资产 SHA256 清单。
    不复制任意数据或安装依赖；拒绝已有输出、私密文本及意外路径碰撞。
    断言、I/O 或渲染异常向上传播；写入阶段失败可能留下部分 _site，不自动回滚。
    """
    manifest = json.loads((ROOT / "site-manifest.json").read_text())
    topics, missing, index = load_topics()
    files = list(manifest["files"])
    assert len(files) == len(set(files)), "duplicate manifest entry"
    # Catalogs are reviewed declarations, not a recursive directory copy.
    # Follow Python imports only; arbitrary data/output/dependencies stay out.
    additions = {path for row in topics for path in row['python_files']}
    additions.update(f'examples/{group}/catalog.json' for group in ('foundations', 'alignment', 'agents', 'training', 'serving', 'models') if group not in missing)
    files += sorted(additions - set(files))
    assert OUT.resolve() == ROOT / "_site" and not OUT.is_symlink()
    assert not OUT.exists(), "_site already exists; inspect and remove this build directory deliberately before rebuilding"
    reviewed = {}
    for rel in files:
        p = source_path(rel)
        assert p.suffix in VIEW_EXT | {".html", ".css", ".js", ".cjs"}, rel
        text = p.read_text(encoding="utf-8")
        assert not FORBIDDEN.search(text), f"private path or possible credential in {rel}"
        reviewed[rel] = text
    references = References(reviewed)
    OUT.mkdir()
    hashes = {}
    for rel, text in reviewed.items():
        target = OUT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == '.html':
            text = rewrite(text).replace('<html lang="zh-CN"', '<html lang="zh-CN" data-built="true"')
        target.write_text(text, encoding="utf-8")
        hashes[rel] = hashlib.sha256(target.read_bytes()).hexdigest()
        if target.suffix == '.md':
            body = markdown.markdown(text, extensions=['fenced_code','tables','toc','sane_lists'], extension_configs={'toc':{'slugify':slug}})
            viewer = wrapper(rel, highlight_blocks(rewrite(body)), rel)
        elif target.suffix in VIEW_EXT | {'.js', '.cjs', '.css'}:
            links, related = references.links(rel)
            body = (f'<h1>{html.escape(Path(rel).name)}</h1>' + run_panel(rel, topics)
                    + related_panel(rel, related)
                    + source_code(text, LANGUAGES.get(target.suffix, 'text'), links, rel))
            viewer = wrapper(rel, highlight_blocks(body), rel)
        else:
            continue
        page = Path(str(target)+'.html')
        page.write_text(viewer, encoding="utf-8")
        hashes[rel+'.html'] = hashlib.sha256(page.read_bytes()).hexdigest()
    for rel, text in artifacts(topics, missing, index, ROOT, legacy_catalog(), references).items():
        assert not FORBIDDEN.search(text), f'private content in generated {rel}'
        assert rel not in hashes or rel in {'index.html', 'interview/index.html'}, f'generated collision: {rel}'
        target = OUT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
        hashes[rel] = hashlib.sha256(target.read_bytes()).hexdigest()
    css_rel = 'interview/assets/syntax.css'
    css = OUT / css_rel
    assert css_rel not in hashes, 'syntax.css is a generated asset'
    css.write_text(stylesheet())
    hashes[css_rel] = hashlib.sha256(css.read_bytes()).hexdigest()
    (OUT / '.nojekyll').write_text('')
    (OUT / 'asset-manifest.json').write_text(json.dumps({'source_count':len(files),'sha256':hashes},ensure_ascii=False,indent=2)+'\n')
    print(f'PASS built {len(files)} reviewed sources, {len(topics)} topic pages, {len(hashes)} assets in _site/')
    if missing:
        print('Catalogs not yet integrated: ' + ', '.join(missing))


if __name__ == '__main__':
    build()
