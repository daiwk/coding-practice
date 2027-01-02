"""Render the code directory and permanent topic pages from validated catalogs."""
import ast
import html
import json
from topic_catalog import GROUPS, command, mapping, search_text, locate
from site_syntax import highlight_blocks, source_code
from source_refs import related_panel

E = html.escape
BASE = 'https://daiwk.github.io/collections/learning/llm-interview/'
KINDS = {'runnable': '独立入口', 'shared': '共用实现', 'reading': '阅读说明'}
GPU_FOCUS = {
    'rope-position': ('examples/foundations/attention.py', 'rope_demo'),
    'rope-long-context': ('examples/foundations/attention.py', 'long_rope_demo'),
    'serving-continuous-batching': ('examples/serving/gpu.py', 'scheduled_demo'),
    'serving-chunked-prefill': ('examples/serving/gpu.py', 'scheduled_demo'),
    'serving-weight-quantization': ('examples/serving/gpu.py', 'tensor_int4'),
    'serving-kv-quantization': ('examples/serving/gpu.py', 'quantized_demo'),
    'lora': ('llm_lab/hf_sft.py', 'main'),
    'fsdp-zero-sharding': ('llm_lab/distributed.py', 'initialize'),
}


def gpu_reference(ident, root, prefix):
    """专题ID -> 可选GPU实现/中文命令链接；从真实AST算行号，不维护硬编码行号。"""
    if ident not in GPU_FOCUS:
        return ''
    file, symbol = GPU_FOCUS[ident]
    start, _ = locate(ast.parse((root / file).read_text(encoding='utf-8')), symbol)
    return (f'<p class="gpu-reference">可选真实GPU：<a href="{prefix}{file}.html#L{start}">'
            f'<code>{file}:{symbol}</code></a> · '
            f'<a href="{prefix}docs/GPU_EXAMPLES.md.html">CUDA命令 / shape / CPU控制面边界</a> · '
            f'<a href="{prefix}docs/GPU_VALIDATION.md.html">实测与限制</a>。默认CPU入口保留。</p>')


def document(title, body, prefix='', source=''):
    """返回站点公共 HTML 外壳；title/source 转义，body 须已是可信渲染片段。

    prefix 是页面目录回到发布根的相对前缀；source 非空时记录原文件相对地址，
    让检查器从当前页定位原文并核对完整文本，不把专题的两层目录误当源码目录。
    """
    return f'''<!doctype html>
<html lang="zh-CN" data-built="true"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="按原站知识点查代码、定位函数，在本地运行并核对结果。"><title>{E(title)} · coding-practice</title><link rel="stylesheet" href="{prefix}assets/directory.css"><link rel="stylesheet" href="{prefix}interview/assets/syntax.css"><script defer src="{prefix}assets/directory.js"></script><script defer src="{prefix}interview/assets/code-reader.js"></script></head>
<body><a class="skip" href="#main">跳到正文</a><header class="directory-header"><a class="brand" href="{prefix}index.html">coding-practice<span>知识点代码目录</span></a><nav aria-label="主导航"><a href="{prefix}index.html#library">找代码</a><a href="{prefix}index.html#legacy">已有实验</a><a href="{prefix}interview/GUIDE.md.html">运行说明</a><a href="{BASE}">知识主站 ↗</a></nav></header>
<main id="main" class="doc-page directory-page"{f' data-source-path="{E(source)}"' if source else ''}>{body}</main><footer class="directory-footer"><a href="{prefix}docs/PAGES.md.html">构建与校验</a> · <a href="{prefix}topic-map.json">来源 / 函数映射 JSON</a><p>代码在本地终端运行。网页不执行 Python，不加载在线模型或外部脚本。</p></footer></body></html>'''


def directory(rows, missing, index, legacy, prefix=''):
    """将已校验记录渲染为含六组表格的完整目录字符串，不读写文件。

    rows/index 来自 load，legacy 为旧练习字典列表；missing 保留在接口中，
    当前空分类提示按实际 rows 决定。prefix 为根页的空串或旧入口的 ../。
    所有记录先静态写入 DOM，data-search 提供前端筛选；无 JS 也能访问链接。
    """
    groups = []
    options = ''.join(f'<option value="{key}">{label}</option>' for key, label in GROUPS.items())
    for group, label in GROUPS.items():
        items = []
        for row in rows:
            if row['group'] != group:
                continue
            ident = row['id']
            haystack = search_text(row)
            code = (f'<a href="{prefix}{E(row["file"])}.html#L{row["start"]}"><code>{E(row["file"])}</code></a>'
                    f'<small>{E(row["focus"])} · L{row["start"]}–{row["end"]}</small>') if row['file'] else E(row['note'])
            run = f'<code>{E(command(row))}</code>' if row['argv'] else '不提供运行入口'
            items.append(f'''<tr data-topic="{ident}" data-kind="{row['kind']}" data-search="{E(haystack, quote=True)}"><th scope="row"><a class="topic-title" href="{prefix}topics/{ident}/">{E(row['title'])}</a><small><a href="{E(row['origin'])}">{E(row['lecture']['section'])} ↗</a> · {KINDS[row['kind']]}</small></th><td>{code}</td><td class="entry-command">{run}</td></tr>''')
        if items:
            content = '<div class="table-scroll"><table><thead><tr><th scope="col">知识点 / 来源</th><th scope="col">源码与阅读位置</th><th scope="col">仓库根目录运行</th></tr></thead><tbody>' + ''.join(items) + '</tbody></table></div>'
        else:
            content = '<p class="muted">此分类尚未接入代码目录。可以先查下方已有实验，或返回知识主站阅读原文。</p>'
        groups.append(f'<section id="{group}" class="topic-group" data-group="{group}"><h2>{label}</h2>{content}</section>')
    old = ''.join(f'''<tr><th scope="row"><a href="{prefix}interview/practice.html?id={E(item['id'])}">{E(item['title'])}</a></th><td><a href="{prefix}{E('interview/' + item['code'])}.html">源码</a> · <a href="{prefix}{E('interview/' + item['doc'])}.html">说明</a>{f' · <a href="{prefix}interview/{E(item["lab"])}">交互实验</a>' if item['lab'] else ''}</td></tr>''' for item in legacy)
    body = f'''<div class="directory-intro"><h1>按知识点找代码</h1><p>先在<a href="{BASE}">原站</a>读原理，在这里找实现、复制终端命令、核对结果。标题和文章路径沿用原站，不另排学习路线。</p><p class="muted">示例中的模拟、简化与适用范围写在各专题说明中；CPU 数值对拍不代表 GPU 性能。</p></div>
<div class="directory-layout"><aside class="directory-sidebar" aria-label="代码分类"><a href="#library">全部知识点</a>{''.join(f'<a href="#{key}">{label}</a>' for key,label in GROUPS.items())}<a href="#legacy">已有实验</a><hr><a href="{BASE}#paths">原站学习路线 ↗</a><a href="{BASE}practice/interview.html">原站社招实战 ↗</a></aside><div class="directory-content">
<section id="library" aria-label="搜索知识点"><form class="directory-filters" role="search"><label class="query">搜索标题、函数、路径<input id="topic-search" type="search" placeholder="例如 RoPE、DPO、KV cache" autocomplete="off"></label><label>代码分类<select id="group-filter"><option value="">全部分类</option>{options}</select></label><label>入口类型<select id="kind-filter"><option value="">全部类型</option>{''.join(f'<option value="{k}">{v}</option>' for k,v in KINDS.items())}</select></label><button id="clear-directory" type="button">清空筛选</button></form><p id="directory-status" role="status" aria-live="polite" hidden></p><p id="directory-empty" hidden>没有匹配。试试缩短关键词，或清空分类和类型筛选。</p></section>
{''.join(groups)}
<section id="paths"><h2>路线与面试仍在知识主站</h2><p><a href="{BASE}#paths">学习路线 ↗</a> · <a id="mock" href="{BASE}practice/interview.html">社招实战 ↗</a>。这里按知识点查代码，不重复编排课程。</p><p><a href="{prefix}docs/COVERAGE.md.html">逐篇实现与阅读边界</a> · <a href="{prefix}docs/SOCIAL_INTERVIEW.md.html">25 道社招题的命题代码关联</a></p></section>
<section id="terminal"><h2 id="diagnosis">在终端查找与运行</h2><p>Python ≥3.10。在仓库根目录执行；查目录只用标准库，示例依赖见专题页。</p><pre><code class="language-bash">python scripts/topics.py list
python scripts/topics.py list attention
# 用 list 返回的完整 id 替换下方 &lt;id&gt;
python scripts/topics.py show &lt;id&gt;
python scripts/topics.py run &lt;id&gt;</code></pre><p>run 会显示原文、实际 argv 与结果判据，再用当前 Python 执行，不安装依赖。退出码原样返回；结果还需与专题页的具体断言核对。</p></section>
<section id="legacy"><h2>已有实验</h2><p id="progress">保留原有代码、说明、交互实验与复盘入口；已有本机复盘记录不迁移、不删除。这里不把章节数当作练习题量；它们尚未全部与原站文章建立映射。</p><details><summary>展开已有代码与交互实验目录</summary><div class="table-scroll"><table><thead><tr><th scope="col">实验</th><th scope="col">文件 / 页面</th></tr></thead><tbody>{old}</tbody></table></div></details></section>
<p class="snapshot">来源目录核对版本：<a href="https://github.com/daiwk/collections/tree/{index['commit']}/learning/llm-interview"><code>{index['commit'][:12]}</code></a>。<a href="{prefix}topic-map.json">下载双向映射</a>。</p></div></div>'''
    return document('知识点代码目录', highlight_blocks(body), prefix)


def rope_reference(file, root, prefix):
    """为 RoPE 示例及其共用文件返回 rotate 源码链接，其他文件返回空串。

    file 为仓库相对路径，root 是源码根 Path，prefix 从当前页面回到发布根。
    行号由真实 AST 定位；函数位置改变后，重新构建即可刷新链接。
    """
    helper = 'interview/foundations/attention_lab.py'
    if file not in ('examples/foundations/attention.py', helper):
        return ''
    start, end = locate(ast.parse((root / helper).read_text(encoding='utf-8')), 'rotate')
    return (f'<p class="rope-helper">阅读示例调用的通用旋转函数：'
            f'<a href="{prefix}{helper}.html#L{start}"><code>rotate(x, positions, theta)</code>'
            f' · L{start}–{end}</a>。输入布局、配对方式与旋转步骤见函数注释。</p>')


def topic(row, rows, root, references=None):
    """返回一条记录的完整专题 HTML；root 是源码所属仓库根 Path。

    reading 只展示边界和来源；可运行项读 row.file 的整份 UTF-8 源码，
    不按 start/end 裁剪，行号仅用于聚焦。命令只展示，不执行。
    rows 用于链接共用文件或来源相关的专题；文件读取错误直接向上传播。
    """
    prefix = '../../'
    ident = row['id']
    origin = f'<a href="{E(row["origin"])}">{E(row["title"])} ↗</a>'
    body = f'<p class="breadcrumb"><a href="../../index.html#{row["group"]}">{GROUPS[row["group"]]}</a> / <code>{ident}</code></p><h1>{E(row["title"])}</h1>'
    if row['kind'] == 'reading':
        body += f'<p class="reading-note">阅读说明：{E(row["note"])}</p><p>原文：{origin}</p>'
        return document(row['title'], body, prefix)
    body += rope_reference(row['file'], root, prefix)
    body += gpu_reference(ident, root, prefix)
    dependency = '、'.join(row['dependencies']) or '未发现第三方 import（Python 标准库）'
    links, implementations = references.links(row['file']) if references else ([], [])
    page = f'topics/{ident}/index.html'
    body += f'''<div class="topic-meta"><p>原文：{origin}</p><p>原站分类：{E(row['lecture']['track_title'])} / {E(row['lecture']['section'])}</p><p>{KINDS[row['kind']]} · Python ≥3.10 · 静态依赖：{E(dependency)}。可选依赖与安装前提请同时核对源码注释。</p></div>
<section id="run-example" class="topic-run" aria-labelledby="run-title"><h2 id="run-title">本地运行</h2><p>从仓库根目录执行；使用已激活的 Python 环境。<a href="../../interview/GUIDE.md.html">首次运行与依赖安装</a></p><pre><code class="language-bash">{E(command(row))}</code></pre><p><strong>预期结果：</strong>{E(row['expect'])}</p><p><strong>对照与边界：</strong>{E(row['note'])}</p></section>
<section id="implementation"><h2>实现</h2><p><a href="../../{E(row['file'])}.html#L{row['start']}"><code>{E(row['file'])}</code></a> · <a href="#L{row['start']}"><code>{E(row['focus'])}</code>，L{row['start']}–{row['end']}</a> · <a href="../../{E(row['file'])}" download>下载原始 .py</a></p>
{related_panel(page, implementations)}
{source_code((root / row['file']).read_text(encoding='utf-8'), 'python', links, page)}</section>'''
    related = [r for r in rows if r['id'] != ident and (r['file'] == row['file'] or
               r['id'] in row['lecture']['related'] or r['source'] in row['lecture']['lectures'])]
    if related:
        body += '<section><h2>关联专题</h2><ul>' + ''.join(f'<li><a href="../{r["id"]}/">{E(r["title"])}</a>{" · 同一源码，不同阅读位置或参数" if r["file"] == row["file"] else ""}</li>' for r in related) + '</ul></section>'
    body += f'<p>返回原文：{origin}。本页只提供代码与验证，不替代原站的完整讲义。</p>'
    return document(row['title'], highlight_blocks(body), prefix, source=f'../../{row["file"]}')


def artifacts(rows, missing, index, root, legacy, references=None):
    """返回 {发布根相对路径: 文本}，含双首页、JSON 映射及每条专题；不写磁盘。"""
    result = {'index.html': directory(rows, missing, index, legacy),
              'interview/index.html': directory(rows, missing, index, legacy, '../'),
              'topic-map.json': json.dumps(mapping(rows, missing, index), ensure_ascii=False, indent=2) + '\n'}
    result.update({f'topics/{row["id"]}/index.html': topic(row, rows, root, references) for row in rows})
    return result
