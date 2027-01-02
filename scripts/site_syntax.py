"""Offline, build-time highlighting. Never guess a language or execute code."""
import html
from html.parser import HTMLParser

from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.style import Style
from pygments.token import STANDARD_TYPES, Token
from pygments.util import ClassNotFound

LANGUAGES = {'.py': 'python', '.sh': 'bash', '.json': 'json', '.jsonl': 'json',
             '.toml': 'toml', '.txt': 'text', '.js': 'javascript', '.cjs': 'javascript',
             '.css': 'css'}


def tokens(text, language, references=(), source=''):
    """把原始 text 转为每行一项的已转义 HTML 列表，不改变原文空白。

    language 是显式 Pygments 名称，未知名按纯文本处理，不猜语言或执行代码。
    返回长度等于 text 中换行数加一，末尾换行对应最后一个空行；空串也是一项。
    HTML 标签仅包裹 token，取 textContent 应能还原输入（包括制表符）。
    """
    try:
        lexer = get_lexer_by_name(language)
    except ClassNotFound:
        lexer = TextLexer()
    # 用底层接口，避免高级接口去掉/补上换行或展开制表符，使复制与下载不再一致。
    lines = ['']
    from source_refs import href
    for offset, kind, value in lexer.get_tokens_unprocessed(text):
        while kind not in STANDARD_TYPES:
            kind = kind.parent
        cls = STANDARD_TYPES[kind]
        # 在词法 token 内按引用边界切分，不更改 Pygments 的颜色或原始文本。
        cuts = sorted({offset, offset + len(value)} | {
            p for start, end, _, _ in references for p in (start, end)
            if offset < p < offset + len(value)})
        chunks = []
        for a, b in zip(cuts, cuts[1:]):
            ref = next((r for r in references if r[0] <= a and b <= r[1]), None)
            chunks.append((value[a-offset:b-offset], ref))
        for chunk, ref in chunks:
            for i, part in enumerate(chunk.split('\n')):
                if i:
                    lines.append('')
                escaped = html.escape(part, quote=False)
                rendered = f'<span class="{cls}">{escaped}</span>' if cls and part else escaped
                if ref and part:
                    target, line = ref[2:]
                    url = html.escape(href(source, target), quote=True)
                    title = html.escape(f'查看定义：{target.file}:L{target.line}', quote=True)
                    rendered = f'<a class="source-ref" data-origin="{line}" href="{url}" title="{title}">{rendered}</a>'
                lines[-1] += rendered
    return lines


def source_code(text, language, references=(), source=''):
    """返回完整源码区 HTML：复制按钮、可定位的逐行 span 和高亮代码。

    text 是整份原文而非摘要；每行 id=L1/L2…，行号由 CSS 伪元素显示，
    不成为文本节点，因此复制 textContent 不会混入数字，也不截断多行 docstring。
    """
    lines = tokens(text, language, references, source)
    # 行号放 data-line，CSS 负责画出来；不要把数字拼进 code 的文本内容。
    body = '\n'.join(f'<span class="source-line" id="L{i}" data-line="{i}">{line}</span>'
                     for i, line in enumerate(lines, 1))
    return ('<p class="code-tools"><button type="button" data-copy="source-code">复制源码</button> '
            '<a href="#L1">行号锚点 #L1</a> · 行号不计入复制内容</p>'
            f'<pre class="syntax source-code" tabindex="0"><code id="source-code">{body}</code></pre>')


class HighlightBlocks(HTMLParser):
    """仅高亮紧接 pre 的带 language-* 标记的 code，不处理普通正文。

    output 保存外层 HTML 片段；capture 为 None 或 [语言名, 代码片段列表]。
    代码实体先保留，到闭合 code 时解码一次，再由 tokens 安全转义与着色。
    普通起始标签保留原写法，其他 HTMLParser 事件按各处理器重建文本。
    """
    def __init__(self):
        """禁用实体自动转换，初始化输出缓冲和空捕获状态。"""
        super().__init__(convert_charrefs=False)
        self.output, self.capture = [], None

    def handle_starttag(self, tag, attrs):
        """识别显式语言代码块并开始捕获；其余标签写入当前缓冲，返回 None。"""
        raw = self.get_starttag_text()
        a = dict(attrs)
        language = next((c[9:] for c in a.get('class', '').split() if c.startswith('language-')), None)
        if tag == 'code' and language and self.output and self.output[-1].startswith('<pre'):
            self.output.append(raw)
            self.capture = [language, []]
        elif self.capture is not None:
            self.capture[1].append(raw)
        else:
            self.output.append(raw)

    def handle_endtag(self, tag):
        """闭合捕获的 code 时高亮并清空状态；其他结束标签照常输出。"""
        if tag == 'code' and self.capture is not None:
            language, parts = self.capture
            value = html.unescape(''.join(parts))
            self.output.append('<span class="syntax">' + '\n'.join(tokens(value, language)) + '</span></code>')
            self.capture = None
        else:
            self.emit(f'</{tag}>')

    def emit(self, value):
        """将字符串片段追加到当前代码缓冲或外层输出，不自行转义，返回 None。"""
        (self.capture[1] if self.capture is not None else self.output).append(value)

    def handle_data(self, value):
        """保留普通文本及空白，交给 emit 路由到当前缓冲。"""
        self.emit(value)

    def handle_entityref(self, value):
        """补回命名实体的 & 和分号，避免捕获阶段提前解码。"""
        self.emit('&' + value + ';')

    def handle_charref(self, value):
        """补回数字实体的 &# 和分号，保留原引用形式。"""
        self.emit('&#' + value + ';')

    def handle_comment(self, value):
        """补回注释定界符，将注释交给当前输出缓冲。"""
        self.emit('<!--' + value + '-->')

    def handle_decl(self, value):
        """补回声明的 <!…> 外壳，例如文档类型声明。"""
        self.emit('<!' + value + '>')

    def handle_startendtag(self, tag, attrs):
        """保留自闭合标签原文，不从属性列表重新拼装。"""
        self.emit(self.get_starttag_text())


def highlight_blocks(body):
    """返回仅显式语言代码块被高亮的 HTML 字符串；未闭合捕获块触发断言。"""
    parser = HighlightBlocks()
    parser.feed(body)
    parser.close()
    assert parser.capture is None, 'unclosed marked code block'
    return ''.join(parser.output)


def stylesheet():
    """返回 token 配色及阅读器布局 CSS 字符串；不写文件、不按设备删减代码。"""
    class SiteStyle(Style):
        """Pygments 样式字段：背景和各 token 前景；单测要求对比度至少 4.5:1。"""
        background_color = '#f0f0f0'
        styles = {Token: '#20332f', Token.Comment: 'italic #526557',
                  Token.Keyword: 'bold #7040a0', Token.Name.Builtin: '#205b87',
                  Token.Name.Function: '#205b87', Token.Name.Class: 'bold #205b87',
                  Token.Name.Tag: '#7040a0', Token.Name.Attribute: '#664c00',
                  Token.Literal.String: '#8f321f', Token.Literal.Number: '#145e59',
                  Token.Operator: '#7040a0', Token.Generic: '#20332f',
                  Token.Error: '#9c1731'}
    return HtmlFormatter(style=SiteStyle).get_style_defs('.syntax') + '\n' + '''
.doc-page {min-width:0; overflow-wrap:anywhere}
.doc-page pre {max-width:100%; overflow-x:auto; white-space:pre; background:#f0f0f0; color:#202020; border:1px solid #d7ddd5; border-radius:6px; padding:16px; line-height:1.65; tab-size:4}
.doc-page pre code {background:transparent; color:inherit; padding:0; white-space:pre; font-family:var(--mono); font-size:13px}
.source-code {counter-reset:line}
.source-line {position:relative; padding-left:4.5em}
.source-line::before {content:attr(data-line); position:absolute; left:0; width:3.4em; text-align:right; color:#59665e; border-right:1px solid #ccd4ca; padding-right:.7em; user-select:none}
.source-line:target {background:#fff0ba; scroll-margin-top:20px}
.source-ref {text-decoration:underline; text-decoration-style:dotted; text-underline-offset:3px}
.source-ref:hover, .source-ref:focus-visible {background:#fff0ba; outline:2px solid #205b87; outline-offset:2px}
.source-code a.source-ref {color:inherit}
.related-implementations {border:1px solid #c2d4c7; border-radius:8px; padding:12px; margin:18px 0; overflow-wrap:anywhere}
.related-implementations summary {cursor:pointer; font-weight:600; min-height:32px}
.related-implementations ul {margin:6px 0; padding-left:20px}
.related-implementations a {display:inline-block; padding:6px 0}
.source-return {display:inline-block; padding:10px 0}
.run-example {background:#e8f1eb; border:1px solid #c2d4c7; border-radius:8px; padding:20px; margin:20px 0}
.run-example h2 {font-size:22px}
.code-tools {display:flex; flex-wrap:wrap; align-items:center; gap:12px; font-size:13px}
.code-tools button, .copy-block {font-size:13px; padding:5px 12px}
.clipboard-fallback {display:block; width:100%; max-width:100%; font-family:var(--mono); white-space:pre; overflow:auto}
.lab-shell {display:flex; flex-wrap:wrap; gap:16px; padding:16px 4vw; border-bottom:1px solid #dde3da}
.breadcrumb {overflow-wrap:anywhere}
@media(max-width:480px) {.run-example {padding:12px} .doc-page pre {padding:10px} .source-line {padding-left:3.6em} .source-line::before {width:2.8em}}
'''
