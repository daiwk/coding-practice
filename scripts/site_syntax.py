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


def tokens(text, language):
    try:
        lexer = get_lexer_by_name(language)
    except ClassNotFound:
        lexer = TextLexer()
    # Unlike get_tokens(), this does not strip newlines, expand tabs or append LF.
    lines = ['']
    for _, kind, value in lexer.get_tokens_unprocessed(text):
        while kind not in STANDARD_TYPES:
            kind = kind.parent
        cls = STANDARD_TYPES[kind]
        for i, part in enumerate(value.split('\n')):
            if i:
                lines.append('')
            escaped = html.escape(part, quote=False)
            lines[-1] += f'<span class="{cls}">{escaped}</span>' if cls and part else escaped
    return lines


def source_code(text, language):
    lines = tokens(text, language)
    # Numbers live in CSS pseudo-elements, not the selectable/copied source.
    body = '\n'.join(f'<span class="source-line" id="L{i}" data-line="{i}">{line}</span>'
                     for i, line in enumerate(lines, 1))
    return ('<p class="code-tools"><button type="button" data-copy="source-code">复制源码</button> '
            '<a href="#L1">行号锚点 #L1</a> · 行号不计入复制内容</p>'
            f'<pre class="syntax source-code" tabindex="0"><code id="source-code">{body}</code></pre>')


class HighlightBlocks(HTMLParser):
    """Transform only <pre><code class=language-…>; preserve every other byte."""
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.output, self.capture = [], None

    def handle_starttag(self, tag, attrs):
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
        if tag == 'code' and self.capture is not None:
            language, parts = self.capture
            value = html.unescape(''.join(parts))
            self.output.append('<span class="syntax">' + '\n'.join(tokens(value, language)) + '</span></code>')
            self.capture = None
        else:
            self.emit(f'</{tag}>')

    def emit(self, value):
        (self.capture[1] if self.capture is not None else self.output).append(value)

    def handle_data(self, value): self.emit(value)
    def handle_entityref(self, value): self.emit('&' + value + ';')
    def handle_charref(self, value): self.emit('&#' + value + ';')
    def handle_comment(self, value): self.emit('<!--' + value + '-->')
    def handle_decl(self, value): self.emit('<!' + value + '>')
    def handle_startendtag(self, tag, attrs): self.emit(self.get_starttag_text())


def highlight_blocks(body):
    parser = HighlightBlocks()
    parser.feed(body)
    parser.close()
    assert parser.capture is None, 'unclosed marked code block'
    return ''.join(parser.output)


def stylesheet():
    class SiteStyle(Style):
        # All foregrounds meet WCAG AA 4.5:1 against #f0f0f0 (unit tested).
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
.run-example {background:#e8f1eb; border:1px solid #c2d4c7; border-radius:8px; padding:20px; margin:20px 0}
.run-example h2 {font-size:22px}
.code-tools {display:flex; flex-wrap:wrap; align-items:center; gap:12px; font-size:13px}
.code-tools button, .copy-block {font-size:13px; padding:5px 12px}
.clipboard-fallback {display:block; width:100%; max-width:100%; font-family:var(--mono); white-space:pre; overflow:auto}
.lab-shell {display:flex; flex-wrap:wrap; gap:16px; padding:16px 4vw; border-bottom:1px solid #dde3da}
.breadcrumb {overflow-wrap:anywhere}
@media(max-width:480px) {.run-example {padding:12px} .doc-page pre {padding:10px} .source-line {padding-left:3.6em} .source-line::before {width:2.8em}}
'''
