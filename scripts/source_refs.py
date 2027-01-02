"""只用 AST 与 tokenize 建立已审阅 Python 文件的定义导航；不导入目标模块。

宁缺毋滥：同一作用域有多次绑定、条件绑定或写属性时不推断运行时值。
只追踪模块、明确的导入/再导出和函数/类定义，不猜实例类型或动态属性。
"""
import ast
from collections import defaultdict
from dataclasses import dataclass, field
import html
import io
import posixpath
import tokenize


@dataclass(frozen=True)
class Target:
    """静态目标；模块没有 symbol，定义行号来自 AST。"""
    file: str
    line: int = 1
    symbol: str = ''


@dataclass
class Scope:
    """词法作用域中的候选绑定；多个候选即视为不确定。"""
    parent: object = None
    kind: str = 'module'
    bindings: dict = field(default_factory=lambda: defaultdict(list))
    blocked: set = field(default_factory=set)

    def lookup(self, name):
        """函数闭包跳过类命名空间；局部写入会阻断向外查找。"""
        if name in self.blocked:
            return None
        if name in self.bindings:
            values = self.bindings[name]
            return values[0] if len(values) == 1 else None
        return self.parent.lookup(name) if self.parent else None


class References:
    """索引构建器仅接受发布白名单文本，绝不扩展发布范围。"""
    def __init__(self, reviewed):
        self.texts = {p: t for p, t in reviewed.items() if p.endswith('.py')}
        self.modules = {}
        self.trees, self.scopes, self.node_scopes = {}, {}, {}
        self.imports = defaultdict(list)
        for path, text in self.texts.items():
            name = path[:-3].replace('/', '.')
            if name.endswith('.__init__'):
                name = name[:-9]
            self.modules[name] = path
            try:
                self.trees[path] = ast.parse(text)
            except SyntaxError:
                continue
        for path, tree in self.trees.items():
            scope = self.scopes[path] = Scope()
            self._collect(path, tree, scope)

    def module(self, name):
        """仅返回仓库内已发布模块；不存在的第三方模块不生成链接。"""
        path = self.modules.get(name)
        return Target(path) if path else None

    def import_base(self, path, node):
        """按真实包路径解析相对导入，不依赖当前 Python 的 sys.path。"""
        if not node.level:
            return node.module or ''
        package = path.split('/')[:-1]
        if node.level > len(package):
            return ''
        return '.'.join(package[:len(package) - node.level + 1] + ([node.module] if node.module else []))

    def resolve(self, value, seen=frozenset()):
        """递归追踪明确再导出，环形导入或多次绑定时停止。"""
        if value is None or isinstance(value, Target):
            return value
        module, symbol = value
        key = (module, symbol)
        if key in seen:
            return None
        target = self.module(module)
        if not target:
            return None
        if not symbol:
            return target
        scope = self.scopes.get(target.file)
        found = self.resolve(scope.lookup(symbol), seen | {key}) if scope else None
        return found or (self.module(module + '.' + symbol) if not scope or symbol not in scope.bindings else None)

    def attribute(self, value, name):
        """只解析模块属性，不将任意对象的同名方法误认为仓库函数。"""
        target = self.resolve(value)
        if not target or target.symbol:
            return None
        module = next((m for m, p in self.modules.items() if p == target.file), '')
        return self.resolve((module, name))

    def _collect(self, path, node, scope, conditional=False):
        """先收齐整作用域的绑定，再解析使用点，避免局部遮蔽和前向误判。"""
        self.node_scopes[id(node)] = scope
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            is_class = isinstance(node, ast.ClassDef)
            if not isinstance(node, ast.Lambda):
                scope.bindings[node.name].append(None if conditional else Target(path, node.lineno, node.name))
            # 默认参数、装饰器和基类在外层求值。
            outer = list(getattr(node, 'decorator_list', [])) + list(getattr(node, 'bases', []))
            if is_class:
                outer += [k.value for k in node.keywords]
            else:
                outer += list(node.args.defaults) + [v for v in node.args.kw_defaults if v]
                outer += [a.annotation for a in ast.walk(node.args) if isinstance(a, ast.arg) and a.annotation]
                if getattr(node, 'returns', None):
                    outer.append(node.returns)
            for child in outer:
                self._collect(path, child, scope, conditional)
            parent = scope
            while parent and parent.kind == 'class':
                parent = parent.parent
            inner = Scope(parent, 'class' if is_class else 'function')
            if not is_class:
                for arg in ast.walk(node.args):
                    if isinstance(arg, ast.arg):
                        inner.bindings[arg.arg].append(None)
            body = node.body if isinstance(node.body, list) else [node.body]
            for child in body:
                self._collect(path, child, inner)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # 推导式首个 iterable 在外层求值，其余在独立作用域；目标不会泄漏。
            self._collect(path, node.generators[0].iter, scope, conditional)
            parent = scope
            while parent and parent.kind == 'class':
                parent = parent.parent
            inner = Scope(parent, 'function')
            for i, gen in enumerate(node.generators):
                if i:
                    self._collect(path, gen.iter, inner)
                self._collect(path, gen.target, inner)
                for cond in gen.ifs:
                    self._collect(path, cond, inner)
            for child in ([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]):
                self._collect(path, child, inner)
            # 海象赋值会逃逸推导式，保守阻断外层同名引用。
            for child in ast.walk(node):
                if isinstance(child, ast.NamedExpr):
                    scope.blocked.add(child.target.id)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            base = self.import_base(path, node) if isinstance(node, ast.ImportFrom) else ''
            for alias in node.names:
                name = alias.asname or (alias.name.split('.')[0] if isinstance(node, ast.Import) else alias.name)
                value = ((base, alias.name) if isinstance(node, ast.ImportFrom)
                         else (alias.name if alias.asname else name, ''))
                scope.bindings[name].append(None if conditional else value)
                self.imports[path].append((alias, value, node, scope))
                if name == '*':
                    scope.blocked.update(n.id for n in ast.walk(self.trees[path]) if isinstance(n, ast.Name))
            return
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            scope.blocked.update(node.names)
            # 声明允许跨作用域改写绑定，不能只屏蔽函数内部而仍给外部读点作保证。
            parent = scope.parent
            while parent:
                parent.blocked.update(node.names)
                parent = parent.parent
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            scope.bindings[node.id].append(None)
        if isinstance(node, ast.ExceptHandler) and node.name:
            scope.bindings[node.name].append(None)
        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            scope.bindings[node.name].append(None)
        if isinstance(node, ast.MatchMapping) and node.rest:
            scope.bindings[node.rest].append(None)
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            root = node.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name):
                scope.blocked.add(root.id)
                parent = scope.parent
                while parent:
                    parent.blocked.add(root.id)
                    if root.id in parent.bindings:
                        break
                    parent = parent.parent
        conditional = conditional or isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, getattr(ast, 'TryStar', ast.Try), ast.With, ast.AsyncWith, ast.Match))
        for child in ast.iter_child_nodes(node):
            self._collect(path, child, scope, conditional)

    def links(self, path):
        """返回字符区间引用与去重后的导入定义；AST 字节列转为 tokenize 字符列。"""
        if path not in self.trees:
            return [], []
        text = self.texts[path]
        lines = text.splitlines(keepends=True)
        offsets, total = [], 0
        for line in lines:
            offsets.append(total)
            total += len(line)

        def position(line, byte):
            return offsets[line - 1] + len(lines[line - 1].encode('utf8')[:byte].decode('utf8'))

        lexical = list(tokenize.generate_tokens(io.StringIO(text).readline))
        names = [(offsets[t.start[0]-1] + t.start[1], offsets[t.end[0]-1] + t.end[1], t.string)
                 for t in lexical if t.type == tokenize.NAME and t.start[0] <= len(offsets)]
        refs, related = {}, {}

        def add(start, end, target, line):
            if target:
                refs[(start, end)] = (start, end, target, line)

        for alias, value, node, scope in self.imports[path]:
            target = self.resolve((alias.name, '') if isinstance(node, ast.Import) else value)
            if not target:
                continue
            if target.symbol:
                related[target] = min(node.lineno, related.get(target, node.lineno))
            start, end = position(alias.lineno, alias.col_offset), position(alias.end_lineno, alias.end_col_offset)
            for a, b, name in names:
                if start <= a and b <= end and name != 'as':
                    add(a, b, target, alias.lineno)
        def expression(node):
            if isinstance(node, ast.Name):
                return self.resolve(self.node_scopes[id(node)].lookup(node.id))
            if isinstance(node, ast.Attribute):
                return self.attribute(expression(node.value), node.attr)
            return None
        for node in ast.walk(self.trees[path]):
            if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
                target = expression(node)
                if not target:
                    continue
                if target.symbol and target.file != path:
                    related[target] = min(node.lineno, related.get(target, node.lineno))
                end = position(node.end_lineno, node.end_col_offset)
                # Attribute 只链接末尾标识符，a.b 中 a 的模块链接单独处理。
                for a, b, name in names:
                    if b == end:
                        add(a, b, target, node.lineno)
                        break
        return sorted(refs.values()), sorted(related.items(), key=lambda item: (item[0].file, item[0].line))


def href(source, target):
    """相对 URL 自动兼容 Pages 子路径。"""
    return posixpath.relpath(target.file + '.html', posixpath.dirname(source) or '.') + f'#L{target.line}'


def related_panel(source, entries):
    """源码旁简洁可折叠清单，模块与符号分别导航到完整源文件。"""
    if not entries:
        return ''
    groups = defaultdict(list)
    for target, line in entries:
        groups[target.file].append((target, line))
    body = ''
    for file, items in groups.items():
        module = file[:-3].replace('/', '.').removesuffix('.__init__')
        url = html.escape(href(source, Target(file)), quote=True)
        body += f'<li><a class="source-ref" data-origin="{items[0][1]}" href="{url}">{html.escape(module)}</a><ul>'
        for target, line in items:
            url = html.escape(href(source, target), quote=True)
            body += f'<li><a class="source-ref" data-origin="{line}" href="{url}"><code>{html.escape(target.symbol)}</code> · {html.escape(file)}:L{target.line}</a></li>'
        body += '</ul></li>'
    return (f'<details class="related-implementations" open><summary>相关实现 · {len(entries)} 个导入定义</summary>'
            '<p>按真实定义文件分组；点击查看完整实现。源码中带下划线的名称也可跳转，后退可回到来源行。</p>'
            f'<ul>{body}</ul></details>')
