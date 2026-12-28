"""One catalog loader for discovery, execution, static pages and link checks.

No imports of example modules: AST inspection cannot run teaching code.
Catalogs authorize only their .py sources and repository-local Python imports;
other data/assets must still appear explicitly in site-manifest.json.
"""
import ast
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'foundations': '基座与算法', 'alignment': '后训练与对齐', 'agents': 'Agent',
          'training': '训练工程', 'serving': '推理与服务', 'models': '模型机制'}
FIELDS = {'id', 'source', 'title', 'kind', 'file', 'argv', 'focus', 'expect', 'note'}
SLUG = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*\Z')


def require(condition, message):
    """条件为假时抛出带 message 的 ValueError；通过时返回 None。"""
    if not condition:
        raise ValueError(message)


def relative_path(value):
    """将规范的相对 POSIX 路径字符串转为 PurePosixPath，不访问磁盘。

    不接受绝对路径、点目录、反斜杠或 URL/控制字符，避免同一文件有不同写法。
    相对仓库还是讲义目录由调用方决定；不合规时抛出 ValueError。
    """
    require(isinstance(value, str) and bool(value) and '\\' not in value, f'invalid path: {value!r}')
    path = PurePosixPath(value)
    require(not path.is_absolute() and path.as_posix() == value and
            not any(p.startswith('.') for p in path.parts), f'unsafe path: {value!r}')
    require(not any(c in value for c in '\x00\r\n?#:%'), f'unsafe path: {value!r}')
    return path


def local_file(root, rel):
    """返回 root / rel 的 Path；文件须存在、解析后仍在 root 内且无符号链接。

    root 是调用方指定的仓库根 Path，rel 是相对它的规范路径字符串。
    这里只校验路径，不读取文件；缺失、越界或链接路径抛出 ValueError。
    """
    path = root / relative_path(rel)
    require(path.is_file() and path.resolve().is_relative_to(root.resolve()), f'missing/outside source: {rel}')
    require(not any(p.is_symlink() for p in [path, *path.parents] if p != root.parent), f'symlink source: {rel}')
    return path


def source_key(value):
    """去掉来源字符串可选的 learning/llm-interview/ 前缀，其他内容原样返回。"""
    prefix = 'learning/llm-interview/'
    return value[len(prefix):] if value.startswith(prefix) else value


def symbols(tree):
    """从模块 AST 返回 {限定定义名: (起行, 止行)}，行号从 1 开始且含两端。

    递归函数、异步函数和类的直接 body，例如 Ring.estimate；不执行源码，
    也不深入 if/try 等控制块寻找定义。装饰器行不在定义的起行内。
    """
    result = {}
    def visit(body, prefix=''):
        """遍历一层语句列表，将定义及其嵌套定义写入外层 result；返回 None。"""
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + node.name
                result[name] = (node.lineno, node.end_lineno)
                visit(node.body, name + '.')
    visit(tree.body)
    return result


def locate(tree, focus):
    """以限定名或唯一短名查 AST，返回含首尾的行号对；缺失或短名歧义时报错。"""
    found = symbols(tree)
    if focus in found:
        return found[focus]
    matches = [span for name, span in found.items() if name.rsplit('.', 1)[-1] == focus]
    require(len(matches) == 1, f'focus must name one real function/class: {focus!r}')
    return matches[0]


def module_file(root, module):
    """将 a.b 模块名解析为仓库相对 .py 或包的 __main__.py 路径字符串。

    先查 a/b.py 再查 a/b/__main__.py，并校验真实本地文件；不 import。
    模块名无效、入口缺失或路径不安全时抛出 ValueError。
    """
    require(re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*', module) is not None, f'invalid module {module!r}')
    for candidate in (module.replace('.', '/') + '.py', module.replace('.', '/') + '/__main__.py'):
        if (root / candidate).is_file():
            local_file(root, candidate)
            return candidate
    raise ValueError(f'module has no local entry: {module}')


def entry_file(root, argv):
    """静态校验命令字符串列表，返回相对 root 的 Python 入口文件名。

    只接受 python/python3 后接 .py 或 -m 模块；其余元素仍是字面参数，
    不解析 shell。拒绝控制字符及机器绝对路径，但不替目标 CLI 校验选项。
    无效命令抛出 ValueError；本函数不启动进程。
    """
    require(isinstance(argv, list) and len(argv) >= 2 and all(isinstance(a, str) and a and
            not any(c in a for c in '\x00\n\r') for a in argv), 'argv must be nonempty literal strings')
    require(argv[0] in ('python', 'python3'), 'only local Python entries are supported (no shell or -c)')
    for argument in argv[1:]:
        value = argument.split('=', 1)[-1]
        require(not PurePosixPath(value).is_absolute() and not re.match(r'[A-Za-z]:[\\/]', value),
                'argv must not contain machine-absolute paths')
    if argv[1] == '-m':
        require(len(argv) >= 3, 'missing module')
        return module_file(root, argv[2])
    require(argv[1].endswith('.py'), 'entry must be a local .py or python -m module')
    local_file(root, argv[1])
    return argv[1]


def python_closure(root, entries):
    """静态追踪入口的本地 Python 依赖，不 import 或执行任何被分析模块。

    root 为仓库根 Path；entries 为相对此根的 .py 路径可迭代对象。
    返回 (本地路径 set[str], 排序后的外部顶层模块 list[str])。
    包 __init__.py、相对导入和直接脚本的同目录导入也会进入闭包。
    可选分支的 import 同样计入；动态导入和运行期修改搜索路径不在分析内。
    非法路径、运行产物目录或无效 Python 源码会报错，不产生文件。
    """
    pending, files, external = list(entries), set(), set()
    while pending:
        rel = pending.pop()
        if rel in files:
            continue
        require(Path(rel).parts[0] not in {'outputs', 'models', 'node_modules', '_site', 'private', 'secrets'} and
                'node_modules' not in Path(rel).parts, f'runtime/private/dependency directory cannot be published: {rel}')
        files.add(rel)
        path = local_file(root, rel)
        require(path.suffix == '.py', f'not Python: {rel}')
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=rel)
        # -m 和包导入也会执行父包初始化；只收集入口本身会漏掉这些源码。
        for parent in Path(rel).parents:
            init = (parent / '__init__.py').as_posix()
            if parent != Path('.') and (root / init).is_file() and init not in files:
                pending.append(init)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    parts = list(Path(rel).parent.parts)
                    require(node.level <= len(parts), f'relative import outside repository: {rel}')
                    # 一点是当前包；两点才去掉一层父目录，故这里保留 +1。
                    base = '.'.join(parts[:len(parts)-node.level+1] + ([base] if base else []))
                names = [base] + [base + '.' + a.name for a in node.names if a.name != '*']
            for name in names:
                candidates = [name.replace('.', '/') + '.py', name.replace('.', '/') + '/__init__.py']
                # Direct-script sibling imports (legacy examples).
                candidates += [(Path(rel).parent / c).as_posix() for c in list(candidates)]
                match = next((c for c in candidates if (root / c).is_file()), None)
                if match:
                    pending.append(match)
                elif name and name.split('.')[0] not in getattr(sys, 'stdlib_module_names', set()):
                    if not (root / name.split('.')[0]).is_dir():
                        external.add(name.split('.')[0])
    return files, sorted(external)


def command(row):
    """将记录的 argv 转为可复制的 POSIX 引用字符串；仅展示，不用于执行解析。"""
    return shlex.join(row['argv'])


def search_text(row):
    """把已补齐记录的标题、来源、路径、符号、说明、argv 和依赖拼成搜索字符串。"""
    return ' '.join([row[k] for k in ('id', 'title', 'source', 'file', 'focus', 'note')] + row['argv'] + row['dependencies'])


def load(root=ROOT, require_all=False):
    """读取并校验根目录快照与六组 catalog，返回 (rows, missing, index)。

    rows 是新建的字典列表：保留原字段，并补齐 group/origin/canonical、
    lecture 来源字典、start/end 行号、dependencies 外部模块和 python_files。
    reading 的行号为 None、文件/命令为空；其他记录必须定位到真实定义和入口。
    missing 是缺文件的分类名列表；index 是原快照字典。require_all=True
    还要求六组非空且覆盖所有非重定向原文，而不只是六个文件存在。
    只读 JSON/Python；契约不符抛 ValueError，I/O、JSON、AST 错误向上传播。
    """
    index = json.loads((root / 'lecture-index.json').read_text(encoding='utf-8'))
    require(index['repository'] == 'daiwk/collections' and
            index['base'] == 'https://daiwk.github.io/collections/learning/llm-interview/' and
            re.fullmatch(r'[0-9a-f]{40}', index['commit']) is not None, 'unrecognized lecture snapshot origin')
    upstream = {item['source']: item for item in index['entries']}
    require(len(upstream) == len(index['entries']), 'duplicate upstream source')
    rows, seen, seen_sources, missing = [], set(), set(), []
    for group in GROUPS:
        catalog = root / 'examples' / group / 'catalog.json'
        if not catalog.is_file():
            missing.append(group)
            continue
        local_file(root, catalog.relative_to(root).as_posix())
        records = json.loads(catalog.read_text(encoding='utf-8'))
        require(isinstance(records, list), f'{group}: catalog must be an array')
        require(not require_all or bool(records), f'{group}: empty catalog is not integrated coverage')
        for original in records:
            require(isinstance(original, dict) and FIELDS <= original.keys(), f'{group}: missing required fields')
            row = dict(original)
            require(all(isinstance(row[f], str) for f in FIELDS - {'argv'}), f'{group}: fields must be strings')
            ident = row['id']
            require(SLUG.fullmatch(ident) is not None and ident not in seen, f'invalid/duplicate id: {ident}')
            source = source_key(row['source'])
            relative_path(source)
            require(source in upstream and Path(source).stem == ident and source not in seen_sources,
                    f'{ident}: source not in reviewed lecture index or duplicate: {source}')
            require(row['title'] == upstream[source]['title'], f'{ident}: title differs from original: {upstream[source]["title"]}')
            require(row['kind'] in ('runnable', 'shared', 'reading'), f'{ident}: invalid kind')
            require(bool(row['note'].strip()), f'{ident}: note is required')
            row.update(source=source, group=group, origin=index['base'] + source,
                       canonical=index['base'] + upstream[source]['canonical'], lecture=upstream[source])
            if row['kind'] == 'reading':
                require(row['file'] == row['focus'] == row['expect'] == '' and row['argv'] == [], f'{ident}: invalid reading fields')
                row.update(start=None, end=None, dependencies=[], python_files=[])
            else:
                require(row['file'].endswith('.py') and bool(row['focus']) and bool(row['expect'].strip()), f'{ident}: missing code/validation')
                path = local_file(root, row['file'])
                start, end = locate(ast.parse(path.read_text(encoding='utf-8'), filename=row['file']), row['focus'])
                entry = entry_file(root, row['argv'])
                files, deps = python_closure(root, [entry, row['file']])
                row.update(start=start, end=end, dependencies=deps, python_files=sorted(files))
            rows.append(row)
            seen.add(ident)
            seen_sources.add(source)
    require(not require_all or not missing, 'missing catalogs: ' + ', '.join(missing))
    # 上游四个旧文件是合篇的重定向，不是新增文章；其余每篇都必须明确归类。
    expected = {item['source'] for item in index['entries'] if item['source'] == item['canonical']}
    require(not require_all or expected <= seen_sources,
            'unmapped articles: ' + ', '.join(sorted(expected - seen_sources)))
    return rows, missing, index


def mapping(rows, missing, index):
    """将 load 的三项结果转为可 JSON 序列化的双向映射字典，不写文件。

    topics 每项含原文 URL、专题相对路径/永久链接、argv、依赖及源码行号。
    code 相对发布根目录并带 #L 起行；reading 的 code 为空、行号为 None。
    """
    return dict(schema_version=1, upstream={k: index[k] for k in ('repository', 'ref', 'commit', 'base')},
                missing_catalogs=missing, topics=[dict(id=r['id'], title=r['title'], group=r['group'], kind=r['kind'],
                    source=r['source'], source_url=r['origin'], canonical_source_url=r['canonical'],
                    source_track=r['lecture']['track'], source_section=r['lecture']['section'],
                    lecture_sources=r['lecture']['lectures'], related_ids=r['lecture']['related'],
                    topic=f'topics/{r["id"]}/', permalink=f'https://daiwk.github.io/coding-practice/topics/{r["id"]}/',
                    file=r['file'], focus=r['focus'], line_start=r['start'], line_end=r['end'],
                    code=f'{r["file"]}.html#L{r["start"]}' if r['file'] else '', argv=r['argv'],
                    expect=r['expect'], note=r['note'], dependencies=r['dependencies']) for r in rows])
