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
    if not condition:
        raise ValueError(message)


def relative_path(value):
    require(isinstance(value, str) and bool(value) and '\\' not in value, f'invalid path: {value!r}')
    path = PurePosixPath(value)
    require(not path.is_absolute() and path.as_posix() == value and
            not any(p.startswith('.') for p in path.parts), f'unsafe path: {value!r}')
    require(not any(c in value for c in '\x00\r\n?#:%'), f'unsafe path: {value!r}')
    return path


def local_file(root, rel):
    path = root / relative_path(rel)
    require(path.is_file() and path.resolve().is_relative_to(root.resolve()), f'missing/outside source: {rel}')
    require(not any(p.is_symlink() for p in [path, *path.parents] if p != root.parent), f'symlink source: {rel}')
    return path


def source_key(value):
    prefix = 'learning/llm-interview/'
    return value[len(prefix):] if value.startswith(prefix) else value


def symbols(tree):
    result = {}
    def visit(body, prefix=''):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + node.name
                result[name] = (node.lineno, node.end_lineno)
                visit(node.body, name + '.')
    visit(tree.body)
    return result


def locate(tree, focus):
    found = symbols(tree)
    if focus in found:
        return found[focus]
    matches = [span for name, span in found.items() if name.rsplit('.', 1)[-1] == focus]
    require(len(matches) == 1, f'focus must name one real function/class: {focus!r}')
    return matches[0]


def module_file(root, module):
    require(re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*', module) is not None, f'invalid module {module!r}')
    for candidate in (module.replace('.', '/') + '.py', module.replace('.', '/') + '/__main__.py'):
        if (root / candidate).is_file():
            local_file(root, candidate)
            return candidate
    raise ValueError(f'module has no local entry: {module}')


def entry_file(root, argv):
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
    """Return local Python dependencies and external import names, without importlib."""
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
        # Package initializers also execute when a module is run/imported.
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
    # shlex.join renders a POSIX copyable command; execution never parses it.
    return shlex.join(row['argv'])


def search_text(row):
    return ' '.join([row[k] for k in ('id', 'title', 'source', 'file', 'focus', 'note')] + row['argv'] + row['dependencies'])


def load(root=ROOT, require_all=False):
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
    return dict(schema_version=1, upstream={k: index[k] for k in ('repository', 'ref', 'commit', 'base')},
                missing_catalogs=missing, topics=[dict(id=r['id'], title=r['title'], group=r['group'], kind=r['kind'],
                    source=r['source'], source_url=r['origin'], canonical_source_url=r['canonical'],
                    source_track=r['lecture']['track'], source_section=r['lecture']['section'],
                    lecture_sources=r['lecture']['lectures'], related_ids=r['lecture']['related'],
                    topic=f'topics/{r["id"]}/', permalink=f'https://daiwk.github.io/coding-practice/topics/{r["id"]}/',
                    file=r['file'], focus=r['focus'], line_start=r['start'], line_end=r['end'],
                    code=f'{r["file"]}.html#L{r["start"]}' if r['file'] else '', argv=r['argv'],
                    expect=r['expect'], note=r['note'], dependencies=r['dependencies']) for r in rows])
