"""Read public upstream metadata with gh; never import or run upstream code.

Only short titles, paths and relationships are retained, not lesson bodies.
Network access is opt-in here; builds use the committed snapshot offline.
"""
import argparse
import ast
import base64
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = 'daiwk/collections'
PREFIX = 'learning/llm-interview/'
TRACKS = ('foundations', 'algorithm', 'models', 'training', 'serving', 'agents', 'practice')


def api(path):
    return json.loads(subprocess.check_output(['gh', 'api', f'repos/{REPO}/{path}'], text=True))


def content(path, ref):
    data = api(f'contents/{path}?ref={ref}')
    return base64.b64decode(data['content']).decode('utf-8')


def snapshot(ref):
    commit = api(f'commits/{ref}')['sha']
    tree = api(f'git/trees/{commit}?recursive=1')
    assert not tree.get('truncated'), 'upstream tree truncated'
    paths = {row['path'] for row in tree['tree'] if row['type'] == 'blob'}
    # CHAPTERS contains literal merged titles and aliases. literal_eval only.
    syntax = ast.parse(content('gen_learning.py', commit))
    chapters = next(ast.literal_eval(node.value) for node in syntax.body
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'CHAPTERS' for t in node.targets))
    aliases = {value[0]: key for key, value in chapters.items()}
    rows, by_id = [], {}
    for track in TRACKS:
        data = json.loads(content(PREFIX + '_source/' + track + '.json', commit))
        for section in data['sections']:
            for lesson in section['lessons']:
                ident = lesson['id']
                path = f'{track}/{section["id"]}/{ident}.html'
                assert PREFIX + path in paths, path
                row = dict(id=ident, source=path, title=chapters[ident][1] if ident in chapters else lesson['title'],
                           track=track, track_title=data['title'], section=section['title'],
                           related=lesson.get('related', []), lectures=[], canonical=path)
                rows.append(row)
                by_id[ident] = row
    for child, parent in aliases.items():
        by_id[child]['canonical'] = by_id[parent]['source'] + '#second'
    for resource in json.loads(content(PREFIX + '_source/deep-dives.json', commit)):
        path = resource['path']
        assert PREFIX + path in paths, path
        primary = by_id[resource['lessons'][0]]
        rows.append(dict(id=Path(path).stem, source=path, title=resource['title'], track=primary['track'],
                         track_title=primary['track_title'], section=primary['section'],
                         related=resource['lessons'], lectures=[], canonical=path))
        for ident in resource['lessons']:
            by_id[ident]['lectures'].append(path)
    return dict(repository=REPO, ref='master', commit=commit, base='https://daiwk.github.io/collections/learning/llm-interview/',
                entries=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', default='master')
    parser.add_argument('--output', type=Path, default=ROOT / 'lecture-index.json')
    args = parser.parse_args()
    result = snapshot(args.ref)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Read {len(result["entries"])} public paths at {result["commit"]}; review snapshot diff before committing')
