"""Catalog contract and safety regressions. Fixtures live only in TemporaryDirectory."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from topic_catalog import ROOT, command, entry_file, load, mapping, python_closure
from topic_site import directory, topic
import topics


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cp-catalog-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copyfile(ROOT / 'lecture-index.json', self.root / 'lecture-index.json')
        # Real upstream path/title, existing local implementation, no fake published entry.
        self.record = dict(id='training-collectives', source='training/distributed-training/training-collectives.html',
                           title='NCCL Collective 与 Ring 估算', kind='shared', file='interview/systems/training/lab.py',
                           argv=['python', 'interview/systems/training/lab.py'], focus='main',
                           expect='18 ticks（仅用于此临时索引接线测试）', note='接线测试使用现有解析模拟，不运行 GPU 通信。')
        source = ROOT / self.record['file']
        target = self.root / self.record['file']
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)
        self.path = self.root / 'examples/training/catalog.json'
        self.path.parent.mkdir(parents=True)
        self.save([self.record])

    def save(self, records):
        self.path.write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')

    def test_real_code_focus_and_mapping(self):
        rows, missing, index = load(self.root)
        row = rows[0]
        source = (self.root / row['file']).read_text().splitlines()
        self.assertTrue(source[row['start'] - 1].startswith('def main('))
        self.assertGreater(row['end'], row['start'])
        result = mapping(rows, missing, index)['topics'][0]
        self.assertEqual(result['permalink'], 'https://daiwk.github.io/coding-practice/topics/training-collectives/')
        self.assertEqual(result['code'], row['file'] + '.html#L' + str(row['start']))
        self.assertEqual(result['argv'], row['argv'])
        self.assertIn('training-collectives.html', result['source_url'])
        self.assertIn('foundations', missing)

    def test_required_catalogs(self):
        with self.assertRaisesRegex(ValueError, 'missing catalogs'):
            load(self.root, require_all=True)

    def test_all_groups_cannot_hide_unmapped_articles(self):
        # 六个非空文件不等于覆盖全部文章；用六条真实来源构造缺篇夹具。
        from topic_catalog import GROUPS
        entries = json.loads((self.root / 'lecture-index.json').read_text())['entries']
        for group, entry in zip(GROUPS, entries):
            catalog = self.root / 'examples' / group / 'catalog.json'
            catalog.parent.mkdir(parents=True, exist_ok=True)
            row = dict(self.record, id=entry['id'], source=entry['source'], title=entry['title'])
            catalog.write_text(json.dumps([row]))
        with self.assertRaisesRegex(ValueError, 'unmapped articles'):
            load(self.root, require_all=True)

    def test_chapter_migration_preserves_notes_or_refuses_unknown_content(self):
        import build_curriculum
        shutil.copyfile(ROOT / 'llm_lab/curriculum.py', self.root / 'curriculum.py')
        (self.root / 'llm_lab').mkdir()
        shutil.copyfile(self.root / 'curriculum.py', self.root / 'llm_lab/curriculum.py')
        real = load(ROOT, require_all=True)
        with patch.object(build_curriculum, 'ROOT', self.root), patch.object(build_curriculum, 'load', return_value=real):
            pages = build_curriculum.artifacts()
            chapter = self.root / 'chapters/b01_attention/README.md'
            chapter.parent.mkdir(parents=True)
            chapter.write_text(pages[chapter] + '我的逐步推导与结果。\n')
            self.assertTrue(build_curriculum.artifacts()[chapter].endswith('我的逐步推导与结果。\n'))
            chapter.write_text('这不是可替换的旧模板。\n')
            with self.assertRaisesRegex(ValueError, '非模板个人内容'):
                build_curriculum.artifacts()
            self.assertEqual(chapter.read_text(), '这不是可替换的旧模板。\n')

    def test_reading_and_empty_fields(self):
        reading = dict(self.record, kind='reading', file='', focus='', argv=[], expect='', note='本条测试只检查阅读说明，不提供执行器。')
        self.save([reading])
        rows, _, _ = load(self.root)
        self.assertEqual(rows[0]['python_files'], [])
        self.assertNotIn('source-code', topic(rows[0], rows, self.root))
        self.save([dict(reading, argv=['python', '-c', 'pass'])])
        with self.assertRaisesRegex(ValueError, 'invalid reading'):
            load(self.root)

    def test_duplicate_and_mismatched_records_fail(self):
        for changes in ({'id': 'wrong'}, {'title': '编造标题'}, {'focus': 'not_a_function'},
                        {'source': '../training.html'}, {'file': '../leak.py'}, {'argv': ['sh', '-c', 'echo unsafe']},
                        {'argv': ['python', '-c', 'print(1)']}, {'kind': 'fake'}, {'argv': 'python file.py'}):
            with self.subTest(changes=changes):
                self.save([dict(self.record, **changes)])
                with self.assertRaises((ValueError, TypeError)):
                    load(self.root)
        self.save([self.record, self.record])
        with self.assertRaisesRegex(ValueError, 'duplicate id'):
            load(self.root)

    def test_symlink_and_parent_traversal_fail(self):
        (self.root / 'alias.py').symlink_to(self.root / self.record['file'])
        self.save([dict(self.record, file='alias.py')])
        with self.assertRaisesRegex(ValueError, 'symlink'):
            load(self.root)
        for arg in ['/outside.py', './entry.py', '../entry.py', 'a/../entry.py', 'a\\entry.py']:
            with self.assertRaises(ValueError):
                entry_file(self.root, ['python', arg])
        for argument in ['/outside', '--output=/outside', 'C:\\outside', '--output=C:\\outside']:
            with self.assertRaisesRegex(ValueError, 'absolute paths'):
                entry_file(self.root, [*self.record['argv'], argument])

    def test_runtime_output_is_not_a_source_publication(self):
        output = self.root / 'outputs/private.py'
        output.parent.mkdir()
        output.write_text('def main():\n    pass\n')
        self.save([dict(self.record, file='outputs/private.py', argv=['python', 'outputs/private.py'])])
        with self.assertRaisesRegex(ValueError, 'cannot be published'):
            load(self.root)

    def test_qualified_class_and_relative_imports(self):
        package = self.root / 'examples/training'
        (package / '__init__.py').write_text('')
        (package / 'helper.py').write_text('import math\nclass Ring:\n    def estimate(self):\n        return math.pi\n')
        (package / 'entry.py').write_text('from .helper import Ring\nimport torch\n')
        files, deps = python_closure(self.root, ['examples/training/entry.py'])
        self.assertIn('examples/training/helper.py', files)
        self.assertIn('examples/training/__init__.py', files)
        self.assertEqual(deps, ['torch'])
        self.save([dict(self.record, file='examples/training/helper.py', focus='Ring.estimate',
                        argv=['python', '-m', 'examples.training.entry'])])
        rows, _, _ = load(self.root)
        self.assertEqual((rows[0]['start'], rows[0]['end']), (3, 4))

    def test_shell_copy_and_html_escape(self):
        record = dict(self.record, note='<script>bad & text</script>', argv=self.record['argv'] + ['$(touch forbidden); & "'])
        self.save([record])
        rows, missing, index = load(self.root)
        import shlex
        self.assertEqual(shlex.split(command(rows[0])), record['argv'])
        page = topic(rows[0], rows, self.root)
        home = directory(rows, missing, index, [])
        self.assertNotIn('<script>bad', page + home)
        self.assertIn('&lt;script&gt;', page)
        self.assertIn('data-source-path="../../interview/', page)
        self.assertIn('data-topic="training-collectives"', home)

    def test_runner_literal_argv_and_return_code(self):
        rows, missing, index = load(self.root)
        with patch.object(topics, 'load', return_value=(rows, missing, index)), patch.object(topics.subprocess, 'run') as run:
            run.return_value.returncode = 7
            self.assertEqual(topics.main(['run', self.record['id']]), 7)
            run.assert_called_once_with([topics.sys.executable, *self.record['argv'][1:]], cwd=topics.ROOT, check=False)

    def test_snapshot_is_unique_and_all_links_relative(self):
        index = json.loads((ROOT / 'lecture-index.json').read_text())
        records = index['entries']
        self.assertEqual(len({r['source'] for r in records}), len(records))
        self.assertEqual(len({r['id'] for r in records}), len(records))
        sources = {r['source'] for r in records}
        for row in records:
            self.assertEqual(Path(row['source']).stem, row['id'])
            self.assertIn(row['canonical'].split('#')[0], sources)
            self.assertTrue(set(row['lectures']) <= sources)
        self.assertTrue(any('#second' in r['canonical'] for r in records), 'merged upstream aliases remain traceable')


if __name__ == '__main__':
    unittest.main(verbosity=2)
