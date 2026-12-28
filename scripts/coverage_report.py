"""从唯一 catalog 生成逐文章审核表；区分文章、命令、符号，不宣称完整系统实现。"""
import argparse
from collections import Counter
from pathlib import Path
from topic_catalog import ROOT, load


def render():
    """读取严格 catalog 与固定来源，返回逐文章审核表 Markdown，不写文件。

    区分 canonical 文章与重定向别名，分别统计记录、不同 argv 和文件/符号。
    源码链接采用本次 AST 行号；数据缺失或校验失败向上传播。
    """
    rows, _, index = load(require_all=True)
    by_source = {r['source']: r for r in rows}
    articles = [r for r in index['entries'] if r['source'] == r['canonical']]
    aliases = [r for r in index['entries'] if r['source'] != r['canonical']]
    missing = [r for r in articles if r['source'] not in by_source]
    counts = Counter(r['kind'] for r in rows)
    lines = ['# 原文章逐篇代码审计', '',
             '本表由 `python scripts/coverage_report.py` 生成。源码和机制边界以 catalog 为准；讲义正文留在知识主站。', '',
             f'固定来源：[{index["commit"][:12]}](https://github.com/daiwk/collections/tree/{index["commit"]}/learning/llm-interview)。', '',
             f'实际文章 {len(articles)} 篇（151 常规专题、24 深入讲义），另有 25 道社招题的[按命题映射](SOCIAL_INTERVIEW.md)。',
             f'当前分类：独立入口 {counts["runnable"]}、共用实现记录 {counts["shared"]}、纯阅读 {counts["reading"]}；未建立机制入口 {len(missing)}。',
             f'非空文章命令 {sum(bool(r["argv"]) for r in rows)}，不同 argv {len({tuple(r["argv"]) for r in rows if r["argv"]})}，不同文件/符号 {len({(r["file"],r["focus"]) for r in rows if r["file"]})}。这些数字都不是独立算法、模型或论文系统数量。', '',
             '“独立入口”只说明本篇有单独命令/阅读位置，并不表示文件中所有工具都独立重写。CPU 运算、合成时间、解析估计和未完成的论文特性在逐条边界中区分。', '',
             '| 原文章 | 分类与源码符号 | 核对结果 | 机制范围与未实现部分 |', '|---|---|---|---|']
    labels = {'runnable': '独立入口', 'shared': '共用实现', 'reading': '纯阅读'}
    # 表格单元格中的竖线会被当列分隔符，换行会切断当前行；只在展示时处理。
    escape = lambda value: value.replace('|', '\\|').replace('\n', ' ')
    for article in articles:
        row = by_source.get(article['source'])
        title = f'[{article["title"]}]({index["base"]}{article["source"]})'
        if row is None:
            lines.append(f'| {title} | 未补齐 | — | 没有有效目录记录 |')
            continue
        code = f'[{row["focus"]}](../{row["file"]})' if row['file'] else '不提供运行入口'
        lines.append(f'| {title} | [{labels[row["kind"]]}](../topics/{row["id"]}/) · {code} | {escape(row["expect"]) or "—"} | {escape(row["note"])} |')
    lines += ['', '## 历史地址（不另计文章或实现）', '']
    for alias in aliases:
        lines.append(f'- `{alias["source"]}` → [{alias["canonical"]}]({index["base"]}{alias["canonical"]})。复用主篇对应实现，不宣称新增文章。')
    lines += ['', '## 共用命令审核', '', '只列完全相同 argv；不同参数仍可能共用底层函数。', '']
    groups = {}
    for row in rows:
        if row['argv']:
            groups.setdefault(tuple(row['argv']), []).append(row)
    for argv, shared in groups.items():
        if len(shared) > 1:
            lines.append('- `' + ' '.join(argv) + '`：' + '、'.join(f'`{r["id"]}`（{r["focus"]}）' for r in shared) + '。')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = ROOT / 'docs/COVERAGE.md'
    text = render()
    if args.check:
        assert path.read_text(encoding='utf-8') == text, '运行 python scripts/coverage_report.py 更新逐篇表'
    else:
        path.write_text(text, encoding='utf-8')
    print('PASS article coverage report')
