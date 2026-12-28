"""按命题导出社招映射；不复制题目或参考答案，不把机制子集标成整题实现。"""
import argparse
import ast
import json
from topic_catalog import ROOT, load, locate


def load_social():
    """读取根目录社招 JSON 的 entries 列表；断言恰有 25 个不同 ID，不写文件。"""
    records = json.loads((ROOT / 'social-interview.json').read_text(encoding='utf-8'))['entries']
    assert len(records) == len({r['id'] for r in records}) == 25
    return records


def render():
    """返回 25 道社招命题的 Markdown 关联表，不执行示例或写盘。

    读取社招记录、严格专题目录及 interview_cases 的 AST，定位七种 case 的
    真实函数首尾行；其他条目关联机制子集，并保留各题未覆盖边界。
    """
    records = load_social()
    rows = {r['id']: r for r in load(require_all=True)[0]}
    tree = ast.parse((ROOT / 'examples/interview_cases.py').read_text(encoding='utf-8'))
    lines = ['# 社招页：按命题找代码', '',
             '来源为知识主站 [25 道社招题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html)。题目、参考解法和岗位判断只在原站维护。', '',
             '这里新增的是七道手写命题的标准库参考与断言；其余十八题关联能实跑的机制子集，**不宣称整题完成**。各题未覆盖内容逐项写明。主观题不硬造脚本，GPU、线上增益和真实模型质量不以 CPU 小例子替代。', '',
             'Python ≥3.10，无需 pip：在仓库根运行下列命令。统一测试为 `python -m unittest examples.test_interview_cases -v`。', '']
    functions = {'tokens': 'token_loss', 'attention': 'attend', 'batch': 'batches', 'sql': 'conversion',
                 'sampling': 'nucleus', 'dag': 'makespan', 'auc': 'auc'}
    for record in records:
        lines += ['## ' + record['id'], '', '**' + record['title'] + '**', '',
                  '[原题](https://daiwk.github.io/collections/learning/llm-interview/' + record['source'] + ')', '', record['scope'], '']
        if record['case']:
            start, end = locate(tree, functions[record['case']])
            lines += ['```bash', 'python -m examples.interview_cases --case ' + record['case'], '```', '',
                      '核对：' + record['expect'] + '。', '',
                      f'[实际源码：{functions[record["case"]]}，L{start}–{end}](../examples/interview_cases.py.html#L{start})。', '']
        for topic in record['topics']:
            row = rows[topic]
            lines += [f'- [{row["title"]}](../topics/{topic}/)：`python scripts/topics.py run {topic}`；阅读 `{row["focus"]}`。']
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = ROOT / 'docs/SOCIAL_INTERVIEW.md'
    result = render()
    if args.check:
        assert path.read_text(encoding='utf-8') == result, '运行 python scripts/social_report.py 更新命题映射'
    else:
        path.write_text(result, encoding='utf-8')
    print('PASS 25 social question mappings')
