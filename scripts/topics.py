"""Find and run reviewed topics from the repository root (standard library only)."""
import argparse
import json
import subprocess
import sys

from topic_catalog import GROUPS, ROOT, command, load, mapping, search_text


def main(argv=None):
    """解析参数列表（None 表示进程 argv），查找/展示/校验目录或执行一条记录。

    list 的词项取交集，export 打印 JSON；show/run 打印来源、命令及预期。
    run 使用当前 Python 和字面 argv，cwd 固定仓库根，不经 shell 或安装依赖；
    子进程可能产生其 CLI 约定的文件，返回它的退出码。普通成功返回 0，
    目录/I/O/语法错误打印 stderr 并返回 2；参数错误由 argparse 抛 SystemExit。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    listing = sub.add_parser('list', help='按标题、路径、函数名搜索')
    listing.add_argument('query', nargs='?', default='')
    listing.add_argument('--group', choices=GROUPS)
    listing.add_argument('--json', action='store_true')
    for action in ('show', 'run'):
        sub.add_parser(action).add_argument('id')
    check = sub.add_parser('check', help='校验来源、入口、函数名和依赖路径，不执行示例')
    check.add_argument('--require-all', action='store_true')
    sub.add_parser('export', help='输出与站点相同的双向映射 JSON')
    args = parser.parse_args(argv)
    try:
        rows, missing, index = load(require_all=getattr(args, 'require_all', False))
        if args.action == 'export':
            print(json.dumps(mapping(rows, missing, index), ensure_ascii=False, indent=2))
        elif args.action == 'list':
            terms = args.query.casefold().split()
            result = [r for r in rows if (not args.group or r['group'] == args.group) and
                      all(term in search_text(r).casefold() for term in terms)]
            if args.json:
                print(json.dumps(mapping(result, missing, index)['topics'], ensure_ascii=False, indent=2))
            else:
                for row in result:
                    print(f'{row["id"]}\t{row["kind"]}\t{row["title"]}\t{row["file"] or row["note"]}')
                if not result:
                    print('没有匹配；尝试缩短关键词或去掉 --group。')
        elif args.action == 'check':
            print(f'PASS {len(rows)} 条记录：来源、唯一 ID、AST 函数行号与本地 Python 入口已校验（未执行）')
        else:
            row = next((r for r in rows if r['id'] == args.id), None)
            if row is None:
                parser.error('未找到专题；先用 list 搜索完整 ID')
            print(f'{row["title"]}\n原文：{row["origin"]}\n说明：{row["note"]}', flush=True)
            if row['kind'] == 'reading':
                if args.action == 'run':
                    parser.error('此条仅保留阅读说明，没有可执行入口')
            else:
                print(f'阅读：{row["file"]}:{row["start"]}-{row["end"]} ({row["focus"]})\n'
                      f'命令：{command(row)}\n预期：{row["expect"]}', flush=True)
                if args.action == 'run':
                    # Fixed interpreter, literal argv, fixed cwd; never shell=True.
                    return subprocess.run([sys.executable, *row['argv'][1:]], cwd=ROOT, check=False).returncode
        if missing:
            print('尚未接入 catalog：' + ', '.join(missing), file=sys.stderr)
        return 0
    except (ValueError, OSError, json.JSONDecodeError, SyntaxError) as error:
        print(f'目录错误：{error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
