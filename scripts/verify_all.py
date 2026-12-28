"""统一 CPU 验收入口：逐文章命令、六组单测、社招手写题和旧模块回归。

必须在激活的独立 CPU venv 和一次性干净克隆中运行；不安装软件，不下载模型。
所有 stdout/stderr 写入私有临时目录。共享 argv 仍逐文章执行，不用命令数冒充实现数。
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from topic_catalog import ROOT, load


def main():
    """读取 CLI，在当前 CPU 解释器下逐文章执行 argv 并汇总，返回 0 或 1。

    输入来自严格 catalog、七种社招 case 和六组测试；可选参数追加组验证器/旧回归。
    共享命令也逐记录执行，不去重。每条命令 cwd 为仓库根，超时 1800 秒，
    stdout/stderr 写权限 0700 的新临时证据目录；子进程可写各自约定的实验产物。
    超时记 -1 并继续，最终写含环境、命令、日志名、退出码的 results.json 并打印位置。
    不安装依赖；目录错误或无法启动进程等未捕获异常直接向上传播。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy', action='store_true', help='另跑旧模块全部文档命令及扩展回归')
    parser.add_argument('--group-verifiers', action='store_true', help='另跑各组 README 验证器及补充实验')
    args = parser.parse_args()
    rows, _, _ = load(require_all=True)
    evidence = Path(tempfile.mkdtemp(prefix='codebook-cpu-'))
    evidence.chmod(0o700)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    commands = [(r['id'], r['argv']) for r in rows if r['argv']]
    commands += [('interview-' + case, ['python', '-m', 'examples.interview_cases', '--case', case])
                 for case in ('auc', 'tokens', 'attention', 'batch', 'sql', 'sampling', 'dag')]
    # 显式顶层目录使测试按 examples.group 导入，保留测试里的相对 import。
    commands += [('tests-' + group, ['python', '-m', 'unittest', 'discover', '-s', 'examples/' + group, '-t', '.', '-p', 'test_*.py', '-v'])
                 for group in ('foundations', 'alignment', 'agents', 'training', 'serving', 'models')]
    commands += [('tests-interview', ['python', '-m', 'unittest', 'examples.test_interview_cases', '-v'])]
    if args.group_verifiers:
        commands += [('verify-' + name, ['python', '-m', name]) for name in (
            'examples.foundations.verify', 'examples.alignment.verify_catalog', 'examples.agents.verify',
            'examples.training.verify', 'examples.serving.validate', 'examples.models.verify')]
        commands += [('extra-' + module + '-' + case, ['python', '-m', module, '--case', case]) for module, case in (
            ('examples.foundations.pretraining', 'accumulation'), ('examples.serving.attention', 'timing'))]
    if args.legacy:
        commands += [('old-docs', ['python', 'scripts/verify_examples.py']),
                     ('old-regression', ['python', 'scripts/validate_labs.py'])]
    results = []
    for number, (name, argv) in enumerate(commands, 1):
        command = [sys.executable, *argv[1:]] if argv[0] == 'python' else argv
        try:
            run = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=1800)
            stdout, stderr, code = run.stdout, run.stderr, run.returncode
        except subprocess.TimeoutExpired as error:
            stdout, stderr, code = str(error.stdout or ''), 'TIMEOUT ' + str(error.stderr or ''), -1
        log = f'{number:03}-{name}.log'
        (evidence / log).write_text(stdout + '\n[stderr]\n' + stderr, encoding='utf-8')
        results.append(dict(id=name, argv=argv, exit_code=code, log=log))
        print(f'{"PASS" if code == 0 else "FAIL"} {number}/{len(commands)} {name}', flush=True)
    report = dict(utc=datetime.now(timezone.utc).isoformat(), python=sys.version, platform=platform.platform(),
                  commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  environment={k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                  records=len(rows), runnable_articles=sum(bool(r['argv']) for r in rows),
                  distinct_argv=len({tuple(r['argv']) for r in rows if r['argv']}),
                  reading=[r['id'] for r in rows if not r['argv']], commands=results,
                  passed=sum(x['exit_code'] == 0 for x in results), failed=sum(x['exit_code'] != 0 for x in results))
    (evidence / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Evidence: {evidence}; passed={report["passed"]}; failed={report["failed"]}', flush=True)
    return int(report['failed'] != 0)


if __name__ == '__main__':
    raise SystemExit(main())
