"""Execute documented CPU commands from the one catalog, with private logs.

Run from a disposable clean checkout in the activated CPU venv. Does not install
packages, use GPU, fetch a model or execute optional HF/NCCL training.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from example_catalog import EXAMPLES


def main():
    """执行 EXAMPLES 的旧文档命令并核对输出契约，成功返回 None。

    跳过会安装依赖的 build 配置；命令以 shlex 拆成 argv，再用当前 Python，
    不经 shell。cwd 为仓库根、CUDA 禁用，日志/results.json 写新临时目录；
    训练子命令仍会写 outputs/quickstart-*，因此必须在一次性检出运行。
    最后断言退出码、attention JSON 误差 <2e-5 与已知测试数量；失败抛异常。
    """
    root = Path(__file__).resolve().parents[1]
    logs = Path(tempfile.mkdtemp(prefix='cp-documented-commands-'))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    results = []
    attention_stdout = None
    for key, item in EXAMPLES.items():
        if key == 'build':
            continue  # Install/build is verified separately, never pip-install implicitly.
        for i, text in enumerate(item['commands'], 1):
            argv = shlex.split(text)
            if argv[0] == 'python':
                argv[0] = sys.executable
            run = subprocess.run(argv, cwd=root, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            name = f'{key}-{i}.log'
            (logs/name).write_text(run.stdout + ('\n[stderr]\n' + run.stderr if run.stderr else ''))
            if key == 'attention': attention_stdout = run.stdout
            results.append(dict(profile=key, command=text, exit_code=run.returncode, log=name))
            print(f'{"PASS" if run.returncode == 0 else "FAIL"} {key}: {text}', flush=True)
            if run.returncode:
                print(run.stdout + run.stderr, flush=True)
    (logs/'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2)+'\n')
    print(f'Private evidence: {logs}', flush=True)
    assert all(r['exit_code'] == 0 for r in results), 'documented command failed'
    attention = json.loads(attention_stdout)
    assert attention['device'] == 'cpu'
    for key in ('output_and_gradient', 'future_leakage', 'rope_relative_position'):
        assert attention[key] == 'passed'
    assert max(attention['cached_chunk_max_error'].values()) < 2e-5
    for key, count in [('foundation-tests', 27), ('post-tests', 12), ('agent-tests', 23), ('systems-tests', 15), ('checks', 8)]:
        output = (logs/f'{key}-1.log').read_text()
        assert f'Ran {count} tests' in output and '\nOK' in output, key
    print(f'PASS {len(results)} documented command lines, attention JSON and test-count contracts', flush=True)


if __name__ == '__main__':
    main()
