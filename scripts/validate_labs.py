"""Reproduce CPU integration checks; logs/artifacts live outside the repository.

Requires existing PyTorch and Node. No package/model download, GPU or publish.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = Path(tempfile.mkdtemp(prefix='coding-practice-validation-'))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    p = sys.executable
    commands = [
        [p,'-m','unittest','discover','-s',folder,'-p','test_*.py','-v']
        for folder in ('interview/foundations','interview/post-training','interview/agents/tests','interview/systems')
    ]
    commands += [
        ['node','--test','interview/foundations/test_demo.cjs'],
        ['node','interview/post-training/test_demo.js'],
        ['node','interview/agents/tests/test_ui.cjs'],
        ['node','interview/systems/assets/test_labs.cjs'],
        [p,'interview/agents/export_demo.py','--check'],
        [p,'interview/agents/validate_site.py'],
        [p,'interview/systems/verify.py','--strict-integration'],
        [p,'-m','interview.foundations.attention_lab'],
        [p,'-m','interview.foundations.packing_lab'],
        [p,'interview/post-training/examples.py'],
        [p,'interview/agents/runtime.py','--scenario','crash'],
        [p,'interview/agents/evaluate.py','--variant','no-isolation'],
        [p,'interview/systems/training/lab.py'],
        [p,'interview/systems/inference/lab.py'],
        [p,'-m','llm_lab.checks'],
        [p,'-m','llm_lab.attention','--device','cpu','--benchmark','--length','32','--repeats','2'],
        [p,'-m','llm_lab.train','--config','configs/smoke.json','--device','cpu','--precision','fp32','--steps','2','--output',str(output/'train')],
        [p,'-m','llm_lab.serving','--device','cpu','--checkpoint',str(output/'train/model.pt'),'--prompt-length','8','--new-tokens','3','--repeats','1'],
        [p,'-m','llm_lab.memory'],
        [p,'-m','llm_lab.moe','--device','cpu','--collapse','--capacity-factor','0.5'],
        [p,'-m','torch.distributed.run','--standalone','--nproc-per-node=2','-m','llm_lab.train',
         '--strategy','ddp','--backend','gloo','--device','cpu','--precision','fp32',
         '--dim','32','--layers','1','--heads','4','--kv-heads','2','--hidden-dim','64',
         '--seq-len','16','--batch-size','2','--steps','2','--output',str(output/'ddp')],
    ]
    for method in ('sft','dpo','lora','ppo','grpo'):
        command = [p,'-m','llm_lab.posttrain','--device','cpu','--method',method,'--steps','2','--batch-size','4','--output',str(output/method)]
        if method in ('dpo','lora'): command += ['--init',str(output/'sft/model.pt')]
        commands.append(command)
    commands += [[p,'-m','llm_lab.retrieval','--task',t] for t in ('evaluate','rag','agent')]
    commands += [[p,'-m','llm_lab.diagnostics','--task',t] for t in ('scaling','reward','evaluation','recommendation','updates')]
    results=[]
    for i,command in enumerate(commands):
        run=subprocess.run(command,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (output/f'{i+1:02}.log').write_text(run.stdout)
        results.append({'command':shlex.join(command),'returncode':run.returncode,'log':f'{i+1:02}.log'})
        print(f'{"PASS" if run.returncode==0 else "FAIL"} {i+1:02} {shlex.join(command)}',flush=True)
        if run.returncode: print(run.stdout,flush=True)
    (output/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    print(f'Validation evidence directory: {output}',flush=True)
    assert all(x['returncode']==0 for x in results), 'some checks failed; inspect logs'


if __name__ == '__main__':
    main()
