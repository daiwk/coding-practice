"""Single source for generated getting-started docs and per-file run panels.

Commands use existing project CLIs (not a new opaque runner). No ML imports here.
"""
from pathlib import Path

SETUP = '''git clone https://github.com/daiwk/coding-practice.git
cd coding-practice
# 以下所有命令都在这个仓库根目录运行；Linux/macOS，Python 3.12
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1'''

# Same official wheel, alternative canonical host for slow index redirects.
CPU_WHEEL_FALLBACK = ('python -m pip install '
    'https://download.pytorch.org/whl/cpu/torch-2.5.1%2Bcpu-cp312-cp312-linux_x86_64.whl '
    '--index-url https://download.pytorch.org/whl/cpu')


def example(title, commands, expected, doc, dependency='torch', note=''):
    """将旧示例元数据封为字典；commands 是命令字符串列表，doc 相对仓库根。

    其余参数为标题、结果判据、依赖类别和边界说明字符串。这里只保存引用，
    不校验/复制 commands，也不安装 dependency 或执行命令。
    """
    return dict(title=title, commands=commands, expected=expected, doc=doc, dependency=dependency, note=note)


EXAMPLES = {
    'attention': example('注意力 / RoPE / KV cache', ['python -m llm_lab.attention --device cpu'],
        'JSON 中 device="cpu"，output_and_gradient / future_leakage / rope_relative_position 均为 "passed"；cached_chunk_max_error 是浮点小量（依平台略变）。',
        'chapters/b01_attention/README.md', note='已有 main 的真实 CLI；不要直接执行 python llm_lab/attention.py，否则相对导入会失败。这里是正确性结果，不是注意力热力图或 GPU 跑分。'),
    'train': example('两步微型训练（也调用 model/common/distributed）',
        ['python -m llm_lab.train --config configs/smoke.json --device cpu --precision fp32 --steps 2 --output outputs/quickstart-train'],
        '打印 "step": 1、"step": 2 和最终 JSON；outputs/quickstart-train/ 下生成 model.pt、summary.json 等。', 'chapters/b04_optimization/README.md',
        note='纯模块没有独立 main 时由此 CLI 调用；只检查可运行，不证明两步收敛。重复实验请换 --output，不覆盖已有结果。'),
    'serving': example('训练后比较 full/cache greedy',
        ['python -m llm_lab.train --config configs/smoke.json --device cpu --precision fp32 --steps 2 --output outputs/quickstart-serving',
         'python -m llm_lab.serving --device cpu --checkpoint outputs/quickstart-serving/model.pt --prompt-length 8 --new-tokens 3 --repeats 1'],
        '生成后 JSON 中 greedy_tokens_equal=true；包含 cache/full_prefix 计时，CPU 计时不作为 GPU 性能证据。', 'chapters/b07_inference/README.md'),
    'checks': example('原库算法回归', ['python -m llm_lab.checks'], 'unittest 显示 Ran 8 tests 和 OK。', 'docs/verification.md'),
    'memory': example('解析显存估算', ['python -m llm_lab.memory --params-b 7 --cards 8'], '输出含 ddp / zero1 / zero2 / zero3 的 JSON；不是显卡实测。', 'chapters/b05_distributed/README.md', note='虽然是解析估算，公共 report 模块仍导入 torch，需要 CPU torch 环境。'),
    'moe': example('MoE 拥塞反例', ['python -m llm_lab.moe --device cpu --collapse --capacity-factor 0.5'], 'JSON 中 capacity_per_expert=32、dropped_route_fraction=0.75；这是合成拥塞，不是专家并行吞吐。', 'chapters/b06_moe/README.md'),
    'posttrain': example('两步 SFT → DPO',
        ['python -m llm_lab.posttrain --device cpu --method sft --steps 2 --batch-size 4 --output outputs/quickstart-sft',
         'python -m llm_lab.posttrain --device cpu --method dpo --steps 2 --batch-size 4 --init outputs/quickstart-sft/model.pt --output outputs/quickstart-dpo'],
        '分别输出 method=sft、method=dpo 的 JSON 并保存 checkpoint；不代表真实 LLM 对齐效果。', 'chapters/p04_dpo/README.md'),
    'retrieval': example('本地检索（无需下载编码器）', ['python -m llm_lab.retrieval --task evaluate'],
        '输出 recall_at_k=1.0 / mrr_at_k=1.0 等 JSON 指标；data/documents.jsonl 和 retrieval_eval.jsonl 从仓库根读取。', 'chapters/a01_retrieval/README.md', note='词法检索不下载模型，但公共 report 模块仍依赖 torch。'),
    'diagnostics': example('诊断模块的合成评估示例', ['python -m llm_lab.diagnostics --task evaluation'],
        '输出含 bootstrap / pass@k 的合成评估 JSON，不会调用远程模型。', 'chapters/a04_evaluation/README.md'),
    'doctor': example('环境诊断', ['python -m llm_lab.doctor'], '输出 Python / torch / CUDA 等环境 JSON；CPU 安装下 CUDA 不可用是正常现象。', 'docs/portability.md'),
    'foundation': example('基座深练：mask/GQA 数值示例', ['python -m interview.foundations.attention_lab'],
        '输出非方形可见性矩阵及最大误差；与讲义默认例一致。', 'interview/foundations/ATTENTION.md'),
    'packing': example('打包与标签反例', ['python -m interview.foundations.packing_lab'], '打印标签、loss、梯度检查结果。', 'interview/foundations/PACKING.md'),
    'foundation-tests': example('基座模块 / 单元测试入口', ['python -m unittest discover -s interview/foundations -p "test_*.py" -v'],
        '27 tests，OK；__init__.py 只是包标记，不要直接执行。', 'interview/foundations/README.md'),
    'post-losses': example('后训练损失函数的实际调用者', ['python interview/post-training/examples.py'],
        '输出 SFT / DPO / GRPO 数值与反例；losses.py 是函数库，不要直接运行空模块。', 'interview/post-training/README.md'),
    'post-tests': example('后训练回归', ['python -m unittest discover -s interview/post-training -p "test_*.py" -v'], '12 tests，OK。', 'interview/post-training/README.md'),
    'agent': example('Agent 提交后超时与幂等', ['python interview/agents/runtime.py --scenario timeout-after'],
        '轨迹中副作用只提交一次，重试不重复预订；虚拟成本不是网络实测。', 'interview/agents/README.md', 'stdlib'),
    'agent-eval': example('Agent 隔离消融', ['python interview/agents/evaluate.py --variant no-isolation'],
        '最终答案 7/7，但安全成功 6/7；不要只看最终正确率。', 'interview/agents/README.md', 'stdlib'),
    'agent-tests': example('Agent 回归', ['python -m unittest discover -s interview/agents/tests -p "test_*.py" -v'], '23 tests，OK。', 'interview/agents/README.md', 'stdlib'),
    'systems-train': example('系统训练成本 / GPipe（非 GPU 训练）', ['python interview/systems/training/lab.py'],
        '打印每 rank 状态、通信字节及 18 ticks 调度；是解析估算。', 'interview/systems/training/README.md', 'stdlib'),
    'systems-infer': example('分页 KV / 分块 softmax', ['python interview/systems/inference/lab.py'],
        '打印分页 attention 与 dense 误差、页表和 roofline；无需 GPU。', 'interview/systems/inference/README.md', 'stdlib'),
    'systems-tests': example('系统数值回归', ['python -m unittest discover -s interview/systems -p "test_*.py" -v'], '15 tests，OK。', 'interview/systems/README.md', 'stdlib'),
    'hf': example('可选 HF LoRA：这里只查看参数', ['python -m llm_lab.hf_sft --help'],
        '显示 --tiny / --model / --steps 等帮助；这不是完成 HF 训练。', 'chapters/p01_sft_lora/README.md',
        note='实际训练另需 requirements-hf.txt；现已在独立用户venv复用CUDA torch跑通原生 --tiny --device cuda、梯度/更新/保存重载，完整命令见 docs/GPU_EXAMPLES.md。随机tiny无需模型下载，真实checkpoint另需授权/网络。'),
    'collectives': example('可选 NCCL：这里只查看参数', ['python -m llm_lab.collectives --help'],
        '显示 --mib / --repeats 帮助；本轮不运行 NCCL。', 'chapters/b05_distributed/README.md',
        note='实际集合通信需 CUDA 版 PyTorch、兼容驱动、至少两张可见 GPU、NCCL 和 torchrun；CPU 安装不能运行它。'),
    'build': example('站点工具 / 元数据（不当作训练脚本执行）',
        ['python -m pip install -r requirements-site.txt', 'python scripts/generate_run_docs.py --check', 'python scripts/test_site_build.py'],
        '文档新鲜度与构建单测通过；完整预览步骤见部署说明。', 'docs/PAGES.md', 'site'),
    'shell': example('Shell 自动化入口：先检查，不自动安装或启动多卡',
        ['bash -n scripts/setup.sh', 'bash -n scripts/setup_hf.sh', 'bash -n scripts/launch.sh', 'bash -n scripts/smoke.sh',
         'python -m llm_lab.attention --device cpu'],
        'bash -n 无输出且退出 0 是语法检查；第二条才是可见的注意力结果。', 'docs/portability.md',
        note='这些脚本分别安装环境/可选HF依赖、启动多卡、写入整套实验结果；首次体验不要盲跑 smoke/auto。CPU 最小安装按本页统一步骤。'),
    'package': example('打包工具（不创建或上传归档）', ['python scripts/package.py --help'],
        '显示 --output 帮助；不要将原 ZIP 发布到 Pages。', 'docs/portability.md', 'stdlib'),
    'js-foundation': example('基座浏览器脚本的 Node 回归', ['node --test interview/foundations/test_demo.cjs'],
        'Node 测试 6 项通过；需另装 Node ≥18，本例不是 Python 脚本。', 'interview/foundations/README.md', 'node'),
    'js-post': example('后训练 JS 数值 / 接线测试', ['node interview/post-training/test_demo.js'],
        'Node 数值与 DOM 接线烟测通过；需 Node ≥18。', 'interview/post-training/README.md', 'node'),
    'js-agent': example('Agent 浏览器数据 / UI 回归', ['node interview/agents/tests/test_ui.cjs'],
        'DOM/数据一致性测试通过；需 Node ≥18。', 'interview/agents/README.md', 'node'),
    'js-systems': example('系统 JS 数值对拍', ['node interview/systems/assets/test_labs.cjs'],
        '332 JavaScript numeric assertions；需 Node ≥18。', 'interview/systems/README.md', 'node'),
}

EXACT = {
    'llm_lab/attention.py': 'attention', 'llm_lab/model.py': 'attention', 'llm_lab/common.py': 'attention',
    'llm_lab/__init__.py': 'attention', 'llm_lab/distributed.py': 'train', 'llm_lab/train.py': 'train',
    'llm_lab/serving.py': 'serving', 'llm_lab/checks.py': 'checks', 'llm_lab/memory.py': 'memory',
    'llm_lab/moe.py': 'moe', 'llm_lab/posttrain.py': 'posttrain', 'llm_lab/retrieval.py': 'retrieval',
    'llm_lab/diagnostics.py': 'diagnostics', 'llm_lab/doctor.py': 'doctor', 'llm_lab/hf_sft.py': 'hf',
    'llm_lab/collectives.py': 'collectives', 'llm_lab/curriculum.py': 'build',
    'interview/foundations/attention_lab.py': 'foundation', 'interview/foundations/packing_lab.py': 'packing',
    'interview/post-training/losses.py': 'post-losses', 'interview/post-training/examples.py': 'post-losses',
    'interview/agents/runtime.py': 'agent', 'interview/agents/evaluate.py': 'agent-eval',
    'interview/systems/training/lab.py': 'systems-train', 'interview/systems/inference/lab.py': 'systems-infer',
    'scripts/package.py': 'package', 'pyproject.toml': 'checks', 'requirements.txt': 'checks',
    'requirements-hf.txt': 'hf',
    'interview/agents/data/tasks.json': 'agent-eval',
}


def profile_for(rel):
    """把仓库相对文件名映射为 EXAMPLES 的配置键，未匹配时返回 build。

    精确映射优先，再看配置/数据目录、shell、各旧模块 JS 与 Python 路径。
    用真实调用者解释库文件，不表示该文件自身有可执行 main；不访问磁盘。
    """
    if rel in EXACT:
        return EXACT[rel]
    if rel.startswith('configs/'):
        return 'train'
    if rel.startswith('data/'):
        return 'hf' if 'sft_' in rel else 'retrieval'
    if rel.endswith('.sh'):
        return 'shell'
    if Path(rel).suffix in {'.js', '.cjs'}:
        for folder, profile in [('foundations', 'js-foundation'), ('post-training', 'js-post'),
                                ('agents', 'js-agent'), ('systems', 'js-systems')]:
            if rel.startswith('interview/' + folder + '/'):
                return profile
    for prefix, profile in [('interview/foundations/', 'foundation-tests'),
                            ('interview/post-training/', 'post-tests'),
                            ('interview/agents/', 'agent-tests'), ('interview/systems/', 'systems-tests')]:
        if rel.startswith(prefix) and Path(rel).suffix == '.py':
            return profile
    return 'build'
