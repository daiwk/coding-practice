# 大模型学习与 Coding Practice

对应 [daiwk 大模型交互讲义](https://daiwk.github.io/collections/learning/llm-interview/deep-dives.html) 的 24 章，包含阅读路线、个人笔记目录和可运行的 PyTorch 实验。

**推荐从 B1 → B2 → B3/B4 → B5 → B7 开始，再进入 P7/P1/P4/P3/P5，最后做检索与 Agent。** 大多数原理实验用 CPU 或单卡即可，分布式训练再使用 8 卡。

已检查本机：8 × NVIDIA **A800-SXM4-80GB**，GPU 间 NVLink，Python 3.12.4，PyTorch 2.9.1，CUDA runtime 13.1。系统中的 GPU PyTorch 可用，项目环境复用它。

迁移到其他机器请先阅读 [ZIP迁移与单卡/多卡运行](docs/portability.md)。安装脚本可复用或新装CPU/CUDA PyTorch，启动脚本按可见GPU数自动选择单卡/DDP。

## 现在就开始

```bash
cd coding-practice
# 原工作区路径是 /opt/tiger/coding-practice；ZIP解压后使用自己的路径
bash scripts/setup.sh auto
source .venv/bin/activate

# B1/B2：输出、梯度、未来信息屏蔽、RoPE、KV 缓存掩码
python -m llm_lab.attention --benchmark --output outputs/attention.json

# B3/B4：单卡完整训练、验证与权重保存
python -m llm_lab.train --config configs/smoke.json --output outputs/smoke-single

# B5：按可见卡数启动 DDP / FSDP；NPROC_PER_NODE可指定进程数
bash scripts/launch.sh ddp --config configs/smoke.json --output outputs/smoke-ddp
bash scripts/launch.sh fsdp --config configs/smoke.json --output outputs/smoke-fsdp
```

每次训练会写 `config.json`、`metrics.jsonl`、`summary.json` 和 `model.pt`。`model.pt` 是模型权重，不含恢复优化器所需的状态。同一个 output 目录会更新本次结果；不同对照实验使用不同目录。

## 学习资料

- [学习路线与硬件使用建议](docs/roadmap.md)
- [24 章实验与笔记索引](docs/chapter-map.md)
- [实验操作手册](docs/experiments.md)
- [本机验证记录与实现范围](docs/verification.md)
- [ZIP迁移、安装与单双卡启动](docs/portability.md)

## 目录

```text
chapters/          24个章节目录：阅读链接、实验命令、验收与个人笔记
llm_lab/           模型、训练、后训练、检索、推理和算法检查代码
configs/           smoke和小模型训练配置
data/              独立编写的SFT/检索教学数据；local/可放自己的数据
scripts/           环境安装、多卡启动、一键实验和章节目录生成
docs/              路线、索引、实验手册和实测记录
outputs/           运行配置、指标、模型权重、adapter（Git忽略）
models/            自选模型缓存（Git忽略）
.venv/             核心实验环境；可选HF依赖也安装到同一环境
```

## 常用入口

```bash
python -m llm_lab.doctor                       # 硬件和CUDA检查
python -m llm_lab.checks                       # 8项算法检查
bash scripts/smoke.sh                         # 完整单卡学习实验
python -m llm_lab.memory --params-b 7 --cards 8
python -m llm_lab.moe --collapse --capacity-factor 0.5
python -m llm_lab.posttrain --method sft --output outputs/sft
python -m llm_lab.posttrain --method dpo --init outputs/sft/model.pt --output outputs/dpo
python -m llm_lab.posttrain --method grpo --output outputs/grpo
python -m llm_lab.serving --checkpoint outputs/smoke-single/model.pt
python -m llm_lab.retrieval --task evaluate
```

接入真实预训练模型的 LoRA：

```bash
bash scripts/setup_hf.sh auto
# 此命令需要能访问模型仓库，也可把 --model 换成本地模型目录。
HF_HOME="$PWD/models/huggingface" .venv/bin/python -m llm_lab.hf_sft \
  --model Qwen/Qwen2.5-0.5B --steps 20 --output outputs/qwen-lora
```

全部核心实验不需要模型下载。PPO/GRPO 是一 token 可验证环境的教学实现；RAG 入口展示检索证据，Agent 入口是有限步控制器。完整多 token LLM RL、生产推理服务与论文复现属于后续作业，详见各章。
