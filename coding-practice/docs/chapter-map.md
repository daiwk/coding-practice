# 讲义与实验索引

原始资料：[大模型交互讲义](https://daiwk.github.io/collections/learning/llm-interview/deep-dives.html)，于 2026-12-21 读取。保留原章节编号；实现为独立编写的学习实验，不是原作者论文实验复现。

| 编号 | 章节与个人笔记 | 已有实验入口 |
|---|---|---|
| B1 | [Transformer 与手写注意力](../chapters/b01_attention/README.md) | `python -m llm_lab.attention --benchmark` |
| B2 | [RoPE 与长上下文](../chapters/b02_rope/README.md) | `python -m llm_lab.attention` |
| B3 | [预训练数据与 Scaling Laws](../chapters/b03_pretraining/README.md) | `python -m llm_lab.diagnostics --task scaling` |
| B4 | [训练优化与稳定性](../chapters/b04_optimization/README.md) | `python -m llm_lab.train --config configs/smoke.json --output outputs/optimization` |
| B5 | [分布式训练与显存预算](../chapters/b05_distributed/README.md) | `bash scripts/launch.sh ddp --config configs/smoke.json` |
| B6 | [MoE 路由与专家并行](../chapters/b06_moe/README.md) | `python -m llm_lab.moe --collapse --capacity-factor 0.5` |
| B7 | [推理、缓存与部署](../chapters/b07_inference/README.md) | `python -m llm_lab.serving --checkpoint outputs/smoke-single/model.pt` |
| P1 | [指令微调与 LoRA](../chapters/p01_sft_lora/README.md) | `python -m llm_lab.posttrain --method lora --output outputs/lora` |
| P2 | [奖励建模与验证器](../chapters/p02_reward/README.md) | `python -m llm_lab.diagnostics --task reward` |
| P3 | [策略梯度与 PPO](../chapters/p03_ppo/README.md) | `python -m llm_lab.posttrain --method ppo --output outputs/ppo` |
| P4 | [DPO 与离线偏好](../chapters/p04_dpo/README.md) | `python -m llm_lab.posttrain --method dpo --init outputs/sft/model.pt --output outputs/dpo` |
| P5 | [GRPO 与推理强化学习](../chapters/p05_grpo/README.md) | `python -m llm_lab.posttrain --method grpo --group-size 8 --output outputs/grpo` |
| P6 | [训练系统与评测诊断](../chapters/p06_rl_evaluation/README.md) | `python -m llm_lab.diagnostics --task evaluation` |
| P7 | [后训练与强化学习：从 next-token 到 RLVR](../chapters/p07_rl_foundations/README.md) | `python -m llm_lab.posttrain --method sft --output outputs/sft` |
| P8 | [强化学习训练诊断：更新稀疏、遗忘与异步系统](../chapters/p08_rl_diagnostics/README.md) | `python -m llm_lab.diagnostics --task updates` |
| A1 | [向量检索与重排](../chapters/a01_retrieval/README.md) | `python -m llm_lab.retrieval --task evaluate` |
| A2 | [RAG 与证据归因](../chapters/a02_rag/README.md) | `python -m llm_lab.retrieval --task rag --query 'GRPO 奖励零方差时优势是多少？'` |
| A3 | [Agent 工具与可靠性](../chapters/a03_agent/README.md) | `python -m llm_lab.retrieval --task agent` |
| A4 | [评测与在线实验](../chapters/a04_evaluation/README.md) | `python -m llm_lab.diagnostics --task evaluation` |
| A5 | [推理服务与成本](../chapters/a05_serving_cost/README.md) | `python -m llm_lab.serving --batch-size 4 --prompt-length 512` |
| A6 | [搜索推荐与生成式推荐](../chapters/a06_recommendation/README.md) | `python -m llm_lab.diagnostics --task recommendation` |
| A7 | [自我提升搜索 Agent：Policy-Guided Task Synthesis](../chapters/a07_search_agents/README.md) | `python -m llm_lab.retrieval --task agent` |
| S1 | [在线推理与编译排障](../chapters/s01_compilation/README.md) | `python -m llm_lab.serving --compile` |
| S2 | [资深岗位的判断与协作](../chapters/s02_decisions/README.md) | `python -m llm_lab.diagnostics --task evaluation` |

多个章节共享实验入口，分别研究不同问题。生产级服务、完整多token LLM RL、跨卡专家并行、学习型重排与搜索Agent训练是各章明确列出的后续作业。
