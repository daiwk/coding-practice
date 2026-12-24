# 本机验证记录

日期：2026-12-21。代码位于 `/opt/tiger/coding-practice`，实验输出保存在 `outputs/`，未提交 Git。

## 环境

- GPU：8 × NVIDIA A800-SXM4-80GB，PyTorch 报告可用设备容量约79.33GiB，卡间拓扑为NV8。
- Python：3.12.4；PyTorch：2.9.1；CUDA runtime：13.1。
- 8张卡的BF16矩阵乘法均通过。
- 初次实验中`.venv`复用系统GPU PyTorch，`.venv-hf`安装独立HF依赖。可迁移版的`setup_hf.sh`已改为在同一`.venv`安装可选HF依赖。
- 全部验证进程已结束，最后检查时8张卡均无运行任务，显存使用为0MiB。

## 已通过的检查

| 检查 | 结果 | 证据 |
|---|---|---|
| 8项算法检查 | 全部通过 | `python -m llm_lab.checks` |
| 手写attention与SDPA | 输出、QKV梯度、未来信息屏蔽通过 | `outputs/attention.json` |
| RoPE | 范数、相对位置关系通过 | 同上 |
| 缓存分块前向 | manual最大误差约2.68e-7；SDPA约2.38e-7 | 同上 |
| 单卡完整训练 | 更新、验证、权重保存通过 | `outputs/smoke-single/` |
| 8卡DDP | 同步训练、验证、权重保存通过 | `outputs/smoke-ddp/` |
| 8卡FSDP | 全分片训练、验证、完整权重保存通过 | `outputs/smoke-fsdp/` |
| 多卡集合通信与TP算例 | all-reduce、reduce-scatter/all-gather、TP前向通过 | `outputs/collectives.json` |
| 保存模型加载 | 单卡/DDP/FSDP均能加载并产生有限logits | `model.pt` 加载检查 |
| 完整单卡学习流程 | `scripts/smoke.sh` 全部成功结束 | SFT/DPO/LoRA/PPO/GRPO/MoE/检索/证据/Agent/诊断 |
| HF/PEFT | 随机小型Qwen2训练、回答掩码、adapter保存通过 | `outputs/hf-tiny/` |
| HF截断处理 | tiny模式64-token上限训练通过 | 专项检查 |
| 脚本与源代码 | Shell语法、Python编译通过 | `bash -n`、`compileall` |

## 短程训练结果

统一使用 `configs/smoke.json`：434,816参数，序列长度64，每卡micro batch=4，梯度累积2，20步，FP32参数与BF16 autocast。

| 模式 | 卡数 | 全局batch | 初始验证loss | 最终验证loss | 预热后全局tokens/s | 单卡最大allocated峰值 |
|---|---:|---:|---:|---:|---:|---:|
| single | 1 | 8 | 5.56635 | 0.70819 | 约31,618 | 0.02785GiB |
| DDP | 8 | 64 | 5.56635 | 0.66057 | 约184,668 | 0.03011GiB |
| FSDP | 8 | 64 | 5.56635 | 0.66062 | 约110,232 | 0.02337GiB |

这些是**合成循环序列上的实现与吞吐验证**。每卡batch相同、全局batch不同，属于弱扩展设置；短程时间会随负载波动。模型太小，FSDP通信开销相对明显。这张表不代表A800的硬件峰值或大模型训练性能。

FSDP采用兼容PyTorch 2.5+的FSDP1教学接口。本机输出了旧API/TypedStorage和退出阶段NCCL清理警告；进程退出码为0，权重保存与加载通过，结束后GPU资源已释放。后续迁移FSDP2时应重新验证数值和checkpoint。

## 后训练结果与诊断

| 实验 | 已观察到的结果 | 可以得到的结论 |
|---|---|---|
| TinyLM SFT，30步 | 回答token验证NLL约5.496 → 1.267 | 标签/训练链路可工作；不证明自由生成加法正确 |
| TinyLM LoRA，从SFT开始，10步 | 7,168个可训练参数；NLL约1.267 → 1.247 | 冻结基座的低秩更新能训练、保存和恢复 |
| DPO，从SFT开始，20步，lr=3e-4 | 独立pair accuracy约47.5% → 56.25%；回答NLL约1.267 → 1.524 | 相对偏好改善与胜者绝对概率变化应分别检查 |
| 一token PPO，30轮 | 100种已知状态的greedy准确率约9% → 49% | 一步策略梯度/价值估计链路可学习 |
| 一token GRPO，30轮，G=8 | 同一评测准确率约9% → 91%；末轮零方差组比例62.5% | 分组优势可学习；高成功率也可能使大量组不再贡献梯度 |
| 随机小型Qwen2 + PEFT，5步 | 3,584个可训练参数；验证NLL约5.580 → 5.570；adapter保存成功 | HF模型、PEFT及标签掩码的接入检查通过 |

PPO/GRPO数字来自不同采样过程，评测为训练环境中的已知100种状态，不是独立泛化评测或LLM推理能力对比。当前没有多token RL、GAE、多轮工具轨迹或异步采样实现。

DPO先前以较大学习率短程试跑时出现明显NLL退化，最终默认改为3e-4；最终仍保留NLL和pair accuracy两项指标，便于学习讲义P4的诊断方法。

## 注意力、推理与检索

512-token、BF16、只测前向的一次attention实验：手写约0.100ms，SDPA约0.027ms。输入形状为B=2、H=4、D=32。SDPA实际使用哪种内核还需profiler确认。

推理使用已训练TinyLM，batch=2、输入256token、输出32token：完整前缀与KV cache的greedy token完全一致。本次完整前缀约1,009输出tokens/s，cache约909输出tokens/s。tiny模型的KV拼接、小算子及逐token同步开销较大；缓存是否加速必须随模型/序列规模重新测量。

8卡、16MiB消息的all-reduce平均约0.263ms；算法带宽约63.7GB/s，环形等效bus带宽约111.5GB/s。这是特定消息规模的实测，不是NVLink额定带宽。

TF-IDF基线在8篇自编文档、8条教学查询上，Recall@3和MRR@3均为1.0。当前证据入口只展示检索来源，未调用生成模型；Agent是有预算与证据去重的确定性控制器。这些指标没有覆盖真实知识库或开放域问答。

## 尚未执行的扩展

真实Qwen预训练权重下载和微调、真实向量编码器、ANN索引、学习型重排、vLLM/SGLang服务、torch.compile性能对照、大规模语料训练、跨卡专家并行和高成本论文复现均未执行。对应入口或作业已写在章节与实验手册中。

下一步建议先完成B1/B2的推导与自测，再扩大单卡模型和序列，最后比较2/4/8卡。已经保存的小模型可直接用于缓存与SFT实验。

## 0.2.0 可迁移版本验证

核心代码增加了中文注释，说明张量形状、缓存位置、下一token标签、梯度累积、分片checkpoint及SFT/DPO/PPO/GRPO的损失。

新增统一运行时识别：单进程无需通信组，CPU DDP自动Gloo，GPU DDP/FSDP自动NCCL。旧GPU不支持BF16时回退FP32。启动脚本按可见卡数自动选择single/DDP，也支持`NPROC_PER_NODE`及`CUDA_VISIBLE_DEVICES`。

本次已通过：

- 8项算法检查、Python编译、Shell语法、文档链接。
- 无可见GPU的CPU双进程DDP/Gloo，4步训练、验证及权重保存。
- 仅可见1张GPU的auto启动，正确选择single并完成4步。
- 仅可见2张GPU的auto启动，正确选择2进程DDP并完成4步。
- 全8卡DDP/NCCL，4步训练、验证及完整权重保存。
- 全8卡FSDP/NCCL，4步训练、验证及完整权重保存。
- 当前single/DDP/FSDP权重均能在CPU加载并产生有限logits。
- ZIP实际解压到临时目录，执行`setup.sh reuse`安装及CPU单进程/双进程训练通过，并确认导入的是解压后的源码。
- 解压目录的完整`smoke.sh cpu`流程成功完成，覆盖SFT/DPO/LoRA/PPO/GRPO、MoE、缓存推理、检索与诊断。
- ZIP中63个源码/说明文件的SHA256及ZIP CRC验证通过，没有虚拟环境、Git、缓存、模型和输出目录。

新训练运行使用临时输出目录，保留上面的20步历史结果。ZIP只分发源码、配置、教学数据与说明，模型和实验输出需在目标环境重新生成。

全新CPU依赖安装的额外检查已完成基础构建工具安装，随后停留在官方174.6MB的`torch-2.5.1+cpu` wheel下载阶段，该额外下载被结束。因此本次没有将全新PyTorch2.5.1环境列为通过；解压包运行验证使用已安装的PyTorch2.9.1。目标环境需要可用依赖仓库、可信镜像或预装PyTorch。
