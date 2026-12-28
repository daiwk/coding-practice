# 社招页：按命题找代码

来源为知识主站 [25 道社招题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html)。题目、参考解法和岗位判断只在原站维护。

这里新增的是七道手写命题的标准库参考与断言；其余十八题关联能实跑的机制子集，**不宣称整题完成**。各题未覆盖内容逐项写明。主观题不硬造脚本，GPU、线上增益和真实模型质量不以 CPU 小例子替代。

Python ≥3.10，无需 pip：在仓库根运行下列命令。统一测试为 `python -m unittest examples.test_interview_cases -v`。

## project

**项目深挖 · 增益到底来自哪里**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#project)

只验证切片守门和价值分母；个人贡献、因果归因与项目叙述必须用真实证据，不能由脚本验收。

- [诊断题 · 模型升级的切片回归](../topics/design-quality-regression/)：`python scripts/topics.py run design-quality-regression`；阅读 `slice_gate`。
- [Agent 产品价值 · 每个成功任务省了多少工作](../topics/agent-product-value/)：`python scripts/topics.py run agent-product-value`；阅读 `case_value`。

## incident

**技术负责人 · 故障复盘与跨团队决策**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#incident)

只验证灰度切片门控与重叠耗时；故障指挥、备用容量决策与跨团队协作仍需阅读及真实演练。

- [推理模型灰度、质量守门与故障余量](../topics/serving-release-rollout/)：`python scripts/topics.py run serving-release-rollout`；阅读 `RolloutGate.decide`。
- [调用轨迹 · 时间到底花在哪里](../topics/agent-tracing/)：`python scripts/topics.py run agent-tracing`；阅读 `case_tracing`。

## experiment

**实验可信度 · 分流、样本量与停止规则**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#experiment)

验证配对协变量与切片；没有把 CUPED 冒充样本比例失配、样本量或序贯检验实现，后者仍需阅读和专项统计工具。

- [A/B 实验与 CUPED · 指标更精确，为什么显著性消失了？](../topics/online-cuped/)：`python scripts/topics.py run online-cuped`；阅读 `cuped_adjust`。
- [诊断题 · 模型升级的切片回归](../topics/design-quality-regression/)：`python scripts/topics.py run design-quality-regression`；阅读 `slice_gate`。

## base

**基模预训练 · 算力怎么分给数据和参数**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#base)

验证 6ND 预算分配、曝光次数和文档隔离；例子输入不同于社招题的 64 卡/14 天，不能声称这些固定数字已自动验收。

- [Scaling Law 与计算预算](../topics/scaling-law/)：`python scripts/topics.py run scaling-law`；阅读 `scaling_demo`。
- [预训练数据配比与去重](../topics/data-mixture/)：`python scripts/topics.py run data-mixture`；阅读 `exposure`。
- [Sequence Packing 与文档边界](../topics/sequence-packing/)：`python scripts/topics.py run sequence-packing`；阅读 `packing_demo`。

## align

**后训练与 RL · 奖励涨了，正确率没涨**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#align)

验证参考策略差中差、常奖励组零信号和验证器误选；不自动决定在线 RL 的业务价值。

- [DPO 与偏好对](../topics/dpo/)：`python scripts/topics.py run dpo`；阅读 `dpo_case`。
- [GRPO 与可验证奖励](../topics/grpo/)：`python scripts/topics.py run grpo`；阅读 `grpo_case`。
- [奖励建模与验证器 · 为什么多选几次反而选错](../topics/reward-model-verifier/)：`python scripts/topics.py run reward-model-verifier`；阅读 `selection_success`。

## multimodal

**多模态算法 · 文档识别还是推理出错**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#multimodal)

验证 448²/patch14/合并后的 256 token 与假负例；没有 OCR、视觉理解、反事实票据或分辨率质量实验。

- [视觉 Token、投影与多模态预算](../topics/multimodal-patches/)：`python scripts/topics.py run multimodal-patches`；阅读 `patchify_project`。
- [双塔召回与 InfoNCE · 哪些商品被当成了负例](../topics/retrieval-contrastive/)：`python scripts/topics.py run retrieval-contrastive`；阅读 `contrastive_loss`。

## ranking

**搜索推荐与广告 · CTR 升了，成交为何下降**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#ranking)

验证跨请求分数漂移导致 AUC 改变但组内不变，以及负例梯度；不验证真实成交增量和冷启动。

- [精排 AUC、UAUC 与请求内 GAUC](../topics/ranking-auc-gauc/)：`python scripts/topics.py run ranking-auc-gauc`；阅读 `grouped_auc`。
- [双塔召回与 InfoNCE · 哪些商品被当成了负例](../topics/retrieval-contrastive/)：`python scripts/topics.py run retrieval-contrastive`；阅读 `contrastive_loss`。

## rag

**RAG 与搜索工程 · 召回、引用和权限**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#rag)

验证证据去重、来源覆盖、版本与权限不随资料提升；检索器和蕴含标签为小型离线夹具。

- [RAG 与证据归因](../topics/rag-evidence-attribution/)：`python scripts/topics.py run rag-evidence-attribution`；阅读 `pack_evidence`。
- [Agent 检索 · 找到资料还要找到证据](../topics/agent-rag-evidence/)：`python scripts/topics.py run agent-rag-evidence`；阅读 `case_rag`。
- [提示注入 · 资料里的命令为何不能直接执行](../topics/agent-prompt-injection/)：`python scripts/topics.py run agent-prompt-injection`；阅读 `case_injection`。

## agent

**Agent 应用 · 跨系统写入与断点恢复**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#agent)

验证超时后同键重试、崩溃后恢复与批准快照；真实服务间事务、外部订单补偿和账户权限不在本例。

- [工具重试与幂等执行](../topics/agent-retries/)：`python scripts/topics.py run agent-retries`；阅读 `case_retries`。
- [长任务恢复 · 记下可重做和不可重做的边界](../topics/agent-checkpoint/)：`python scripts/topics.py run agent-checkpoint`；阅读 `case_checkpoint`。
- [人工参与 · 在有意义的时刻交给人判断](../topics/agent-human-review/)：`python scripts/topics.py run agent-human-review`；阅读 `case_human_review`。

## training

**训练 Infra · 显存够了，扩卡却变慢**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#training)

真实 CPU/Gloo 分片更新与完整训练状态恢复，另以合成时间检查桶尾部；未测 NCCL、GPU 扩展效率或生产故障。

- [ZeRO 与 FSDP：模型状态分片](../topics/fsdp-zero-sharding/)：`python scripts/topics.py run fsdp-zero-sharding`；阅读 `sharded_adam`。
- [DDP 与梯度 Bucket](../topics/ddp-gradient-buckets/)：`python scripts/topics.py run ddp-gradient-buckets`；阅读 `bucket_schedule`。
- [分布式 Checkpoint、恢复与保存频率](../topics/training-checkpoint-restart/)：`python scripts/topics.py run training-checkpoint-restart`；阅读 `experiment`。

## serving

**推理 Infra · 从 KV 字节到可承诺容量**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#serving)

验证 KV 字节、COW 和故障预留的容量下界；并发、SLO 与吞吐输入为假设，不是 GPU 压测。

- [KV Cache 容量与 MHA、GQA、MQA](../topics/serving-kv-cache/)：`python scripts/topics.py run serving-kv-cache`；阅读 `KVLayout.bytes_per_token`。
- [PagedAttention 与块式 KV 分配](../topics/serving-paged-attention/)：`python scripts/topics.py run serving-paged-attention`；阅读 `PagePool.append`。
- [容量规划 · RPS、token/s 与 KV 并发](../topics/serving-capacity/)：`python scripts/topics.py run serving-capacity`；阅读 `replica_floor`。

## kernel

**GPU 算子与编译 · 优化是否真的生效**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#kernel)

验证 roofline 单位、分块矩阵乘、在线 softmax；访存/占用模型不是 CUDA 内核，更不是实测 GPU 提速。

- [Roofline 与算术强度](../topics/gpu-roofline/)：`python scripts/topics.py run gpu-roofline`；阅读 `roofline`。
- [GEMM Tiling 与数据复用](../topics/gpu-gemm-tiling/)：`python scripts/topics.py run gpu-gemm-tiling`；阅读 `tiled_gemm`。
- [FlashAttention 与 Online Softmax](../topics/training-flashattention-io/)：`python scripts/topics.py run training-flashattention-io`；阅读 `online_attention`。

## eval

**模型评测与数据 · 裁判更喜欢长答案吗**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#eval)

验证交换顺序、成对裁判偏差和无放回 pass@k；人工质量、长度偏好和保留集仍需真实评测。

- [LLM-as-a-Judge 与成对对照](../topics/judge-evaluation/)：`python scripts/topics.py run judge-evaluation`；阅读 `paired_judge`。
- [Pass@k、Best-of-N 与推理采样](../topics/pass-at-k/)：`python scripts/topics.py run pass-at-k`；阅读 `pass_at_k`。

## product

**AI 产品经理 · 该不该上线自动客服**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#product)

验证合格任务、人工接管、批准过期和每成功成本；不能凭教学账本判定上线，也不替代用户研究。

- [Agent 产品价值 · 每个成功任务省了多少工作](../topics/agent-product-value/)：`python scripts/topics.py run agent-product-value`；阅读 `case_value`。
- [人工参与 · 在有意义的时刻交给人判断](../topics/agent-human-review/)：`python scripts/topics.py run agent-human-review`；阅读 `case_human_review`。

## ml

**机器学习基础 · 为什么准确率 99% 仍不可用**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#ml)

验证 precision/recall 分母、交叉熵和梯度；99% 类别失衡、校准和业务阈值仍需按题设另做统计。

- [准确率、召回率与切片 · 怎样判断真的有进步](../topics/foundation-evaluation/)：`python scripts/topics.py run foundation-evaluation`；阅读 `classification_metrics`。
- [自回归交叉熵与困惑度](../topics/cross-entropy-perplexity/)：`python scripts/topics.py run cross-entropy-perplexity`；阅读 `cross_entropy_demo`。

## coldstart

**推荐系统设计 · 新商品零点击怎么排**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#coldstart)

验证假负例、残差量化和合法前缀；没有新品在线曝光探索、时间切分评测或真实冷启动排序器。

- [双塔召回与 InfoNCE · 哪些商品被当成了负例](../topics/retrieval-contrastive/)：`python scripts/topics.py run retrieval-contrastive`；阅读 `contrastive_loss`。
- [TIGER 与语义 ID · 从残差量化到合法前缀解码](../topics/semantic-id-rq/)：`python scripts/topics.py run semantic-id-rq`；阅读 `constrained_beam`。

## lora

**领域微调 · LoRA 该挂在哪些层**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#lora)

真实冻结基座、A/B 首步梯度和合并一致性，以及回答 mask；只实现一个小线性层，不证明该挂哪层，也未实测量化微调显存。

- [LoRA 与低秩参数高效微调](../topics/lora/)：`python scripts/topics.py run lora`；阅读 `lora_case`。
- [SFT、Chat Template 与 Loss Mask](../topics/sft-loss-mask/)：`python scripts/topics.py run sft-loss-mask`；阅读 `sft_case`。

## rollout

**RL 系统 · 采样提速后策略为什么变差**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#rollout)

验证采样支持、重要性比及序列裁剪；没有完整异步 RL trainer、策略版本网关或吞吐质量实验。

- [RLHF、奖励模型与 PPO](../topics/rlhf-ppo/)：`python scripts/topics.py run rlhf-ppo`；阅读 `ppo_case`。
- [GSPO · 把重要性比和裁剪放到整条回答上](../topics/gspo/)：`python scripts/topics.py run gspo`；阅读 `gspo_loss`。

## auc

**手写 AUC · 并列分数怎么算**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#auc)

按命题原始输入与边界逐项断言；标准库参考，不是生产实现。

```bash
python -m examples.interview_cases --case auc
```

核对：AUC=.875；并列=.5；单类/空集=None。

[实际源码：auc，L14–35](../examples/interview_cases.py.html#L14)。


## tokens

**手写交叉熵 · 忽略标签与数值稳定**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#tokens)

按命题原始输入与边界逐项断言；标准库参考，不是生产实现。

```bash
python -m examples.interview_cases --case tokens
```

核对：ln2；极端 logit 差=2000；全忽略=None。

[实际源码：token_loss，L38–57](../examples/interview_cases.py.html#L38)。


## attention

**手写因果注意力 · 解码时别遮住历史**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#attention)

按命题原始输入与边界逐项断言；标准库参考，不是生产实现。

```bash
python -m examples.interview_cases --case attention
```

核对：整段 [[2],[3],[5]]；分块 [[3],[5]]；单步 [[5]]。

[实际源码：attend，L60–87](../examples/interview_cases.py.html#L60)。


## batch

**手写动态批处理 · 保序与超限请求**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#batch)

按命题原始输入与边界逐项断言；标准库参考，不是生产实现。

```bash
python -m examples.interview_cases --case batch
```

核对：[2,3,5,1], B=3,C=9 → [[2,3],[5],[1]]；超限明确拒绝。

[实际源码：batches，L90–109](../examples/interview_cases.py.html#L90)。


## sql

**手写 SQL · 七日转化与重复归因**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#sql)

按命题原始输入与边界逐项断言；标准库参考，不是生产实现。

```bash
python -m examples.interview_cases --case sql
```

核对：成熟用户 3 人，转化 1/3；第七天整不计；重复订单不变；跨组拒绝。

[实际源码：conversion，L112–139](../examples/interview_cases.py.html#L112)。


## sampling

**手写 Top-p · 边界 token 留不留**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#sampling)

按命题原始输入与边界逐项断言；标准库参考，不是生产实现。

```bash
python -m examples.interview_cases --case sampling
```

核对：[.5,.3,.2],p=.7 → [(0,.625),(1,.375)]（浮点容差）；并列按下标。

[实际源码：nucleus，L142–160](../examples/interview_cases.py.html#L142)。


## dag

**手写 DAG · 并行任务何时能结束**

[原题](https://daiwk.github.io/collections/learning/llm-interview/practice/interview.html#dag)

按命题原始输入与边界逐项断言；标准库参考，不是生产实现。

```bash
python -m examples.interview_cases --case dag
```

核对：[2,5,3] 两前驱汇合=8；自环=None；空图=0。

[实际源码：makespan，L163–194](../examples/interview_cases.py.html#L163)。
