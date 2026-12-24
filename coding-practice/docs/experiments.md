# 实验操作手册

所有命令均从项目根目录执行。原工作区是 `/opt/tiger/coding-practice`，ZIP解压后使用自己的路径。先 `bash scripts/setup.sh auto`、`source .venv/bin/activate`；HF依赖由 `setup_hf.sh` 安装到同一`.venv`。迁移详见[运行说明](portability.md)。

## 环境与检查

```bash
python -m llm_lab.doctor --output outputs/environment.json
python -m llm_lab.checks
bash scripts/smoke.sh
```

`smoke.sh` 运行完整单进程学习实验；`bash scripts/smoke.sh cpu`可强制CPU。算法检查覆盖缓存掩码、回答标签、DPO 梯度方向、GRPO 零方差、PPO 裁剪、LoRA 冻结/恢复、不等 token 数平均和拒绝无证据回答。

## B1/B2：原理与注意力性能

```bash
python -m llm_lab.attention --device cpu
python -m llm_lab.attention --benchmark --length 2048 --output outputs/attention-2048.json
```

`model.py` 保存紧凑 GQA KV，但计算时使用 `repeat_interleave`。生产 GQA 内核能避免这份临时展开。SDPA 由 PyTorch 按环境选择实际内核，运行成功不代表一定使用了 FlashAttention。

作业：把 `dim`、`heads`、`kv_heads` 对应的参数量和缓存大小分别算出来；给不同缓存长度构造非方形因果掩码；改变最后一个 token 后确认前面的输出不变。

## B3/B4/B5：训练和扩展

```bash
python -m llm_lab.train --config configs/pretrain-small.json --output outputs/small-single
NPROC_PER_NODE=2 bash scripts/launch.sh ddp --config configs/pretrain-small.json --output outputs/small-ddp2
NPROC_PER_NODE=4 bash scripts/launch.sh ddp --config configs/pretrain-small.json --output outputs/small-ddp4
bash scripts/launch.sh ddp --config configs/pretrain-small.json --output outputs/small-ddp8
bash scripts/launch.sh fsdp --config configs/pretrain-small.json --output outputs/small-fsdp8
```

`--config` 使用扁平 JSON，CLI 参数优先。例如 `--steps 50 --batch-size 2 --precision fp32`。默认是可快速学会的循环 token 序列，适合验证实现与测量吞吐。

接入自己的本地文本：

```bash
mkdir -p data/local
# 将自己的 UTF-8 文本保存为 data/local/corpus.txt
python -m llm_lab.train --config configs/pretrain-small.json \
  --text-file data/local/corpus.txt --output outputs/text-single
```

这是 byte-level 教学模型，词表256，UTF-8 一个中文字符通常占多个 token。文本前90%用于训练、后10%用于验证；两部分各自须长于 `seq_len+1` 字节。真实语料建议先按文档去重/切分，再实现对应 tokenizer、packing 与数据混合。

当前 DDP/FSDP 实验每卡有效 token 数相同。变长回答 SFT 若跨卡有效标签数不同，应该反传 `world_size * local_loss_sum / global_valid_token_count`，不能直接平均各卡的 local mean。已有算法检查验证这一区别。

比较时必须注明：

- 弱扩展：固定每卡 batch，卡数增加后全局 batch 也增加。
- 强扩展：固定全局 batch，调整每卡 batch/累积步数。
- 当前吞吐统计包含数据构造、训练和同步，排除前3步作为预热；使用各卡最大步时。
- 当前峰值是 PyTorch `max_memory_allocated`，不等于 `nvidia-smi` 的全部进程占用。

训练入口支持CPU/Gloo DDP及GPU/NCCL DDP；FSDP和以下通信/TP性能算例需要CUDA GPU。启动脚本默认使用全部可见卡，原机器上是8卡。

多卡通信与 TP FFN 前向：

```bash
NCCL_DEBUG=WARN OMP_NUM_THREADS=4 python -m torch.distributed.run \
  --standalone --nproc_per_node=8 -m llm_lab.collectives --mib 16 \
  --output outputs/collectives.json
python -m llm_lab.memory --params-b 7 --cards 8
```

TP 算例为公平对照在每卡保留完整参考权重，仅验证列切/行切前向。它没有实现大模型 TP 权重加载、反向通信或流水线调度。

## B6：本地 MoE

```bash
python -m llm_lab.moe
python -m llm_lab.moe --collapse --capacity-factor 0.5
```

观察 `assigned_routes`、`accepted_routes`、`dropped_route_fraction` 和辅助损失。容量溢出采用确定性 FIFO；丢掉的路由贡献不再归一化。专家全部在同一设备，跨卡 EP 是后续作业。

## P1/P4：SFT、LoRA、DPO

```bash
python -m llm_lab.posttrain --method sft --steps 80 --output outputs/sft
python -m llm_lab.posttrain --method lora --init outputs/sft/model.pt \
  --rank 8 --output outputs/lora
python -m llm_lab.posttrain --method dpo --init outputs/sft/model.pt \
  --beta 0.1 --output outputs/dpo
```

TinyLM 数据是合成加法，训练与验证 prompt 分开。模型预测回答与终止换行；prompt 和右 padding 的标签为 `-100`。SFT 按回答 token 数平均，DPO 使用回答 token logp 的序列和。

`relative_margin` 是相对固定 reference 的 chosen/rejected 差；`raw_pair_accuracy` 和 `mean_chosen_sequence_logp` 有不同含义。DPO loss 下降不保证胜者绝对概率上升。先用 SFT checkpoint 作为起点，并独立评测自由生成准确率；当前报告只测序列似然。

真实预训练模型 LoRA：

```bash
bash scripts/setup_hf.sh auto
HF_HOME="$PWD/models/huggingface" .venv/bin/python -m llm_lab.hf_sft \
  --model Qwen/Qwen2.5-0.5B --steps 20 --output outputs/qwen-lora
# 离线验证模型/PEFT训练链路：
.venv/bin/python -m llm_lab.hf_sft --tiny --steps 5 --output outputs/hf-tiny
```

`data/sft_train.jsonl` / `data/sft_val.jsonl` 每行包含 `prompt`、`response`，必须非空且 prompt 不重叠。教学数据很小，验证 NLL 变化只是接入检查。正式训练需要换成自己的高质量示范和固定评测集。

模型支持 chat template 时，程序验证完整对话与 assistant 前缀 token 的一致性，再掩蔽 prompt。不同模型模板若不满足此条件，需要实现对应的标签边界。

输出 `adapter/` 只包含 LoRA adapter 和可选 tokenizer，需要匹配原基模才能加载。核心 TinyLM 的 LoRA checkpoint 会记录 rank/targets，`load_model` 支持恢复。

## P3/P5/P6/P8：RL 与诊断

```bash
python -m llm_lab.posttrain --method ppo --steps 80 --output outputs/ppo
python -m llm_lab.posttrain --method grpo --steps 80 --group-size 8 --output outputs/grpo
python -m llm_lab.diagnostics --task reward
python -m llm_lab.diagnostics --task updates
python -m llm_lab.diagnostics --task evaluation
python -m llm_lab.diagnostics --task scaling
```

PPO/GRPO 任务：输入两个个位数，一次采样一个数字，正确答案为和的个位。PPO 有 value head；GRPO 用同题组内优势；两者每批 rollout 都固定 old logp，reference 始终冻结。

当前任务恰好一 token，不能由此研究长回答 token/序列归一化偏差、GAE、多轮工具信用分配或异步采样。评测覆盖已知100种状态，不能当作泛化测试。

诊断算例分别展示长度奖励混杂、BF16 看不见的 FP32 更新、配对 bootstrap/pass@k 和合成 scaling law。它们不依赖下载模型。

## B7/A5/S1：推理

```bash
python -m llm_lab.serving --checkpoint outputs/smoke-single/model.pt \
  --prompt-length 512 --new-tokens 32 --output outputs/serving-512.json
# 选做编译对照，首次预热可能较久：
python -m llm_lab.serving --compile
```

固定生成长度、不提前 EOS，并对照 greedy token 是否一致。TTFT 包括本地首次前向，不含排队与网络；逐 token 同步为了可解释测量，会影响实际吞吐。tiny/短序列里 cache 的拼接与小算子开销可能超过收益。

真实在线服务、连续批处理、分页 KV、TP 服务与并发 P95，需要后续接 vLLM/SGLang，并固定请求分布重新测量。当前 `--compile` 是选做入口，本轮没有执行编译性能实验。

## A1/A2/A3/A6/A7：应用

```bash
python -m llm_lab.retrieval --task evaluate --output outputs/retrieval.json
python -m llm_lab.retrieval --task rag --query 'GRPO 奖励零方差时优势是多少？'
python -m llm_lab.retrieval --task agent
python -m llm_lab.diagnostics --task recommendation
```

默认 TF-IDF 字符 bigram 是离线检索基线。可选真实编码器：

```bash
HF_HOME="$PWD/models/huggingface" .venv/bin/python -m llm_lab.retrieval \
  --encoder sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --task evaluate
```

可选编码器采用 attention-mask mean pooling；其他模型可能要求 CLS pooling 或特殊指令，需要按模型卡调整。默认代码没有 ANN 或学习型重排。

RAG 入口逐文档显示来源并在无证据时拒绝补造答案，尚未调用生成模型或判定引用蕴含。Agent 使用固定查询扩展，维护证据集合、调用预算与停止条件。推荐算例只验证语义 ID 前缀约束；搜索 Agent 的任务合成与训练是后续作业。

## 常见问题

| 情况 | 处理 |
|---|---|
| Python 找不到包 | 确认 cwd、激活环境；重新执行 `bash scripts/setup.sh` |
| CUDA 不可用 | 执行 `doctor` 与 `nvidia-smi`；原理实验可 `--device cpu` |
| 多卡启动失败 | 看完整报错日志；检查可见GPU数、NPROC_PER_NODE及NCCL通信；不要先盲改CUDA |
| 显存不足 | 先减 batch/seq_len；判断激活还是状态压力，再选择FSDP |
| 下载模型失败 | 把 `--model` 或 `--encoder` 指向完整本地目录；离线检查使用 `--tiny` |
| 训练loss下降但任务不准 | 独立测自由生成，检查数据/标签/长度偏差；不要只看训练loss |
| FSDP出现deprecated警告 | 本项目采用兼容PyTorch 2.5+的FSDP1教学API；本机已完成训练与权重保存 |
