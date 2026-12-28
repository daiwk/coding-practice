# 训练实战：16 卡却 OOM，microbatch 越多越慢？

[返回系统方向](../index.html) · [可操作白板](index.html) · [参考实现](lab.py) · [自动测试](test_training.py)

**目标**：给出能对账的 DP/TP/PP + ZeRO 成本模型，写出真实调度状态，而不是回答“上 FSDP 就行”。建议 75 分钟：白板 20、编码 30、排错与追问 25。无 GPU、无 PyTorch 依赖。

## 0. 白板题与交付物

有 7B 参数、32 层 dense Transformer，16 张卡。设 DP=4、TP=2、PP=2；每卡 micro-batch=1 条、sequence=1024、hidden=4096；每个 optimizer step 累积 `m=8` 个 microbatch。参数按 TP、PP 理想均分，层按 PP 均分。训练状态使用 BF16 权重/梯度，各 2 B；FP32 master weight + Adam m/v，共 12 B。

1. 写出各 ZeRO stage 的 per-rank **持久状态**、global batch、DP/TP/PP 通信。为什么 DP 不是把所有状态除以 4？
2. 实现 GPipe flush 的前/反向时刻，输出每个 stage 的时间线；用独立逐 tick 模拟对拍。推导气泡比例。
3. 某同事说：“ZeRO-3 7 GB，8 GB 卡肯定够；m 从 1 到 8 只降气泡，不增 DP 通信。”指出两个口径漏洞，并提出验证计划。

**先自己实现** `ring_sent`、`estimate`、`gpipe`，再看参考；代码是完整答案，不是待填模板。

## 1. 先固定口径，再计算

- `P=7e9` 是全模型参数个数，不是字节；`d,t,p` 分别是 DP/TP/PP；`P_local=P/(t p)=1.75e9` 是 TP/PP 后、DP 前的参数。
- 卡数 `world=d t p=16`；全局 batch `d × micro_batch × m=32` 条；每 step 32768 个训练 token。TP/PP 不增加独立样本数。
- 字节 `B`、十进制 `GB=10^9 B`、二进制 `GiB=2^30 B`。**7 GB ≈ 6.519 GiB**，不是 7 GiB。
- 激活单次通信张量 `[micro_batch, sequence, hidden]`，BF16，`A=1×1024×4096×2=8,388,608 B=8 MiB`。这不是完整激活驻留量。
- 通信以 **per-rank 发出 bytes** 计算，**不叠加接收**；理想 ring、无填充、无延迟。实际实现可用 tree/分层拓扑，不能直接套实测 NVLink 额定值。

### 持久状态推导

令 `Q=P_local`。DP group 在相同 TP/PP 坐标的 `d` 个 rank 上工作。

| stage | 权重 B | 梯度 B | master + Adam B | 总 B/参数（对 Q） | 默认总 GB/rank |
|---|---|---|---|---|---|
| 0 / DDP | 2Q | 2Q | 12Q | 16 | 28 |
| 1 | 2Q | 2Q | 12Q/d | 4+12/d | 12.25 |
| 2 | 2Q | 2Q/d | 12Q/d | 2+14/d | 9.625 |
| 3 | 2Q/d | 2Q/d | 12Q/d | 16/d | 7 |

ZeRO-3 与 FSDP full-shard 有相近的状态分片思想，**不是说 FSDP 实现一定采用本实验的精度、reshard 或梯度同步策略**。原库训练使用 FP32 参数与 autocast，不能拿其实际 allocated 直接验证这张 BF16 状态表。

默认 all-gather unit 为 125M 参数，额外预算完整权重缓冲 `2×125M=250 MB`。示例状态加一份缓冲为 7.25 GB。若预取两份为 7.5 GB；代码参数 `prefetch_units` 可改。这是**保守加完整 buffer 的局部账本，不是 peak 预测**：没有减去可能 alias 的 shard，也没有包含完整梯度临时量、激活（GPipe 最多留 m 份）、通信桶、allocator、workspace、非均匀 embedding。即使该值小于显存也不能判定可运行。

## 2. 最容易被漏掉的：通信次数属于哪个 step？

对完整逻辑张量 `S` B、`d` rank：

```text
ring all-reduce sent/rank = 2(d-1)/d × S
ring reduce-scatter sent/rank = (d-1)/d × S
ring all-gather sent/rank = (d-1)/d × S  # S 是 gather 后完整大小
```

将 `R=(d-1)/d × (2Q)` 记为一次 BF16 RS/AG 的发送量，默认 `R=2.625 GB`。为避免把内存与 `no_sync` 的口径混用，本实现明确选择：

| stage | 本实验的每 optimizer step 同步策略 | sent/rank/step | 默认 GB |
|---|---|---|---|
| 0 | 本地完整梯度累积，最后一次 AR | 2R | 5.25 |
| 1 | 本地完整梯度累积，RS 给 owner，owner 更新后 AG 权重 | 2R | 5.25 |
| 2 | **每 microbatch** RS，累积在梯度 shard；更新后 AG 权重 | (m+1)R | 23.625 |
| 3 | 每 microbatch：F 前 AG、B 前 AG、B 后 RS；F 后 reshard | 3mR | 63 |

这不是所有框架的固定通信量。`m=1` 时 stage2 与 DDP 同量，stage3 为 DDP 的 1.5 倍；`m=8` 不再如此。FSDP `no_sync` 可能以保留完整梯度换取少 RS；保留参数跨 F/B 又可少一次 AG。**改变同步/reshard 策略后，必须同步重算内存**。不能同时享受“分片梯度内存”和“无条件只同步一次”的两份红利。

### TP / PP 的单独账本

- 标准无 sequence parallel 的 dense Transformer：每层 F 两次、B 两次 AR。每个 rank 的 TP 发送量为 `4 × (L/p) × m × 2(t-1)/t × A = 4,294,967,296 B = 4 GiB/step`。假设完整 hidden 激活在 TP rank 复制，不包括 MoE/embedding/额外重算通信。
- PP 按一个 DP replica 内**所有 PP 边界、所有 TP rank**的总发出量报：`2 × (p-1) × t × m × A = 268,435,456 B = 256 MiB/step`。2 对应 F 激活与 B 激活梯度。这不是 per-rank，不能直接与 DP 字段相加。采用了每个 TP rank 独立传完整激活的朴素 PP 协议，生产可去冗余。
- 若链路有效发送带宽为 **50 GB/s（假想输入，不指任何显卡）**，默认 stage3 DP 的纯 payload 时间下界是 `63/50=1.26 s/step`。多桶 latency、重叠、拓扑竞争、TP 和 DP 是否共享链路会改变观测；不要把 DP/TP 字节盲目相加成迭代时间。

## 3. 从依赖图推导 GPipe 气泡，而不是死记百分比

本实验采用 **GPipe flush + 全 forward phase 屏障**。同一 stage 单资源；F/B 各耗 1 tick；传输 0 tick；先所有 F 再按 microbatch 逆序 B；不实现 1F1B、interleaving 或 zero-bubble。

```text
F(s,j).start = max(stage_available[s], F(s-1,j).end)
F_phase_end = max(F.end)
B(s,j).start = max(stage_available[s], B(s+1,j).end, F(s,j).end)
# 所有 B 的初始 stage_available 至少为 F_phase_end
```

`p=2,m=2` 的可核对时间线：

```text
tick     0   1   2   3   4   5
stage0  F0  F1   .   .  B1  B0
stage1   .  F0  F1  B1  B0   .
```

每阶段有效工作 `2m`，总长 `2(m+p-1)`，所以 `bubble=1-2m/[2(m+p-1)]=(p-1)/(m+p-1)`。默认 p=2,m=8：18 ticks、11.1111% 气泡。p=1 无气泡；m=1 时 `(p-1)/p`。这是假定等长 stage 的**理论设备空闲占比**，不是观测 GPU 利用率，不能外推到不均衡层或通信非零的流水。

`gpipe` 用依赖时间递推；`naive_ticks` 则每 tick 扫描 ready 队列，完成一批后才更新依赖，避免同一 tick 穿越多个 stage。两者独立对拍，还检查无重叠、无反向早于前向、依赖成立。

- 递推调度 O(pm) 时间与 O(pm) 事件存储；逐 tick reference 为小规模审计实现，反复扫描依赖，较慢，不作为调度性能基准。
- 增加 m 可以降低气泡，但固定 global batch 时会缩小 micro_batch，可能降低 GEMM 效率；还可能增加 FSDP gathers、激活驻留和调度开销。

## 4. 真实验证命令与断言

在仓库根目录：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s interview/systems/training -p 'test_*.py' -v
python interview/systems/training/lab.py
python interview/systems/training/lab.py --zero 0 --dp 1 --tp 2 --pp 2 --microbatches 1
# 预期错误：层数32无法均匀分成3个PP stage；exit code 2。
python interview/systems/training/lab.py --pp 3
```

默认 JSON 的关键精确值：

```json
{
  "world_size": 16,
  "global_batch_sequences": 32,
  "persistent_state_bytes_per_rank": 7000000000.0,
  "state_plus_full_gather_buffers_bytes": 7250000000.0,
  "dp_sent_bytes_per_rank_per_step": 63000000000.0,
  "tp_sent_bytes_per_rank_per_step": 4294967296.0,
  "pp_sent_bytes_all_ranks_one_dp_replica_per_step": 268435456,
  "gpipe_ticks": 18
}
```

6 个测试方法包括：所有 stage 的数值账本、d=1 退化、m 的通信作用域、ring 字节、错误输入，以及 p=1..5/m=1..9 共 45 组调度对拍与依赖验证。没有以 CPU 耗时假造 GPU 吞吐。

## 5. 故障诊断练习

| 观测/错误假设 | 先证伪什么 | 下一步单变量实验 |
|---|---|---|
| 估 7GB、实际 OOM | 是否把持久状态当 peak；是否有 all-gather+预取；实际参数/梯度 dtype | 记录 allocated/reserved/峰值时间线；固定 batch 改 wrap unit 或 prefetch，记录激活峰值 |
| 开 no_sync 后通信少但 OOM | full-gradient 累积是否破坏 sharded gradient 假设 | 相同样本量比较逐 micro RS 与延迟同步，核对 loss/更新一致，再看 peak |
| 提高 TP 后更慢 | AR 次数/消息与 GEMM 变小；跨节点链路 | 固定 global batch/模型/精度，检查 collective trace、算子形状、最慢 rank |
| PP 气泡比公式大 | stage 不均衡、非零 P2P、F/B 不等时、通信阻塞 | 先画真实 stage timeline，再逐项引入不均衡或网络成本 |
| 多卡 tokens/s 高了 | 是否弱扩展、global batch 是否变化、收敛是否可比 | 固定有效 global batch 与处理 token 总数，记录 tokens/s 和到目标 loss 的时间 |

真实框架实验可复用原库 [`collectives.py`](../../../llm_lab/collectives.py) 验 TP/带宽、[`train.py`](../../../llm_lab/train.py) 验 DDP/FSDP；本实验不再启动多卡。

## 6. 复述要点、追问与自评

**90 秒复述**：“我先区分 per-rank 持久状态、临时峰值和每 step 流量。TP/PP 先切参数，DP 再按 stage 切优化器、梯度与权重。通信次数必须带 microbatch/reshard/no_sync 假设。默认 m=8 的 ZeRO-3 虽只有 7GB 状态，却会发送 63GB/rank/step。GPipe 的气泡由依赖和阶段填充得到 1/9，但不能当作真实吞吐。最后以数值正确性、实际 timeline 和 profiler 校准。”

每项 0/1/2 分：0=不能解释，1=能推导，2=能用断言或实验反驳错例。

1. 状态、全局 batch、单位均能精确对账。
2. 能解释 m 对 stage0 与 stage3 通信为何不同。
3. 能手画 p=2,m=2，并证明依赖与气泡。
4. 能区分 payload 下界、通信重叠和硬件实测。
5. 能提出 OOM 与扩展退化的单变量诊断。

**8–10 分**可讲生产权衡；**5–7 分**补错例与独立验证；**≤4 分**先回到原库 B5。追问：sequence parallel 怎样改变激活/AR？checkpointing 如何影响 FLOP 与 gather 次数？跨节点优先放 TP 还是 DP，依据是什么？1F1B 相比 flush 如何改变驻留激活而不必改变理想 makespan？参数不均匀时怎样划 PP stage？不要在未扩展模型前声称已实现这些能力。

## 一手资料（核对模型假设）

- [ZeRO, Rajbhandari et al.](https://arxiv.org/abs/1910.02054)：状态分片与通信权衡。
- [Megatron-LM, Shoeybi et al.](https://arxiv.org/abs/1909.08053)：张量并行的列/行分片与集合通信。
- [GPipe, Huang et al.](https://arxiv.org/abs/1811.06965)：microbatch 与流水调度。
- [PyTorch FSDP 官方文档](https://docs.pytorch.org/docs/stable/fsdp.html)：`no_sync`、reshard、prefetch 的实际语义；版本变化须重新验证。
- [NCCL Tests 官方说明](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)：algorithm bandwidth 与 bus bandwidth，不与链路额定值混用。
