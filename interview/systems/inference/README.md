# 推理实战：KV 装得下，为何 TPOT 仍高？

[返回系统方向](../index.html) · [可操作白板](index.html) · [参考实现](lab.py) · [自动测试](test_inference.py)

**目标**：不只算 KV 容量。真正实现分页状态、GQA 和跨块 softmax，保证与 dense 版语义一致，再用算力/带宽下界解释瓶颈。建议 90 分钟：推导 20、代码 40、定位与追问 30。CPU + Python 标准库，无模型权重，无 GPU。

## 0. 白板题与交付物

第一题：给定 query `[Hq,D]` 与缓存 `[T,Hkv,D]`，实现单层、单请求、单 query 的因果 GQA。KV 放在非连续物理页，每页 `page_size` 个 token。要求释放后可复用、OOM 不留下部分写入、末页空槽不能进入 softmax、query 头不能误映射到 KV 头。**不能先把完整 K/V 或完整 scores 拼回来再称为“分块实现”。**

第二题：7B dense 模型，32 层、Hq=32、Hkv=8、D=128、BF16。batch=1、prefill=2048 token，decode 前旧上下文 T=2048。假想单设备 100 TFLOP/s、1000 GB/s：给出 KV、FLOP、最小流量和时间下界。解释 GQA、batch 与分页分别优化什么，不承诺任何具体显卡的性能。

交付：`PagedKV.append/release/blocks/attend`、独立 `dense_attention` oracle、`roofline` 与 `latency_metrics`，以及能重放的错误案例。参考实现均已完整可运行，建议先不看答案写一版。

## 1. prefill/decode：先分清哪一个 token 的时间

- **Prefill**：一次处理 S 个 prompt token，投影/FFN 近似大 GEMM；因果 attention 每个 query 只看不晚于自己的位置，建立 KV，并由最后位置 logits 产生第一个输出 token。
- **Decode**：每轮把上一个输出 token 作为当前输入，新增一对 K/V，再读旧 KV；对每条活跃请求通常只产生一个新输出。矩阵较“瘦”，权重与 KV 流量往往更重要，但不能不看 batch、上下文长度就断言一定带宽瓶颈。
- 本实验 attention 的 `position` 是**已在缓存中的 query 的绝对位置**，有效 key `j <= position`。比如旧缓存 4 个 token 后一次追加 3 个，后续三个 query 的 position 应为 4/5/6，不是 0/1/2。非方形缓存 mask 的模型级回归可复用原库 [`attention.py`](../../../llm_lab/attention.py)。
- TTFT = 第一个输出完成时间 − 请求到达时间；服务端口径可含排队/网络/分词，必须说明。TPOT = `(最后完成 − 第一完成)/(输出数−1)`。只输出 1 个 token 时 TPOT **未定义**（实现为 `None`），不是 0。

可验的**合成时间戳**：arrival=10ms，outputs=[35,43,55]ms，则 TTFT=25ms，TPOT=(55−35)/2=10ms，E2E=45ms；它不是任何硬件实测。TPOT 是平均间隔，不等于 P95 ITL，也不应拿 `E2E/输出数` 代替。

## 2. GQA 与分页：形状、生命周期与容量

`Hq/Hkv=G` 个 query heads 共用一个 KV head，映射是 `kv_head = query_head // G`，不是 `% Hkv`。Q `[Hq,D]`；K/V 每 token `[Hkv,D]`；输出 `[Hq,D]`。GQA 不意味着要物化 repeat 后的 K/V。

全模型未量化、未分片 KV：

```text
KV_bytes/token = 2(K+V) × L × Hkv × D × element_bytes
               = 2 × 32 × 8 × 128 × 2 = 131072 B = 128 KiB
KV(batch=1,T=2048) = 268435456 B = 256 MiB
```

这里只模拟**单层**页中真实向量，全层容量另由公式计算。页表 `tables[seq][logical_page] -> physical_page_id`，offset 为 `position % page_size`。每请求独占页，无 prefix sharing/COW、无 eviction、无 CPU offload。append 前先校验整个输入的形状、有限值及新增页数，再写数据；失败不改变缓存。release 删除页内容后归还最小可用页号，避免旧请求的数据被新请求读到。

按长度 n：`pages=ceil(n/page_size)`，`allocated_slots=pages×page_size`，`slack=allocated_slots−n`。多请求 slack 分别求和；每请求内部碎片 < 一页（本实现无共享）。页容量单位为 **token slot**，不是 bytes，真实页元数据与对齐未模拟。

### 手算可核对的页表

默认随机 demo：seed=7，A 有 7 tokens，B 有 1 token，page_size=3。先写 A 的前 3 个，再写 B，再追加 A 的后 4 个：

```text
A logical pages -> [0,2,3]     B -> [1]
有效8个 token，占12个 slot，slack=4
释放B后：有效7，占9，slack=2，free_pages 从12变13（总16页）
```

网页另提供**完全手算的小例子**：page_size=2，A 的 K=[[1,2],[3,4],[5,6]]、V=[[2,20],[4,40],[6,60]]，每行是一个 token 的两个 KV head，D=1、Hq=4；A 先写 2 个，插 B 1 个，再补 A 第3个。A 页表 `[0,2]`，B `[1]`；释放 B 前占 6 slots，slack=2；释放后 A 占 4，slack=1。query 四个头均为 0、position=2 时 softmax 均匀，输出 `[[4],[4],[40],[40]]`。此输出有独立 CPU 精确断言；它与随机 demo 是**两个标明输入的样例**，不混为同一数值。

**分页不是压缩**：它解决动态增长、物理连续性和请求间复用，不能减少有效 token 的 KV 字节。page 小则内部碎片少但元数据/寻址多；page 大则反之。

## 3. 在线分块 softmax：不能对每块 softmax 后取平均

对一个 query head，score `s_j=<q,k_j>/sqrt(D)`。dense 实现先存全部可见 scores，再稳定 softmax。分块版只留三个跨块状态：最大值 `M`、指数和 `Z`、加权向量 `U[D]`。初始 `M=-∞, Z=0, U=0`。

读新块 scores `s`、values `v`：

```text
M' = max(M, max(s))
a  = exp(M - M')
w_j = exp(s_j - M')
Z' = a Z + Σ_j w_j
U' = a U + Σ_j w_j v_j
out = U / Z   # 所有可见块完成后
```

改变最大值基准时，旧分母和旧分子都要乘 `a`。首块 `exp(-∞)=0`。只处理 `j<=position`，跳过未来块，末页仅遍历有效项，避免 `None` 或 padding 进入分母。query 一定有位置 0..position 至少一个可见项；本实现拒绝无效 position，**没有宣称支持全 masked 行**。

错误示例：两块单元素 logits 分别为 0 和 ln(3)，values 分别 0 和 10。每块 softmax 再平均得到 5；正确整体 softmax 为 `0×1/4+10×3/4=7.5`。仅保留各块归一化输出会丢掉跨块质量。

```python
# lab.py 中的核心，不需要拼接完整的 K/V 或 scores
new_max = max(maximum, max(scores))
correction = math.exp(maximum - new_max)
weights = [math.exp(s - new_max) for s in scores]
denominator = correction * denominator + sum(weights)
numerator = [correction * old + sum(w * token[1][kv_head][d]
             for w, token in zip(weights, visible))
             for d, old in enumerate(numerator)]
```

复杂度：单 query 总 FLOP O(Hq T D)，持久 KV O(T Hkv D)，页表 O(ceil(T/page_size))；dense scores scratch O(T)，本实现按 head 串行，临时 scratch O(page_size+D)，缓存页切片还会创建 O(page_size) 引用。它只借鉴在线 softmax 的数值状态，**不是 FlashAttention GPU kernel，也没有 tiling/shared-memory/Tensor Core 优化或 backward**。Python 双精度对拍不等于 BF16 误差验证。

## 4. Roofline：用可复核的乐观下界排除错误归因

固定假设：单设备，权重 BF16，全层 KV BF16、无分片/量化，理想 GQA 头间 KV 复用；每次 forward 权重从 HBM 读一次；忽略 norm、激活函数、softmax、sampling、网络、排队、调度、通信；`P` 是参与 dense 乘加的近似参数数，不是精确图 FLOP。multiply+add=2 FLOP，TFLOP/s=`10^12`、GB/s=`10^9`。

令 `k=KV_bytes/token`，B=batch，S=prefill token，T=decode **旧**上下文（当前 token 加入后长度 T+1）：

```text
F_prefill = 2 P B S + 4 L Hq D B [S(S+1)/2]
F_decode  = 2 P B   + 4 L Hq D B (T+1)
Bytes_prefill >= P*2 + k B S          # 理想最小 KV 写入；非实际 IO 估计
Bytes_decode  >= P*2 + k B T + k B    # 读旧 KV + 写新 KV；新 token 假定片上复用
t_lower = max(F / peak_FLOPs, Bytes / peak_bytes_per_second)
```

prefill 使用理想三角注意力 FLOP，没有把被 mask 的上三角也算进来；真实 kernel 的 tile、重读、Q/O/中间激活 IO 会使流量更多。故 `prefill.memory_ms` 是极乐观基线，不可用它预测 FlashAttention 的加速倍数。FLOP 与流量不是同时达到的运行承诺。

默认 **假想** 100 TFLOP/s、1000 GB/s（不声称是 A100/A800/H100 参数）：

| 字段 | Prefill B=1,S=2048 | Decode B=1,T=2048 |
|---|---:|---:|
| FLOP | 29,772,048,498,688 | 15,074,266,112 |
| 理想 HBM bytes | 14,268,435,456 | 14,268,566,528 |
| compute 下界 ms | 297.720485 | 0.150743 |
| memory 下界 ms | 14.268435 | 14.268567 |
| 较大者（下界，非预测） | 297.720485 ms | 14.268567 ms |

在本口径下，prefill 更接近算力约束，decode 更接近带宽约束。把 prefill 下界视为**无排队/无网络的 TTFT 组成下界**，decode 下界视为**活跃 batch 同步迭代的 TPOT 组成下界**；不能标成用户观测 TTFT/TPOT。batch 增大可摊薄权重流量，但每请求 KV 仍线性增长，延迟可能增加；吞吐 `B/t_iter` 与每请求 `1/t_iter` 不是一回事。

GQA 由 Hkv=32 改 8，在固定 P 的抽象中 KV 缩小 4 倍，但 14GB 权重没缩小，所以 B=1 时 **decode 不会快 4 倍**。真实结构改变 Hkv 也改变 K/V 投影参数与 FLOP，此处为了单变量诊断固定 P，需要显式说明。

## 5. 可重复 CPU 小样例与数值断言

在仓库根目录：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s interview/systems/inference -p 'test_*.py' -v
python interview/systems/inference/lab.py
python interview/systems/inference/lab.py --page-size 1 --batch 8 --kv-heads 1
# 预期错误：Hq=32无法均匀分给3个KV head，exit code 2。
python interview/systems/inference/lab.py --kv-heads 3
```

默认随机 demo 输出（误差尾数可随平台略变，阈值不变）：

```text
A -> [0,2,3]，B -> [1]；release 前 slack=4，后 slack=2
max_absolute_error < 1e-12  # 本次约5.55e-17
first_query_head_output ≈ [0.0673676351, 0.3312626977, 0.0688114400]
kv_bytes_per_token_all_layers = 131072
decode.lower_bound_ms = 14.268566528
```

9 个测试方法：GQA/MHA/MQA（4 组头配置）×3 seeds×5 页大小×3 query 位置，共60个分页配置/180次 dense 对拍；分块追加与未来屏蔽；零 query 的精确均值；极端 logits=1e6 稳定；OOM/形状错误原子性；页复用/重复释放；外部列表修改不污染 KV；容量/流量单位、GQA 与 FLOP 口径；时间戳分母与单输出。页面使用相同的公式和手算样例，并有 Node 自动测试。

## 6. 从错例到生产定位

| 现象 | 先查正确性/口径 | 生产扩展与单变量证据 |
|---|---|---|
| page_size 一变输出就变 | 在线分母/分子是否同基准；末页空槽；物理/逻辑页混淆 | 固定 QKV 跑多页大小、随机页号/回收顺序，对拍 dense 后再测性能 |
| 首 token 对，后续错 | query 绝对 position、GQA head 映射、chunked cache mask | 逐位置 logits/attention 对拍，不只看 greedy 最终文本 |
| 长请求挤压短请求 TTFT | 排队与大 prefill 是否阻塞 decode | 连续批处理按 iteration 接纳/移除请求；限制 prefill token budget/分块 prefill，记录每请求到达和输出时刻 |
| continuous batching 吞吐高但 TPOT 差 | 大活跃 batch/长上下文增加 KV 扫描；均值掩盖 tail | 固定到达分布和 SLO，分别记录 TTFT/ITL P50/P95/P99 与成功吞吐，扫 batch/预算 |
| KV 只占小显存但 decode 慢 | 容量充足≠带宽足；小 batch 权重占主流量 | profiler 检查实际 HBM bytes、kernel 时长/occupancy/launch，扫描 batch/上下文/量化 |
| 分页更省空间但更慢 | 页表访存、不连续 gather、页太小 | 相同有效 token/语义，扫 page_size，分别记录页利用率、实际流量与端到端 tail |

本实现**没有**连续批处理/请求抢占调度器。分页是其内存基础之一，不能等同于连续批处理；这里有意把“已运行的页分配与算子”和“生产拓展设计”分开。真实服务可复用原库 `serving.py` 的 greedy/cache 对照，再接可信 vLLM/框架，固定模型/精度/请求分布/预热/计时区间后验证，不在本任务抢占 GPU。

## 7. 复述、自评与追问

**90 秒复述**：“Prefill 产首 token 并建立缓存，decode 每步追加再读缓存。GQA 把多个 Q 头映射到少量 KV 头，分页按逻辑块管理不同请求但不压缩有效数据。我的页内分块 attention 用最大值、分母、加权向量三个状态稳定合并，和 dense 在多页、多头、位置及错误输入上对拍。容量账本之后，我用算力与最小 HBM 流量下界判断先查哪里；默认小 batch 的权重流量占主导。TTFT、TPOT、吞吐、tail 都需独立测量，不把解析下界写成硬件跑分。”

每项 0/1/2 分（不能解释/能推导/能以测试证伪）：

1. 清楚 Hq/Hkv/D 形状、整除与 head 映射，能手算 128 KiB/token。
2. 能写页表生命周期和 OOM 原子性，不把分页当压缩。
3. 能推导在线 softmax 并说明只对块结果平均为何错。
4. 能区分 prefill/decode FLOP 与理想流量，准确声明下界限制。
5. 能定义 TTFT/TPOT 并设计含排队与尾延迟的服务实验。

8–10 分再讲 kernel/服务耦合；5–7 分补错例；≤4 分回到原库 B1/B7。追问：若有 prefix sharing，谁维护引用计数和 COW？TP 后 KV heads 小于 TP 度时如何分配/复制？KV INT8 怎样引入 scale、反量化和误差验证？不同长度连续 batch 如何避免 HOL blocking？量化权重后为什么 KV 长度更容易成为瓶颈？这些是延伸设计，不声称已实现。

## 一手资料

- [FlashAttention, Dao et al.](https://arxiv.org/abs/2205.14135)：IO-aware attention；本文仅复现在线归约状态，不冒充其 GPU 算法完整实现。
- [Self-attention Does Not Need O(n²) Memory, Rabe & Staats](https://arxiv.org/abs/2112.05682)：稳定分块 attention 的数学思路。
- [GQA, Ainslie et al.](https://arxiv.org/abs/2305.13245)：query 头分组与 KV 复用。
- [PagedAttention/vLLM, Kwon et al.](https://arxiv.org/abs/2309.06180)：分页、共享与服务内存管理；本实验独占页，没有共享/调度器。
- [Orca, Yu et al.](https://www.usenix.org/conference/osdi22/presentation/yu)：iteration-level scheduling，**论文 Orca 与本 IDE 名称无关**。
- [NVIDIA CUDA Best Practices: Bandwidth](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#bandwidth)：理论/有效带宽与 GB/GiB 口径。
