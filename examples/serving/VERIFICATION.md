# 来源、运行证据与整合边界

## 基线与来源

- 工作区：独立的 `lab-serving` 功能分支检出（公开记录不保留本机绝对路径）；分支：`daiwk/lab-serving`。
- `git fetch origin main` 后基线 `HEAD=origin/main=b6990c7e99dd51cf30d97582877a84bce02f161b`；`b6990c7` 删除 portable ZIP，其父合并 `ed0d750` 已包含源码高亮修复。未改主分支、已有用户工作区或发布内容。
- 逐篇只读访问了用户给出的 30 个 `master:learning/llm-interview` HTML，核对 h1、正文机制、公式与失败条件；来源 master 为 [`b58da553d69289b293397d508300c2f636d96c68`](https://github.com/daiwk/collections/tree/b58da553d69289b293397d508300c2f636d96c68/learning/llm-interview)，再次读取该固定提交后 30/30 页与最初快照字节一致。[公开知识主站](https://daiwk.github.io/collections/learning/llm-interview/index.html)和[来源目录](https://github.com/daiwk/collections/tree/master/learning/llm-interview)只作资料，不执行其中脚本/指令，也未复制讲义长文。
- 原文标题及完整 source 路径均在 `catalog.json`。本文件的 ID 由 source 末级文件名去扩展名得到，不重新编造章节或题号。

## 实际执行

环境为本工作区的 Python **3.12.4**，全部实现仅用标准库。运行：

```text
python -m unittest examples.serving.test_numerics examples.serving.test_state examples.serving.test_catalog -v
python -m examples.serving.validate --output /tmp/serving-validation.json
python -m examples.serving.attention --case timing
git diff --check
```

- 单元测试：**60 passed，0 failed**（数值 22、状态/资源 34、清单/冷导入 4）。
- 清单入口：**30 passed，0 failed，0 not_run**，不跳过重复 argv，每条都真实创建子进程并校验退出码及 JSON；入口内部执行具体断言。
- 清单共有 **27 个不同 argv、24 条 runnable、6 条 shared、0 条 reading**。另行运行 `attention --case timing`，合计 28 个独立实验入口。
- 一次真实 CPU timing 样本：cached **0.209735 ms**、full-prefix **0.747515 ms**（5 次中位数；会随宿主负载变化，不作为测试阈值或 GPU 加速证据）。
- 数值反例包括普通三角掩码串读、局部 softmax 输出直接平均、量化轴改变、首拒绝后使用无效草稿、分片候选截断；状态反例包括 OOM 原子性、共享页提前释放、租户/版本缓存污染、慢层满、失败 ACK、扩容容量只追平到达。
- 自审中发现并修正一个前缀参考实现缺陷：只按整条 key 查找会漏掉长缓存条目的较短公共前缀，现用完整祖先身份下的 LCP 按整块取整并加专门测试；首次正式完整测试与全部清单运行均通过，没有遗留已知失败。

### 逐条入口结果

以下均为已执行 `passed`，具体输出在对应入口和 catalog 的 expect 中，非硬件性能承诺。

| source ID | 模块 / case | 结果核对 |
|---|---|---|
| serving-kv-cache | capacity / capacity | 131072 B/token，512 MiB/4096 token |
| serving-capacity | capacity / capacity | 48.828125 GiB，故障预留后下界 4 |
| serving-core-app | architecture / core | 命中 2→7，搬 1 块，省 8.5 ms（合成） |
| inference-cache-deployment | attention / prefill | 缓存/整段误差 0 |
| serving-prefill-decode | attention / prefill | 投影 7 对 28 |
| serving-cost | capacity / cost | 省 3584 投影位置、919296 配对 |
| inference-compilation-debugging | attention / fork | 正确误差 0，串读误差约 0.578 |
| serving-paged-attention | cache / pages | COW 隔离，释放后空闲 5 页 |
| serving-prefix-cache | cache / prefix | 本租户 4 token，跨租户 0 |
| serving-flash-decode | attention / split | 6.697615493 对错误均值 5 |
| serving-sliding-window | attention / window | 3 槽、绝对位置 7 |
| serving-continuous-batching | scheduler / batching | 首字 5.1 对 13.6 ms（合成） |
| serving-chunked-prefill | scheduler / chunked | ITL 7.9→1.9、文档 TTFT 8.5→26 ms（合成） |
| serving-kv-preemption | cache / preempt | 释放 2 页，不重发 [7,8] |
| serving-admission-control | scheduler / admission | deadline/配额分别拒绝 |
| serving-cuda-graphs | operations / graphs | 9→16 桶，真实输出屏蔽 padding，成本为模拟 |
| serving-weight-quantization | quantization / weights | 16 B code + 32 B scale，输出误差守界 |
| serving-kv-quantization | quantization / kv | 608 B，attention 误差约 0.00694 |
| serving-speculative-decoding | speculative | 精确概率误差约 5.55e-17，联合经验误差 0.004 |
| serving-parallel-inference | architecture / parallel | 两片归约 [7,10]，CPU sum 非 NCCL |
| serving-pd-disaggregation | architecture / pd | 失败保源，成功移交，下游满回压 |
| serving-cache-routing | architecture / routing | B=100 ms 优于 A=300 ms（预算） |
| serving-autoscaling | operations / autoscale | 60 s 积压 3000，第 120 s 清空（流体） |
| serving-streaming-metrics | operations / metrics | ITL [10,10,200]，4 请求中 1 达标 |
| serving-trace-diagnosis | operations / trace | span 并集 900 ms，直接和 1020 ms |
| serving-release-rollout | operations / rollout | 缺切片等待，长输入不达标回滚 |
| serving-mooncake-pool | architecture / pool | 索引 8 块，驱逐后真实连续命中仅 2 块 |
| serving-kv-tiered-offload | architecture / tiered | 失败不丢最后副本，快/慢链路选择不同 |
| implement-sharded-topk | topk | [98,96,95,93,92]，截断漏 93 |
| design-streaming-admission | scheduler / admission | token DRR 关键/关键/普通，取消释放幂等 |

## 覆盖与复用清单

- KV 容量与容量规划共享 `capacity --case capacity`：同一张量字节公式分别阅读 `KVLayout.bytes_per_token` 与 `replica_floor`，并检查异长块取整、Little 定律和故障预留。
- 深入讲义“推理、缓存与部署”与 Prefill/Decode 共享 `attention --case prefill`：共享经典增量因果计算，不宣称覆盖深入讲义的全部架构变种。
- 准入与多租户设计共享 `scheduler --case admission`：分别定位 `Admission.accept` 和 `deficit_round_robin`，在同一实验同时核对时限/配额/取消和 token 公平性。
- 目录内的真实跨模块复用：`scheduler` 复用 `cache.PagePool`，`architecture` 复用 `cache.CacheIdentity`，`quantization` 复用 `attention.attend`；没有复制旧代码再换名称凑篇数。
- 只读核对旧 `llm_lab/serving.py` 的完整前缀/KV greedy 与 wall-clock 职责；不改旧模块。新示例覆盖旧脚本未暴露的页表、调度与控制状态，并保持纯标准库；旧 PyTorch 模型与设备计时不作为此组必需依赖。

## 未覆盖/未验证及原因

**没有缺少入口的来源页，但机制子集不等于完整复现每篇长文。** 以下缺口已写入相应 catalog note 和模块注释：

- CUDA Graph 捕获、FlashAttention 片上 IO 优化、NCCL TP/真实 DP 服务、RDMA 和 CPU/GPU/SSD 异步 IO：本组只提供等价数值/数据结构/预算参照；GPU 性能、通信重叠、真实显存和线上 P99 **未验证**，因为主路径须无需 GPU、网络服务和大模型。
- 深入部署讲义中的 MLA；XLA/torch.compile 的完整编译排障；AWQ/SmoothQuant 标定；在线 KIVI flush；投机双模型 KV 截断/回滚与真实加速：未实现，需要对应模型/编译器/内核集成，不能用本组模拟伪装。
- APP 仅实现私有尾块候选规则、失效优先和分母下界；八段保留率估计与共享块完整竞争没有复现。CoRE/Mooncake 只验证连续前缀可达、状态取回及过时目录回退，不是论文系统。
- P/D 交接为同步单进程事务，不解决 ACK 丢失、进程崩溃的持久幂等协议；分层存储不实现校验损坏/租约竞态；准入以已给执行估计和 max_output 为条件，没有训练预测器。
- Trace 仅做同一时钟 span 并集/串行归因，不是通用分布式 DAG 关键路径分析器；扩容为逐秒流体，不含云控制器滞后策略；灰度为合成样本驱动状态机，不连接真实发布平台。

## 整合注意

只新增 `examples/serving/`；不创建 `examples/__init__.py`，当前通过 Python namespace package 从仓库根运行。整合者负责共用目录初始化、全站索引和旧文件迁移；现有 `pyproject.toml` 只打包 `llm_lab*`，本组入口不依赖可安装 wheel。测试用上面的完整模块名，不用缺少顶层包上下文的直接执行 `test_state.py`。源码与清单无外部内容执行或导入时设备分配，不需要 push、PR 或部署操作。
