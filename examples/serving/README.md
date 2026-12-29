# 推理执行、KV 与服务调度

默认在仓库根用 **Python 3.12 标准库**运行，无需安装包、下载模型或访问 GPU。命令输出 JSON 并执行数值/状态断言；导入模块不运行实验。知识原文在[主站](https://daiwk.github.io/collections/learning/llm-interview/index.html)，30 篇逐条入口、阅读符号和具体限制见 [catalog.json](catalog.json)。

可选真实GPU入口：给 scheduler 的 batching/chunked 或 quantization 的 weights/kv 追加 `--device cuda`，会显式导入PyTorch张量后端 [gpu.py](gpu.py)，无卡报错而非回退。真实小模型批推理、分块KV缓存、INT4/KV量化的张量shape、中文说明和实测限制见 [GPU运行说明](../../docs/GPU_EXAMPLES.md) 与 [验证记录](../../docs/GPU_VALIDATION.md)；原标准库命令不变。

## 从输入核对结果

| 从仓库根执行 | 应看到什么 |
|---|---|
| `python -m examples.serving.attention --case prefill` | 分块/整段误差 0；投影位置 7 对 28 |
| `python -m examples.serving.attention --case fork` | 正确分叉误差 0；三角掩码串读误差约 0.578 |
| `python -m examples.serving.attention --case split` | 正确归并约 6.698；错误局部均值 5 |
| `python -m examples.serving.attention --case window` | 3 个环形槽、逻辑位置 7；只与窗口参考等价 |
| `python -m examples.serving.cache --case pages` | COW 隔离，使用 3 页，释放后空闲 5 页 |
| `python -m examples.serving.cache --case prefix` | 本租户复用 4 token，跨租户 0；驱逐不破坏活跃引用 |
| `python -m examples.serving.cache --case preempt` | 暂停释放 2 页；恢复保留已交付 `[7,8]`，不重复发送 |
| `python -m examples.serving.scheduler --case batching` | 等待者首字：连续批 5.1 ms，固定批 13.6 ms |
| `python -m examples.serving.scheduler --case chunked` | 大/小块最坏 ITL 7.9/1.9 ms；文档 TTFT 8.5/26 ms |
| `python -m examples.serving.scheduler --case admission` | deadline/租户 token 配额分别拒绝；DRR 首轮关键/关键/普通 |
| `python -m examples.serving.quantization --case weights` | INT4 编码 16 B + scale 32 B；输出误差在计算上界内 |
| `python -m examples.serving.quantization --case kv` | K 时间轴、V 特征轴分组；保留最近 2 行，608 B，误差 <0.01 |
| `python -m examples.serving.speculative` | 精确首 token 分布误差 <1e-12；完美草稿 20 token 用 5 轮验证 |
| `python -m examples.serving.topk` | `[98,96,95,93,92]`；少上传会漏 93，并列去重保序 |
| `python -m examples.serving.architecture --case pd` | ACK 前失败不丢源，满池回压，位置正确；交接预算约 24.475 ms |
| `python -m examples.serving.architecture --case tiered` | 写慢层失败不丢最后副本；快/慢恢复约 33.55/134.22 ms |
| `python -m examples.serving.architecture --case core` | 连续命中 2→7 块，仅搬 1 块；私有失效尾块先淘汰 |
| `python -m examples.serving.architecture --case routing` | 选择无缓存 B：预计 100 ms，而全命中 A 排队 300 ms |
| `python -m examples.serving.architecture --case pool` | 远端预算 31.47 ms < 重算 81.92 ms；过时目录必须重新核对 |
| `python -m examples.serving.architecture --case parallel` | 两片部分和归约为 `[7,10]`，不能错误拼接 |
| `python -m examples.serving.capacity --case capacity` | 128 KiB/token，4096 token=512 MiB；故障预留后副本下界 4 |
| `python -m examples.serving.capacity --case cost` | 省 3584 个投影位置、919296 对注意力；慢缓存使排队增加 |
| `python -m examples.serving.operations --case graphs` | 9→16 桶，padding=7；模拟图 250 us 比 eager 235 us 更慢 |
| `python -m examples.serving.operations --case metrics` | ITL `[10,10,200]` ms，TPOT=220/3 ms；4 请求中 1 个达标 |
| `python -m examples.serving.operations --case trace` | 900 ms 中 queue 占 600；重叠 span 不能直接求和 |
| `python -m examples.serving.operations --case autoscale` | 60 s 冷启动积压 3000；到第 120 s 才清空 |
| `python -m examples.serving.operations --case rollout` | 缺长输入切片先等待；长输入 SLO 不过则回滚，保留旧容量 |

## 验证与计时分开

```text
python -m unittest examples.serving.test_numerics examples.serving.test_state examples.serving.test_catalog -v
python -m examples.serving.validate
python -m examples.serving.attention --case timing
```

前两条验证 60 个测试及 30 条 catalog 记录（27 条不同命令，6 条 shared 记录分属 3 组），结果见 [VERIFICATION.md](VERIFICATION.md)。最后一条才测**真实本机 CPU Python wall clock**：预热后 5 次中位数，单位 ms，不含网络，不保证缓存路径在所有规模更快，也不代表 GPU。其他 ms/us 全为给定时间戳、成本预算或合成队列。

## 读代码时先保住的边界

- 调度器：`1 ms + 0.1 ms × prefill token + 0.5 ms × decode token` 是明确给定的合成轮次成本；结束即归还页，按输出上限预约增长空间。它不是吞吐预测器，`Admission.max_queued` 保守限制全部未释放请求（排队+在途）。
- 缓存：页引用/COW、LRU、命名空间与失败回滚是真数据结构；整数 payload 替代 KV 向量。跨机事务是同步模拟，不保证崩溃恢复或 ACK 丢失后的 exactly-once。
- 数值：单层 4 维注意力用正弦加法位置，不是完整 LLM/RoPE；INT4 真打包但 scale 用 float64。小模型验证分布/误差，不验证真实任务质量。
- GPU 可迁移核心：投影 GEMM、offset/分叉掩码、页表 gather、KV append/COW、split-K 的 `(m,l,u)` 归并、INT4 解包融合及局部 top-k；控制面的准入、租约、路由与观测不应盲目搬进 kernel。
- 未实测：CUDA Graph、FlashAttention IO、NCCL、RDMA、异步卸载、编译器性能和线上 P99。CoRE/APP、Mooncake、KIVI 只覆盖 catalog 注明的机制子集，不冒充论文系统复现。
