# 训练系统：从张量、事件和恢复状态核对

在**仓库根目录**运行。Python 3.12 + 已有 CPU PyTorch，标准库 unittest；无下载、GPU、NCCL 或外部服务依赖。两个进程的用例要求 PyTorch 编译了 Gloo，并允许本机进程通信。入口显式限制 CPU 线程；不创建 CUDA context、不占共享 GPU。

```bash
python -m examples.training.kernels --case attention
python -m examples.training.distributed --case tensor
python -m examples.training.schedules --case pipeline
python -m examples.training.restart
python -m unittest discover -s examples/training -p 'test_*.py' -v
python -m examples.training.verify --report examples/training/verification.json
```

最后一条**按 catalog 的 30 条记录逐条执行**，共享入口也重复运行，并运行测试；结果含每条 argv、退出码、stdout/stderr，不以“未执行”充当通过。

## 命令与核对值

下表 `模块 / case` 表示 `python -m examples.training.模块 --case case`；`restart` 不带参数。浮点结果按断言容差比较，不要求不同 PyTorch 版本的末尾位一致。一个方法服务多篇文章时，用 `catalog.json` 的 `focus` 找具体函数，不按课文章数复制脚本。

| 模块 | case | 可核对结果 |
|---|---|---|
| kernels | roofline | 1 TFLOP、20 GB：下界 6.6667 ms、上界 150 TFLOP/s |
| kernels | occupancy | 128/64 寄存器时驻留 block 2/4、占用率 25%/50% |
| kernels | coalescing | 连续地址 4 sector；stride32 为 32 sector、32 路 bank 冲突；padding33 消冲突 |
| kernels | tiling | 7×9 与 9×5 对拍；模型输入读 261 而非逐标量读 630 |
| kernels | fusion | 16 个 FP64 元素，三步模型流量 768 B → 256 B，输出一致 |
| kernels | attention / fa4 | 因果 attention 对 dense 误差 <1e-12；FA4 延迟重缩放不增加修正次数 |
| distributed | collectives | AR=[1,3,5,7]；RS→AG=AR；A2A 的源/目的均核对 |
| distributed | sharding | 每 rank 4 参数、8 个 Adam 矩元素；两卡不等样本数下，更新对全量 Adam 误差 <1e-12 |
| distributed | tensor | 列切/行切：输出、输入梯度和两片权重梯度全部对拍 |
| distributed | sequence | 本地 LN 保存 [3,4]、96 B，复制为192 B；AG→线性部分和→RS正确 |
| distributed | context | 两轮真实 KV 环；因果可见配对 6/15；输出误差 <1e-12 |
| distributed | expert | Top2 共16次分配 [5,3,5,3]，dropless；变长 A2A 往返后正确加权合并 |
| schedules | pipeline | 4段8微批22ticks；1F1B激活峰值[4,3,2,1]，GPipe[8,8,8,8]；真实反传梯度一致 |
| schedules | buckets | 小桶尾部12ms、大桶42ms；高启动开销时小桶反而慢 |
| schedules | timeline | 计算[0,100]、通信[40,120]：并集120ms而非180ms |
| schedules | diagnose | 原180ms；网络服务减半170ms；修复慢rank后130ms |
| schedules | async | 假定每块搬运4us/计算8us，8块单缓冲96us、双缓冲68us，无读写覆盖 |
| schedules | topology | 相同逻辑TP组，物理映射使跨节点组数量从0变2 |
| resources | memory | 7B、DP8，ZeRO0/1/2/3常驻112/38.5/26.25/14GB；同时存活峰值24GB |
| resources | recompute | CPU前向保存量4352→512 B；前向调用1→2；loss、dX、dW一致 |
| resources | precision | 1e-8直接FP16为0、缩放后可见；unscale后裁剪，weight=.9；非有限梯度跳步 |
| resources | budget | 7B/100B活跃训练4.050926天；14B/1T墙钟39～40天，超30天目标 |
| resources | input | 有效11/处理15个位置；padding mask loss对拍；预取事件64→46ms |
| restart | — | 中断恢复后7步逐位相同、step=11；残片/损坏拒绝；缺Adam或RNG会分歧 |
| rl_systems | updates | 梯度/步长/FP32主权重/BF16副本计数3/3/3/2；累计路径12、净位移0 |
| rl_systems | evaluation | 同权重更新比=1而行为比≠1；生成100→150但有效条数40→30；pass@1=.375、pass@2=2/3 |
| rl_systems | communication | 假定128KiB/轮：四轮合批分摊服务14.62144→5.62144us，但平均响应更慢 |

## 范围与不能外推的结论

- **真实运算**：CPU 分块矩阵乘、在线注意力、autograd、低精度转换、Adam 与完整训练恢复。Gloo 用例运行两个真正进程，实际执行 AllReduce、ReduceScatter、AllGather、变长 AllToAll 和 P2P 环。完整权重/数据在每 rank 存一份仅用于数值对照，不能据此测分片后的真实进程内存。
- **模型/模拟**：occupancy 资源装箱、sector/bank 地址分组、HBM 流量、rank 拓扑、桶调度、1F1B 时间、输入预取、FA3 双缓冲、DeepEP 合批、6ND 工期与显存生命周期。所有设备/延迟参数是假设；CPU 耗时不是 GPU 性能，不报告伪造的 MFU/NCCL 带宽。
- **论文特性只覆盖相应机制**：FA3 未实现 TMA/WGMMA/FP8；FA4 只实现基准延迟重缩放，未实现 TMEM、软件指数近似或双 CTA 反向；DeepEP 未实现 RDMA/NVSHMEM。FA4 阈值为 **log2 单位**，每次与实际保留基准比较；没有省略任何可见 key。
- **恢复**：模型、Adam、scheduler、Torch/Python RNG、全局步和数据排列/游标均保存；本例 FP64 无 AMP scaler。两片由单进程写入，manifest 最后原子发布并检查 SHA-256；无跨拓扑 reshard、远端对象存储、父目录 fsync 或断电耐久性保证。
- **计量**：B=byte，GB/TB=10 的幂，KiB/MiB/GiB=2 的幂；FMA=2 FLOP；通信按每 rank **单向发送 payload** 单列，不能混用 send+recv、元数据和往返总量。内存需核对同一时刻存活对象；autograd hook 保存字节不是峰值、更不是 CUDA reserved。
- **RL 深读页**：只实现概率表分解、可用轨迹筛选、BF16 更新可见性、路径抵消与评测口径。未实现完整 RL trainer、Sampler Replay、随机舍入、循环网络、Muon 对照，也不从小张量实验外推遗忘或能力收益。

## 映射、来源与复用

`catalog.json` 是30篇指定文章的一对一索引：26条 `runnable`、4条 `shared`、0条 `reading`，共28条不同 argv。共享的是 `resources --case memory`（显存预算及分布式深读）和 `resources --case budget`（MFU及预算设计），各两篇；共享记录仍有各自真实阅读位置和核对值。覆盖指这些页面的**核心可验证机制**，不意味着整篇讲义或论文所有实现均已补全。

标题和机制逐页核对公开 [知识主站](https://daiwk.github.io/collections/learning/llm-interview/index.html) 与 [master 源目录](https://github.com/daiwk/collections/tree/master/learning/llm-interview)，本次核对源 revision 为 `b58da553d69289b293397d508300c2f636d96c68`；具体原文路径保存在每条 `source`。本目录不复制讲义长文、不再做页面。

只读复用 `interview.systems.training.lab.Config/estimate/gpipe`：前二者给出原有 ZeRO 账本，后者作 GPipe 基线；新增真实 dtype/生命周期核对、1F1B、数值梯度和反例。**整合时若移除旧目录，须保留或迁移这些依赖并更新导入**，不能只删旧文件。其余实现独立，不依赖其他 worker 的新目录初始化。

## 实际验证记录

逐条命令和测试结果见同目录 `verification.json`；该文件由上述验证命令生成。本次30条命令通过、0失败、0未执行；32项unittest通过，其中一个测试含6种真实双进程Gloo实验。验证环境 Python 3.12.4、PyTorch 2.9.1，强制 `CUDA_VISIBLE_DEVICES=''`、OMP/MKL 线程1，未用GPU。上游基线为 `b6990c7`（包含已合并源码高亮并移除 ZIP），仅在独立工作分支本地提交，不修改页面或发布配置。
