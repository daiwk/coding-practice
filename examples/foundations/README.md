# 基础、模型结构与预训练：小输入核对

从仓库根运行，Python 3.12 + 已安装的 CPU PyTorch 即可；不下载权重或数据。
入口打印 JSON，并在内部断言数值/梯度。`catalog.json` 的 35 条记录对应派发清单，
标题核对自[知识主站](https://daiwk.github.io/collections/learning/llm-interview/index.html)及
[master:learning/llm-interview](https://github.com/daiwk/collections/tree/master/learning/llm-interview)。
讲解留在主站，这里只放可运行计算与误写反例。基线为最新 `origin/main=b6990c7`，
包含源码高亮修复，且 ZIP 已删除；本组不改站点、旧模块或目录外文件。

## 运行与核对

命令前缀都是 `python -m examples.foundations.`；例如：

```sh
python -m examples.foundations.basics --case vectors
python -m examples.foundations.attention --case backward
python -m examples.foundations.pretraining --case accumulation
python -m examples.foundations.optimizers --case muon
```

下表 `模块 --case 参数` 接在此前缀后即为完整命令；每篇的精确参数见 catalog 的 argv。

| 模块 | `--case` | 核对值或差异 |
|---|---|---|
| basics | vectors / embedding | `[2,3]→[8,3]`；余弦 `[.707107,0]`，重复 ID 梯度相加 |
| basics | softmax / next-token | `[.665241,.244728,.090031]`；贪心路径 `.30` 小于最佳 `.36` |
| basics | cross-entropy | NLL=`ln4`、PPL=`4`、梯度 `[.5,-.75,.25]`；加权 loss=`1.9` |
| basics | gradient / backprop | `w=.6,loss=5.76`；`dw=32,dv=24`，不清梯度第二次 `dw=64` |
| basics | training / context | 推理不改权重、SGD 改权重；窗口余额 `692`，超预算 `-308` |
| basics | cost / evaluation / abstention | 每成功 `.04` 元 vs `.033333` 元；P/R=`.75/.5`；拒答后覆盖 `.8→.5`，准确率 `.9→.96` |
| tokenizer | bpe | `l+o→lo,lo+w→low`，加权 token 数 `25→11` |
| attention | causal / masked | 均匀因果读取 `[2,3,14/3]`；空行概率/梯度均 0 |
| attention | backward / gqa | 显式反向和 SDPA 误差 `<1e-10`；KV 元素 `160/80/40`，偏移可见键 `[4,5]` |
| attention | rope / long-rope | 范数平方 `5`；PI 压相位，旧频缓存点积 `1.85954` vs 重建 `1.96891` |
| structures | norm / swiglu / mla | RMS `[.848528,1.131371]`；FFN 等参数 `288`；MLA 缓存元素 `12` vs `54`，输出/梯度一致 |
| recurrent | linear / delta | 相同键读出 `[2,4,6]`；衰减后改写得 `10`，错序得 `7`，相似键干扰 `3.5` |
| moe | routing / ep | 丢分支率 `.5`、全丢 token `2`；专家负载 `[4,2,1,1]`，rank `[6,2]`，往返有效载荷 `64B` |
| pretraining | packing / accumulation | 可见键 `[1,2,3,1,2,0]`、标签数 `3`；微批目标数 `[1,3]`，梯度须统一除 `4` |
| pretraining | mixture | 代码期望曝光 `30B/10B=3` 轮；固定种子抽样网页/代码 `7022/2978` |
| pretraining | scaling / data-scaling | `6e21 FLOPs` 最优 `7.905694B/126.491106B`；PPL=`2/4` 但 BPB 都 `1` |
| optimizers | adamw / muon | 三步与 PyTorch 一致；旧动量精确极因子差 `1`，有限 NS 差非线性变化 |
| optimizers | stability / schedule | 先反缩放保留范数 `.5`，错序约 `.00097656`；u=`550` 时 lr=`.00055`，超终点不反弹 |

## 测试与边界

```sh
python -m examples.foundations.verify
python -m unittest examples.foundations.test_operators examples.foundations.test_catalog -v
python -m unittest interview.foundations.test_attention interview.foundations.test_packing -v
```

`verify` 独立进程执行每条非空 argv，逐条输出 PASS/FAIL；单测另覆盖边界、负对照与导入无副作用。
`accumulation` 是稳定性讲义的补充实验，不另造一条文章记录。
复用：`interview.foundations.attention_lab` 的 mask/softmax/attention/rotate/cache；
`packing_lab` 的装箱、隔离模型、loss 与累积梯度；`llm_lab.model` 的 TinyLM/RMSNorm/Block；
`llm_lab.moe.ToyMoE`。旧模块保持只读，先通过其 24 项单测再补新实验。

代码中的 `scope` 与 catalog.note 标出简化：BPE 非真实词表；MLA/Delta 仅核心代数；
线性注意力不是 softmax 等价替换；EP 是单进程元数据模拟，没测网络或 GPU 性能；
scaling、数据重复收益、拒答回放为手设数据。长上下文只验 PI 与缓存，不代表真实长文能力。
不复现讲义中全部研究进展，不实现完整 Muon/YaRN/MLA/GDN 训练器。
提示词页为 **reading**：拼接字符串或算预算不能证明提示有效，缺固定模型与真实任务集，故不冒充可运行验证。

验收实测结果与环境见 `VALIDATION.md`。整合者只需保留上述旧模块导入路径；公共 `examples/` 初始化、
全站索引和旧文件迁移由整合者负责，本目录未擅自处理。
