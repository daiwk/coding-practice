# 模型案例与解码：运行后核对什么

从仓库根运行；Python 3.12 标准库或现有 CPU PyTorch 即可，无权重下载、GPU、服务密钥或外部数据。数值实验用小输入、局部固定种子，导入不训练、不打印、不改随机状态。所有案例仅实现下表机制，**没有完整复现任何命名模型**。

[知识主站](https://daiwk.github.io/collections/learning/llm-interview/index.html)负责讲义；[`catalog.json`](catalog.json)逐条保存19篇原文路径、自然标题、函数阅读位置、命令、预期值及简化边界。以下每行均已实际运行通过。

| 讲义案例 / 机制 | 从根运行 | 核对值或反例 |
|---|---|---|
| Temperature / Top-k / Top-p | `python -m examples.models.decoding --case sampling` | `[.625,.375,0,0]`；k=2后p=.6只剩首项 |
| Trie约束束搜索 | `python -m examples.models.decoding --case beam` | 原概率A1=.36胜出，局部归一化B1=.4胜出 |
| Best-of-N | `python -m examples.models.decoding --case best-of-n` | 完美验证器.8704，盲验证器.4，共享难度oracle .4992 |
| V2 / 潜缓存与专家路由 | `python -m examples.models.attention --case mla` | 内容投影吸收误差<1e-12；6条路由；1152 B/token/层 |
| V3 / MTP标签与损失 | `python -m examples.models.training --case mtp` | 标签对7/6/5，真实CE总损失1.35；拆文档后6/4/2 |
| R1 / 组内奖励差异 | `python -m examples.models.training --case rewards` | 混合组.875；全对/全错优势0；严格文本会拒绝04 |
| V3.2 / 先索引再读取 | `python -m examples.models.attention --case sparse` | 未来高分不入选；索引选错输出1→0；含索引成本3686.4 |
| V4 / 两类压缩层账 | `python -m examples.models.resources --case v4` | 320 MiB；T=17时槽数向上取整 |
| V4.1 / 全局缓存口径 | `python -m examples.models.resources --case v41` | 890000000 B≈.829 GiB，仅全局KV项 |
| Qwen3 / 预算与停止原因 | `python -m examples.models.workflows --case budget` | 假设曲线.61606、10秒；length与end不同 |
| Qwen3-Next / 固定+增长状态 | `python -m examples.models.resources --case qwen3-next` | 长度4096→8192，152→280 MiB，固定部分24 MiB |
| Qwen3-VL / 时间覆盖 | `python -m examples.models.workflows --case video` | 20帧、5120视觉token；短事件可漏采 |
| Qwen3.5-Omni / 播放缓冲 | `python -m examples.models.workflows --case audio` | 供给比.8终将欠载；供给均衡时欠载0 |
| Kimi K2.5 / 依赖与工期 | `python -m examples.models.workflows --case swarm` | 串行29秒、并行15秒，总工作量仍29秒 |
| DAPO / token分母 | `python -m examples.models.training --case dapo` | 回答均值2、token均值2.5；梯度1/8、1/24对统一1/16 |
| Mamba-2 / 状态与分块 | `python -m examples.models.state` | .8⁴=.4096；长度7块长3，尾块1，三种计算一致 |
| Gemma 3 / 窗口回收 | `python -m examples.models.attention --case window` | 环形缓存地址不变、末位置6/7/8；教学缓存13对48 MiB |
| LLaDA / 掩码还原循环 | `python -m examples.models.diffusion` | 余9/6/3/0，共48位置次；先确认1/3/5，prompt不被改写 |
| Llama 3 / 固定token预算 | `python -m examples.models.resources --case llama3` | 序列数1024→128，单层完整注意力前向FLOPs恰好×8 |

## 验证与复用

```bash
python -m examples.models.verify
python -m unittest examples.models.test_mechanisms -v
```

2026-12-28在本工作区实际结果：**19条非空argv通过，失败0、未验证0；29项测试通过**。验证器逐条开子进程、检查实际文件与focus并输出JSON报告；入口自身有可区分的断言，测试另覆盖阈值、零质量合法分支、剪枝损失、相关错误、文档越界、padding梯度、a=0/1、非零初态、尾块、非整除还原、音频抖动及任务图环等边界/反例。PyTorch 2.9.1，所有张量均在CPU。

- 目录记录：16条`runnable`、3条`shared`、0条`reading`。3条shared（V4、V4.1、Qwen3-Next）共用`cache_breakdown`一份实现，分别测压缩取整、全局跨层复用口径、固定状态与线性KV；不是三份模型实现。
- 只读复用：`llm_lab.model.manual_attention`作内容/窗口参考，`llm_lab.moe.ToyMoE`作V2真实专家派发，`llm_lab.posttrain.group_advantages`作R1组内标准化；不复制通用算法，不修改旧文件。
- 边界：束搜索拒绝裸编码终止歧义，变长编码显式加入EOS并计入模型概率；MLA无解耦位置路径；DSA索引分数手工给定；MTP用独立头隔离监督；状态例子不是完整SSD；LLaDA预测器仅产生交替0/1；语音/视频/Swarm仅模拟讲义系统机制。V4/V4.1/Next与Llama的资源数不是GPU实测，所有质量曲线不是官方评测。完整模型、数据训练、GPU内核、语言/视觉/音频质量均未验证，不计为覆盖。

## 原文核对与整合边界

19条路径按公开站点及[`master:learning/llm-interview`](https://github.com/daiwk/collections/tree/master/learning/llm-interview)逐篇核对，核对时master为`b58da553d69289b293397d508300c2f636d96c68`；本地基线为最新origin/main `b6990c7`，含已上线源码高亮及ZIP删除。未复制讲义长文或执行外部内容。

较新/容易误读的机制另核对原始资料：[V3.2](https://arxiv.org/abs/2512.02556)、[V4](https://arxiv.org/abs/2606.19348)、[V4.1](https://arxiv.org/abs/2609.19969)（890 B/token为全局常驻HBM项）、[Qwen3-VL](https://arxiv.org/abs/2511.21631)、[Qwen3.5-Omni](https://arxiv.org/abs/2604.15804)、[Kimi K2.5](https://arxiv.org/abs/2602.02276)、[DAPO](https://arxiv.org/abs/2503.14476)、[LLaDA](https://arxiv.org/abs/2502.09992)；[Next官方配置](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/configuration_qwen3_next.py)默认每4层1个full attention，核实3:1比例。

仅新增`examples/models/`，不建全站页面、不改根文件、不搬迁旧目录。`examples/`可作为Python命名空间包运行，公共`examples/__init__.py`及全站索引留给整合者。原`.gitignore`的`models/`会连本目录一起忽略：本组按明确文件类型force-add，不改忽略规则；整合时应检查这一点，避免漏掉后续新文件或误加`__pycache__`。
