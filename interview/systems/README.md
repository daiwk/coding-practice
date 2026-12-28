# 训练与推理系统：把“能背公式”变成“能实现、能定位”

[面试材料总入口](../index.html) · [静态交互站](index.html) · [训练实战](training/README.md) · [推理实战](inference/README.md)

面向基座/后训练工程与 NVIDIA 类训练、推理岗位的**原创工程练习，不声称为任何公司的真题**。每组约 60–90 分钟，可先白板再编码。只需 Python 3.10+ 标准库；不下载模型、不调用 API、不运行 GPU。

## 两条练习线

| 练习 | 起点 → 必须交出的证据 | 难度 |
|---|---|---|
| [训练：16 卡却 OOM，microbatch 越多越慢？](training/README.md) | DP/TP/PP、ZeRO 状态账本 → 逐 microbatch 通信口径 → GPipe 调度与独立 tick 模拟对拍 | 中高 → 高 |
| [推理：KV 装得下，为何 TPOT 仍高？](inference/README.md) | 分页分配/回收 → GQA 在线分块 softmax 与 dense 对拍 → roofline、TTFT/TPOT 诊断 | 中高 → 高 |

```bash
# 在仓库根目录；所有断言都在 CPU 上，预计数秒内完成。
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s interview/systems -p 'test_*.py' -v
python interview/systems/training/lab.py
python interview/systems/inference/lab.py
# 可选 Node 18+：运行网页公式、页表、分块 softmax 的自动测试。
node interview/systems/assets/test_labs.cjs
# Python ↔ JavaScript 跨语言口径、静态相对链接及锚点验证（Node 可选）。
PYTHONDONTWRITEBYTECODE=1 python interview/systems/verify.py
```

浏览器直接打开 `index.html` 即可交互，无需服务器。没有 `fetch`、外部字体、CDN 或后端。所有站内链接使用相对路径，适配 GitHub Pages `/coding-practice/` 前缀。若希望 HTTP 预览，可在仓库根目录运行 `python -m http.server 8000`，再打开 `/interview/systems/`；这不是性能服务。

## 原库盘点与新增边界

盘点基于本工作区 `coding-practice-portable.zip` 的源码与文字，**未把原库历史跑分当作本次验证**。原仓库由整合者恢复，此处不复制、更不修改它。

| 原有资源（恢复后可用） | 已有价值与难度 | 真实缺口 → 此处增量 |
|---|---|---|
| [`llm_lab/memory.py`](../../llm_lab/memory.py) | 入门：BF16/Adam 的 16 B/参数、ZeRO1/2/3、GQA KV 容量，已说明不含激活与临时参数 | 不再重复单一容量脚本；补 DP×TP×PP、一致的 microbatch 通信与 gather buffer 预算 |
| [`llm_lab/distributed.py`](../../llm_lab/distributed.py)、[`llm_lab/train.py`](../../llm_lab/train.py) | 中阶：DDP/Gloo、CUDA FSDP、训练与 checkpoint 链路 | 保留为真实框架上手入口；补 CPU 上可验的成本账本和流水调度，不伪造多卡训练 |
| [`llm_lab/collectives.py`](../../llm_lab/collectives.py) | 中高：NCCL、ring-equivalent bus bandwidth、TP FFN 前向对拍；需 CUDA | 不重做 TP FFN；补分步 send-byte 口径与 GPipe 的独立参考调度，可在无卡面试机运行 |
| [`llm_lab/attention.py`](../../llm_lab/attention.py) | 中高：manual/SDPA 输出与梯度、RoPE、非方形缓存掩码、同步计时 | 原内容较好，梯度/RoPE 直接复用；这里补**页表寻址 + 跨块 softmax 状态合并**，只验前向 |
| [`llm_lab/serving.py`](../../llm_lab/serving.py) | 中阶：完整前缀/cache greedy 等价、TTFT 和 decode 时间；固定 batch | 已有生成语义对照；缺分页、GQA 页内/页间数值验证和资源上界定位。本新增不是生产引擎 |
| [`chapters/b05_distributed/README.md`](../../chapters/b05_distributed/README.md)、[`chapters/b07_inference/README.md`](../../chapters/b07_inference/README.md)、[`chapters/a05_serving_cost/README.md`](../../chapters/a05_serving_cost/README.md) | 提供方向、命令和空白笔记模板，无逐题解答/评分表 | 新增从白板题、实现、错例到自评的完整闭环 |
| [`docs/experiments.md`](../../docs/experiments.md)、[`docs/verification.md`](../../docs/verification.md) | 明确真实服务/连续批处理/分页 KV 尚未执行；tiny cache 可能反而慢 | 尊重该限制；新增**小规模数学与状态正确性**证据，不把 CPU Python 速度映射到 GPU |

## 归档审计记录

- 根 README 仅 `# coding-practice`；ZIP 内 README 有原实验路线与机器历史，均已先读再选题。
- 原归档 95,874 B，64 个条目，总解压 172,612 B；检查 CRC（`zipfile.read`）、绝对路径、`..`、Windows 驱动/反斜杠路径、符号链接、重复路径和压缩比例，没有异常。
- 没有 `.git`、密钥/`.env`、虚拟环境、模型、缓存或机器输出需要排除；不执行包内安装或启动脚本。包内机器描述只作为历史文字，不视为本机事实。
- 只提取至权限 `0700` 的私有 `/tmp/llm-systems-reference-*` 阅读，原 ZIP 保留不变；Git 改动范围仅本目录。
- SHA-256：`d73db52a3bb0bb1379a94a8de1b1ebb8acbe6f8a17423ad9af2a4962b1099140`。

## 讲述顺序与证据等级

1. **先锁口径**：字节与元素、per-rank 与 aggregate、per-microbatch 与 per-step、理想带宽与观测延迟。
2. **再给正确性**：固定 seed、oracle 对拍、边界断言；出现性能异常前先排除语义错。
3. **再估上界**：容量不是峰值、下界不是预测、吞吐不是尾延迟。
4. **最后谈生产**：哪些假设失效、需要什么 profiler 证据、如何单变量试验。

CPU 浮点算子使用 Python `float`（通常 IEEE 754 binary64），**BF16 仅用于容量模型**；没有 BF16/CUDA kernel、反向实现或 GPU 性能结论。网页演示也只是同口径教学计算。阅读体验借鉴[专题导航与证据分层](https://daiwk.github.io/auto-research/)及[岗位练习与自测](https://daiwk.github.io/mock-interview/)，不复制其内容、样式资源或个人数据。

实际执行证据及限制见 [VALIDATION.md](VALIDATION.md)。
