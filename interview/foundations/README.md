# 基座模型与预训练：把“知道”变成可证伪的实现

[静态交互讲义](index.html) · [练习 A：注意力与状态](ATTENTION.md) · [练习 B：打包与梯度](PACKING.md) · [原库安全恢复/差距盘点](RECOVERY.md) · [返回面试总览](../index.html)

**适用岗位**：基座/预训练算法、后训练的数据与目标函数基础、训练/推理正确性工程。建议会 Python、矩阵乘法、链式法则；不会 RoPE 也可以从白板推导开始。本课不是公司真题汇编，不虚构题源，不给 tiny CPU 结果附会硬件性能。

## 先做什么，不重复做什么

原库已有很好的 [注意力输出/梯度对拍](../../llm_lab/attention.py)、[带 GQA/RoPE/cache 的小模型](../../llm_lab/model.py)、[训练循环](../../llm_lab/train.py) 和 [8 项算法检查](../../llm_lab/checks.py)。先读这些，再做本课的“组合边界”：**全屏蔽行 + GQA + cache**，以及 **文档隔离 + next-token 边界 + 非均匀 token 归一化**。分布式和内核性能测量交给 systems，RL/偏好/工具调用交给相应方向。

| 练习 | 白板问题与目标 | 时间建议（非实测耗时） | 交付证据 |
|---|---|---|---|
| A · 中阶→进阶 | softmax 为什么会 NaN？缓存长度 C 时 mask 怎么画？ | 60–90 分钟 | 稳定实现、QKV 梯度对拍、错误 offset 反例、紧凑状态形状 |
| B · 进阶 | EOS 能隔离样本吗？微批平均为何改变训练目标？ | 75–120 分钟 | packed/逐文档 logits、NLL 和参数梯度等价；两种泄漏反例 |

## 环境与真实可运行命令

从**仓库根目录**执行，Python ≥3.10，PyTorch ≥2.5,<3。使用已安装的可信 PyTorch；无需执行归档安装脚本。无模型下载、付费 API、网络服务或 GPU；所有矩阵很小，脚本显式创建 CPU 张量。下面的 CUDA 环境变量只是进一步禁止误用 GPU。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest discover \
  -s interview/foundations -p 'test_*.py' -v
CUDA_VISIBLE_DEVICES='' python -m interview.foundations.attention_lab
CUDA_VISIBLE_DEVICES='' python -m interview.foundations.packing_lab

# 先有恢复基线，下面两条才可运行；它们是原库验收，不是本次新增功能
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m llm_lab.attention --device cpu
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m llm_lab.checks

# 可选：复验恢复的原训练入口，仅2步CPU、10,160参数，不保存权重
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m llm_lab.train \
  --device cpu --precision fp32 --steps 2 --batch-size 1 --seq-len 8 \
  --dim 16 --layers 1 --heads 2 --kv-heads 1 --hidden-dim 24 \
  --grad-accum 2 --no-save --output outputs/foundations-original-smoke

# 页面逻辑与示例一致性（需要已有 Node.js；不安装依赖）
node --test interview/foundations/test_demo.cjs
```

若 `import torch` 失败，请按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 在自己的隔离环境准备 CPU 构建；本课不自动安装、不访问机器凭据。无需 editable install，从根目录运行模块即可。

## 示例输入与输出约定

A 固定 seed=17，float64 对拍，Q 为 `[1,4,5,8]`，KV 为 `[1,2,5,8]`。mask `C=3,T=2,S=5` 必须是 `[[1,1,1,1,0],[1,1,1,1,1]]`；缓存形状 `[1,2,5,8]`。`[10000,10001]` 的稳定概率约 `[0.268941,0.731059]`；全屏蔽行约定 `[0,0]`。

B 固定 seed=23，词表16，教学单层模型，输入两篇完整文档 `[[5,6,2],[7,2]]`，`EOS=2,pad=0,block_size=8`：

```text
tokens    = [5, 6,    2, 7,    2,    0,    0,    0]
labels    = [6, 2, -100, 2, -100, -100, -100, -100]
positions = [0, 1,    2, 0,    1,    0,    0,    0]
有效目标数 = 3     # 不等于输入真实 token 数5
```

labels 已与当前 logit 对齐，**不要再 shift**。NLL 使用自然对数，单位为 `nat / valid target token`，不是百分比。exact 数值会随框架构建有末位差异，测试用明确容差，不用文档数字当硬编码金标准。

## 代码地图与练习方式

- `attention_lab.py`：稳定 softmax、显式 bool mask、GQA 展开参考、相邻通道 RoPE、紧凑 cache；`backend="sdpa"` 是独立框架参考。
- `packing_lab.py`：顺序整文档装箱、不切文档、块对角因果可见性、已对齐标签、损失总和/有效计数、累积梯度；超长文档明确报错。
- `test_attention.py` / `test_packing.py`：24 项自动检查，含负对照，不是只断言“有限数”。
- `test_site.py`：3 项静态入口验收，检查移动端 meta、本地资源、相对链接、锚点和控件；父级 `../index.html` 按任务约定留给整合者。
- `demo.js`：浏览器/Node 共用纯函数；`page.js`：只处理交互；`test_demo.cjs`：不依赖浏览器的数值/边界测试。
- `index.html` / `style.css`：本地静态讲义；可双击，也兼容 GitHub Pages `/coding-practice/interview/foundations/`，不依赖字体/CDN/服务端。

练习时先合上参考实现，按讲义写最小函数并跑同一组断言；再只注入一种错误，保留失败样例和定位过程。推荐先预测错误会表现为 NaN、可见键数错误，还是梯度尺度改变，而不是只看最终 loss。

## 实跑记录

本工作区实际使用 Python **3.12.4**、PyTorch **2.9.1**，新练习全部 CPU、固定种子、无下载。**27/27 unittest 通过（24项数值 + 3项静态入口）**；A 的 SDPA 最大绝对误差 `2.22e-16`，chunk/full 误差 `0`；B 的 packed/逐文档 NLL 总和差 `8.88e-16`，示例 mean NLL `2.5426173265 nat/目标 token`，错误微批平均与正确梯度的 L2 差约 `0.894695`。这些是正确性证据，不是吞吐、精度或模型能力结论。

Node.js **24.24.0** 的前端纯函数测试 **6/6 通过**，`page.js` 语法检查通过；原库 `llm_lab.checks` **8/8 通过**，`llm_lab.attention --device cpu` 的输出、QKV梯度、未来屏蔽、RoPE及两种后端 cache 对拍通过。当前环境无浏览器/Playwright，**未做真实浏览器端到端或视觉截图验收**；前端证据限于纯函数与静态结构检查，不将其描述为浏览器通过。

恢复的 `llm_lab.train` 也按上述 tiny 配置实际完成2步 CPU 单进程训练、固定验证与 JSON 输出（10,160参数、FP32、不保存权重，实跑输出放在仓库外临时目录）；仅确认原训练入口可用，不报告该样例的性能结论。

未测 GPU、混合精度训练、并行收敛、真实 tokenizer、语料质量、长上下文外推或生产框架兼容性；CPU FP16 极值测试只验证手写路径上转精度的有限性。

## 两分钟复述与自评

1. “我的注意力接口把 True 定义为可见，全屏蔽行输出/导数为0。先升精度做 QK，再减行最大值，不能对 NaN 事后掩盖。”
2. “cache 中 K 已旋转、V 未旋转，状态保留 Hkv 头；下次 Q/K 的位置从 C 开始，query i 能看 key j 当且仅当 j≤C+i。”
3. “packing 同时决定输入上下文和监督目标。EOS 是 token，不是边界屏障；文档末尾不能监督下一文档首 token，label mask 也不能代替 attention mask。”
4. “优化目标是整个更新窗口的有效 token 均值；先加 loss sum 与 token count，再归一化。零有效目标跳过优化器步，所有微批累积完才裁剪。”

每项0–2分：0=只背术语，1=能画形状/公式，2=能写反例并用梯度断言解释。**6分**说明可讲清主线，**8分**仍须回答各练习的生产边界追问；分数是自评工具，不是招聘通过线。

## 一手依据与阅读体验来源

- [Attention Is All You Need，§3.2.1](https://arxiv.org/abs/1706.03762)：缩放点积注意力。
- [RoFormer / RoPE](https://arxiv.org/abs/2104.09864)：旋转与相对位置内积；本课仅原生 RoPE，不声称长上下文外推效果。
- [GQA](https://arxiv.org/abs/2305.13245)：查询分组与共享 KV；不把参考版 repeat 当优化内核。
- [PyTorch SDPA 官方接口](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)：bool mask 的 True=参与、非方形 causal 左上对齐、dropout 约定。
- [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)：ignore_index 与 reduction；[clip_grad_norm_](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)：返回裁剪前总范数。
- [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html#gradient-clipping)：先 unscale 再 clip 的更新顺序。
- 阅读体验参考 [Auto Research](https://daiwk.github.io/auto-research/) 的主题→证据层次和 [Mock Interview](https://daiwk.github.io/mock-interview/) 的岗位→练习→反馈路径，仅只读参考，未复制其代码或内容。
