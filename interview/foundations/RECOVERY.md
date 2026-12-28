# 原工程安全恢复与缺口盘点

## 归档与恢复决策

- 来源：当前分支已跟踪的 `coding-practice-portable.zip`，95,874 字节；未改写、未重复提交 ZIP。
- SHA-256：`d73db52a3bb0bb1379a94a8de1b1ebb8acbe6f8a17423ad9af2a4962b1099140`。
- 64 个文件，展开共 172,612 字节，最大文件 12,676 字节；单层 `coding-practice/` 包装已移除，源码直接位于仓库根目录。
- 逐项检查绝对路径、`..`、反斜线/盘符、符号链接、大小写重复、加密成员、单文件与总量上限、Git/缓存/环境/密钥文件名；均无命中。先解到仓库之外的 0700 私有目录，未运行安装或启动脚本。
- 对 `PACKAGE_MANIFEST.json` 中 63 个原文件逐一校验大小及 SHA-256，通过；清单本身是第 64 个文件。此清单描述**归档原件**，不是后续脱敏副本的摘要，不能用来声称当前树全部逐字一致。
- 仓库原有 `README.md` 完全保留；归档 README 以 `README.portable.md` 提供脱敏副本。原有 `.gitignore` 保留其规则并补充缓存/模型忽略；归档原件为 `.gitignore.portable`。除这两项重名外无覆盖冲突。
- 4 份文档含源机器绝对路径。README、`docs/experiments.md`、`docs/portability.md` 仅做路径/环境说明脱敏；`docs/verification.md` 的整份机器环境与历史跑分记录隔离，只发布说明页。未把历史 A800 结果当本轮结果。原文留在私有审阅目录及原 ZIP，不展示其路径细节。
- 未检出凭据、邮箱或额外版权声明；教学数据自述为自编，但这不是权属证明。归档无 LICENSE，恢复是用户提供材料的本地工作副本，不补造开源许可，正式对外分发前由维护者确认权属。既有 ZIP 按要求保留，仍含历史机器文档，不应当作已脱敏发布资产。

## 原工程地图与应复用的部分

| 路径 | 内容与难度 | 本方向如何复用 |
|---|---|---|
| `llm_lab/model.py` | 可读的 Pre-RMSNorm、RoPE、GQA、SwiGLU、KV cache 小模型；中阶 | 不另造完整 Transformer；新课把它作为跨实现集成验收 |
| `llm_lab/attention.py` | 手写/SDPA 前向与 QKV 梯度对拍、未来 V 不影响过去、RoPE 范数/相对位置、分块 cache；中阶 | 已经很好，不再重复作为新课主要卖点 |
| `llm_lab/train.py` | 合成循环 token/连续字节流、固定长度训练、均匀 token 梯度累积；入门至中阶 | 复用模型思路；补文档级 packing 和非均匀有效标签计数 |
| `llm_lab/checks.py` | 8 项 unittest，含 cache offset、SFT 掩码、LoRA、非等长副本归一化等 | 保留并复跑；新课侧重真实 logit/梯度，而不只标量算式 |
| `chapters/b01_attention` 至 `b07_inference` | 阅读链接、运行命令、验收要求和空白学习记录 | 是导航/作业，不是完整本地推导与参考答案 |
| `docs/`、`configs/`、`data/` | 路线、操作手册、依赖/小规模配置、SFT/检索教学数据 | 保留链接；新练习使用自行构造的小 token 样本，无下载 |

## 真实缺口与本次增量

1. **注意力契约不是再写一次 MHA**：原手写 softmax 对全屏蔽行会产生 NaN，未声明全屏蔽行语义；未覆盖 padding + GQA + 分块 cache 的组合。新增练习 A 手写稳定 softmax、零行/零梯度约定、布尔 mask 语义、RoPE offset、紧凑 cache，并对 SDPA/原 TinyLM 做独立对拍和故障注入。
2. **预训练边界不等于一句 EOS**：原 `Batches` 使用字节区间切分和定长采样，没有文档级 packing、跨样本可见性及跨边界标签的联合检查。新增练习 B 用块对角因果 mask + 重置位置 + 正确 next-token 标签，和逐文档参考对照；进一步展示不等有效 token 的梯度累积尺度偏差、全忽略标签与裁剪时机。

## 岗位差距与整合点

- 基座/预训练岗：本次补齐边界、数值与目标函数的可验证白板题；真实语料去重、许可证治理、tokenizer、数据配比与 scaling-law 实验仍需独立数据工程项目，不能从 tiny loss 推断语言能力。
- 后训练岗：复用现有 `posttrain.py`，本课 loss mask/有效 token 归一化可作为 SFT 前置；偏好学习与 RL 的专项交给并行方向，不重复。
- Agent 岗：基础 next-token/上下文隔离可作前置；原控制器是确定性教学示例，缺真实工具协议、注入防护与端到端评测，交给 Agent 方向。
- NVIDIA 类训练/推理岗：本课只承诺 CPU 正确性与复杂度分析，不给硬件性能结论；内核、并行、通信和性能测量交给 systems 方向。
- 整合者可 cherry-pick **恢复基线提交**后再 cherry-pick **foundations 内容提交**；入口为 `interview/foundations/index.html`，返回 `../index.html`。根 README 保持原样，由整合者统一导航。

## 本次验证

最终 CPU 命令、版本、通过数与限制记录在 [本方向 README](README.md) 的“实跑记录”。没有运行未知安装脚本，没有模型下载、付费 API 或 GPU 训练，也没有验证归档中的历史跑分。
