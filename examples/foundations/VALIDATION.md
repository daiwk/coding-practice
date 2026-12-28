# 实际验收记录

## 环境与范围

- 工作区：独立的 `lab-foundations` 功能分支检出（公开记录不保留本机绝对路径）。
- 分支：`daiwk/lab-foundations`，起点及 fetch 后 `origin/main` 均为 `b6990c7e99dd51cf30d97582877a84bce02f161b`。
- `b6990c7` 删除 portable ZIP；其祖先 `ed0d750` 合入源码高亮修复。本组未修改这些内容，也没有推送、发布或创建 PR。
- Python `3.12.4`，PyTorch `2.9.1`，所有实验显式使用 CPU 小张量；主路径不依赖 GPU、下载或付费服务。
- 35 个原始路径全部通过公开 `master:learning/llm-interview` 页面核对，标题直接取各页 h1；未执行网页脚本，未复制长段讲义。
- 本地修改仅在 `examples/foundations/`；不新建公共 `examples/__init__.py`，不动根索引与已有实现。

## 已执行结果

| 检查 | 实际结果 |
|---|---|
| `python -m examples.foundations.verify` | 35 条映射：34 条非空 argv 独立进程通过，失败 0，未验证 runnable 0；1 条 reading |
| `python -m examples.foundations.pretraining --case accumulation` | 窗口有效目标 4；正确累积与整批最大梯度差 `1.11e-16`，错误微批均值的 L2 差 `1.3950035688` |
| `python -m examples.foundations.optimizers --case muon` | 含补充极小旧方向 `1e-5`：精确极因子差 `1`，NS5 差 `0.0048487483`，清空时均为 0 |
| `python -m unittest examples.foundations.test_operators examples.foundations.test_catalog -v` | 新增 21 个测试方法通过；其中一个方法逐项执行全部 35 个 case 的断言，不将其虚报成 35 个 unittest 方法 |
| `python -m unittest interview.foundations.test_attention interview.foundations.test_packing -v` | 复用前、扩展后分别运行，原有 24 个测试全部通过 |
| 上述新旧单测合并一次运行 | 45 个测试通过，失败/错误/跳过均 0；耗时约 3.1 秒（不作为性能基准） |
| 导入副作用 | 独立进程导入 8 个实验模块，无 stdout/stderr，不改 torch RNG 或线程数 |
| catalog 契约 | 独立对照 35 路径清单，唯一 id/source、字段、真实 Python 文件/函数、参数数组、reading 空字段均通过 |

catalog 中 `runnable=34`、`shared=0`、`reading=1`，非空命令去重后仍为 34；不把同一命令重复挂页凑篇数。
底层算子实际跨实验复用，和 catalog 的 shared 记录计数不是一回事。

## 复用与新增检验

| 只读复用位置 | 复用内容 | 本组新增的区分性检验 |
|---|---|---|
| `interview/foundations/attention_lab.py` | 稳定 softmax、可见 mask、注意力、RoPE、chunk cache | 可手算 `[2,3,14/3]`；显式反向对拍 SDPA；三种 KV 头数缓存元素；换频后旧缓存反例 |
| `interview/foundations/packing_lab.py` | pack_documents、PackedLM、loss_sum、accumulated_gradients | 6 格装箱的 mask/目标精确值；换前篇不影响后篇；1/3 有效标签微批的窗口分母 |
| `llm_lab/model.py` | TinyLM、RMSNorm、Block 的 gate/up/down | 推理权重不变而训练步变化；F.rms_norm 输出及梯度；等参数 SwiGLU 与输入梯度 |
| `llm_lab/moe.py` | ToyMoE | 替换成可手算线性专家，逐项核对丢分支、路由梯度和全丢 token 数 |

未复制完整 Transformer 或 GDN。MLA 吸收式、ELU+1 核递推、Delta 状态步、BPE、
CPU 派发元数据、AdamW 公式和有限 NS 在本组实现，分别与独立公式、框架算子或数值梯度核对。

## 未覆盖与不能外推的结论

- `foundation-prompt` 为 reading：原文机制是任务/证据/交付接口；纯字符串拼接无法验收提示有效性，缺固定模型与真实任务集时不伪装成实现。
- 其余页面映射的是注明范围的机制实验，不代表整篇讲义的全部研究工作都已复现。
- 未验证 GPU 内核、实际分布式 all-to-all/吞吐、长文理解质量或真实预训练收益；这些不是“通过 CPU 模拟”可以推导出的结果。
- 未实现完整 YaRN、MLA/GDN 模型、Muon 训练器，未重现 Ark/ReBasis、HiSA、DuoMI/EchoMoE、function coordinates 等讲义研究进展；catalog.note 和代码 scope 各自说明简化。
- 数据混合只含等长抽样和精确去重；无近重复发现、真实授权/隐私/质量过滤。教学 scaling 系数与重复数据效率不是实测值。

## 整合注意

保留上述 4 个旧模块的可导入路径；若整合者统一迁移旧模块，需同步调整本目录 import 并重跑两套单测与全部 argv。
公共目录初始化与全站索引由整合者负责；catalog 是 JSON 数组，每篇恰好一条，无 shell 命令串。
