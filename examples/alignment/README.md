# 后训练、评测与搜索推荐

命令从**仓库根**运行，Python 3.12 + 现有 CPU PyTorch；不下载模型、数据，不写 checkpoint。每个入口固定种子 7、小输入并执行断言，模块导入不训练、不打印、不改变随机种子或线程数。

| 从根运行 | 核对值或反例 |
|---|---|
| `python -m examples.alignment.training --case sft` | 回答 token 数 `[2,1]`；NLL 按 token 为 `5/3`，按回答为 `2`；真实 TinyLM 一步 SGD 后下降 |
| `python -m examples.alignment.training --case lora` | 基座 48、增量 28 参数；首步 A 梯度 0、B 非零；合并误差 `<1e-6` |
| `python -m examples.alignment.training --case dpo` | chosen 概率 `.4→.3`，但 loss 从 `ln2` 降到 `.367725` |
| `python -m examples.alignment.training --case ppo` | logp 梯度 `[0,-.125,.375,0]`；真终止优势 `.4`，采集截断 `.9`；采样期望 `.1` 校正到 `.3` |
| `python -m examples.alignment.training --case grpo` | 常奖励组优势 0；回答平均 loss `0`，token 平均约 `.5`；KL 仍可能有梯度 |
| `python -m examples.alignment.training --case gspo` | 联合比 `.8192`、几何平均 `.951366`；逐词目标 `.875`、序列目标 `.951366` |
| `python -m examples.alignment.training --case reward` | 放行正确率 `100/298`；Best-of-4 选对 `.8092032`，32 次反降到 `.523883` |
| `python -m examples.alignment.training --case distillation` | 教师最大概率 `.843795→.628532`（T=1→2）；同 logits 的 KL 为 0；padding 无梯度 |
| `python -m examples.alignment.training --case on-policy` | 学生第 4 位目标前缀覆盖 `.008`，门控约 `.323`；正向 KL 的 logit 梯度 `-.6` |
| `python -m examples.alignment.evaluation --case retrieval` | RRF 中 C 得 `2/62` 排第一；空查询零命中；同分按 ID；Hit=1 不代表多跳证据齐全 |
| `python -m examples.alignment.evaluation --case evidence` | 450 token 窗口：原顺序用 430 只覆盖 2 类，去重用 420 覆盖 3 类；引用支持率 `.5` |
| `python -m examples.alignment.evaluation --case ranking` | 全局 AUC `5/12→7/12`，请求内仍 `2/3`；用户等权 `.375`、曝光权重 `.5`、配对权重 `.6` |
| `python -m examples.alignment.evaluation --case pass-at-k` | `n=10,c=3,k=2` 得 `8/15`，不等于独立插件近似 `.51` |
| `python -m examples.alignment.evaluation --case judge` | 总选左的裁判：A 左分 1、右分 0、平均 `.5`、换序分歧率 1 |
| `python -m examples.alignment.evaluation --case experiment` | 总体 `.795→.843` 但关键切片退 `.06`，不放行；12:8 不一致对的 p≈`.503445` |
| `python -m examples.alignment.evaluation --case cuped` | 效应 `.6→.36` 元；方差比例 `.64`、SE 比例 `.8`；区间变窄却包含 0 |
| `python -m examples.alignment.evaluation --case multimodal` | 448²、patch14、2×2 合并：1024→256 视觉 token，加 512 文字共 768；实际验证边缘 padding |
| `python -m examples.alignment.recommendation --case contrastive` | 候选 B 梯度：单正例 `+3.044`，屏蔽 `0`，双正例 `-1.956` |
| `python -m examples.alignment.recommendation --case semantic-id` | 同为 4 次前缀扩展，后加宽取 C=`.12`，先加宽取 D=`.288`；生成后才过滤可得空集 |
| `python -m examples.alignment.recommendation --case dual-history` | 换候选后不同事件数 `6→4`；180 历史首层连接 16654、第二层 33124，固定填充另算 |
| `python -m examples.alignment.recommendation --case gram` | 两路 `[A,B,C]`、`[D,C,E]`；6 个名额剩 5 件，C 属于分支 1；召回 `2/3` |
| `python -m examples.alignment.recommendation --case redmall` | `.8` 正例与 `.5` 负权重：同前缀梯度 `+.1`，不同前缀 `-.15`；逐位匹配不是公共前缀 |

## 验证与映射

```sh
python -m unittest examples.alignment.test_alignment -v
python -m examples.alignment.verify_catalog --with-tests
```

`catalog.json` 是 31 篇文章的一对一映射：22 条 `runnable`、9 条 `shared`、0 条 `reading`；对应 22 个不同实验，不将共享映射算成新增实现。共享组：RRF/向量重排、语义 ID/生成式推荐、PPO/策略梯度、切片/在线实验、LoRA/深入 SFT-LoRA、奖励审计/两篇深入奖励讲义、DPO/离线偏好、GRPO/深入推理 RL。验证器会**逐条执行全部 31 个 argv**，不跳过共享项；实际结果见 `validation.json`：31/31 命令通过，失败 0、目录内未验证 0，本组 51/51 测试及只读旧损失 10/10 回归通过。测试覆盖 shift、空监督、冻结梯度、常奖励、支持集缺失、检索并列/空集、分组分母、时间边界、前缀剪枝和小数容差；初轮一个浮点精确相等断言已改为容差比较，切片门槛恰好压线也有针对性测试。

讲义标题和机制核对自 [master:learning/llm-interview](https://github.com/daiwk/collections/tree/master/learning/llm-interview)，主站为[大模型交互学习](https://daiwk.github.io/collections/learning/llm-interview/index.html)；逐篇相对路径见 catalog 的 `source`。2026-12-28 在 `ml-a100` 的独立工作区核对 `origin/main=b6990c7`，其祖先含高亮修复 `ed0d750`；未改旧文件、主分支或发布内容。

## 复用与边界

- 只读复用 `llm_lab.posttrain` 的 completion batch/logp 与 PPO 裁剪，`llm_lab.model` 的 TinyLM/LoRALinear，`interview/post-training/losses.py` 的 SFT/DPO/GRPO，`llm_lab.retrieval` 的 Index/evidence。旧目录含 `-`，通过 `import_module` 访问，不复制实现、不改 `sys.path`；整合重构旧路径时须保留兼容或同步本组导入。
- RQ/束搜索、GRAM、Wayfair、RedMall、APD 与视觉前端只还原代码及 note 明确标出的机制：固定码本/概率/标签或二维小向量，不包含论文整套模型、RQ-VAE 训练、MTP/LambdaRank、线上收益、视觉理解或付费模型裁判。RAG 的蕴含/等价关系由人工输入；理想重排只作候选上界。
- CUPED 区间采用讲义的已知共同方差假设；实验前协变量必须按用户和时间配对，不用于一般 CTR 比率或多次窥视后的择时停止。这里未验证 GPU、大模型训练、统计功效或真实业务增量。
