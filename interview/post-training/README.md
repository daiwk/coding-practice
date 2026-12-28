# 后训练：目标函数不是一个标量那么简单

[返回面试导航](../index.html) · [交互讲义](index.html) · [实现](losses.py) · [自动测试](test_losses.py) · [样例与诊断](examples.py)

目标岗位：基座/后训练/Agent 训练，以及训练系统岗位。这里不宣称公司真题，也不拿玩具奖励当能力提升证据。先白板手推，再 CPU 对拍，最后讨论生产取舍。

## 0. 原库盘点与真实缺口

当前工作区原 README 只有 `# coding-practice`。已核对本分支原 ZIP：95,874 字节、64 项、展开 172,612 字节；无绝对路径、`..`、反斜线路径、符号链接及重复项；排查 `.git`、缓存、密钥和机器配置后无须排除条目。仅解到权限 0700 的私有临时目录阅读，未执行归档安装脚本，未修改 ZIP，也未把原库恢复到根目录。以下相对链接在整合者恢复原库后可用；本目录独立运行不依赖它们。

|原库资源|已有价值（保留，优先复用）|本次新增而非重写的缺口|
|---|---|---|
|[posttrain.py](../../llm_lab/posttrain.py) `completion_batch/completion_logps`|变长 byte token、回答 mask、因果 shift；SFT 按有效 token 平均；DPO 按序列求和，训练前冻结 reference|原实现已有正确主路径；缺空监督拒绝、double 有限差分、padding 不变性及完整数值讲解|
|同文件 `dpo_loss`；[P4](../../chapters/p04_dpo/README.md)|四分数目标、相对 margin 与 chosen 绝对 logp 监控|原章为命令+学习记录模板；缺“均值换目标会反转偏好”、参考梯度隔离和可交互对拍|
|同文件 `DigitPolicy/reinforcement_training`；[P5](../../chapters/p05_grpo/README.md)|一 token contextual bandit；题内总体标准差，固定 old rollout，精确 10 类 KL|不是多 token 语言 RL；缺变长回答两种归一化、逐 token signed clipping 梯度和 sampled KL 边界|
|[checks.py](../../llm_lab/checks.py)|已有 8 项检查，包括 mask、DPO 初始梯度、零方差、PPO 裁剪和 DDP 全局分母|不重复宣称这些没有实现；新增多 token 梯度、空 mask、溢出、detach 和诊断联动|
|[diagnostics.py](../../llm_lab/diagnostics.py)；[P8](../../chapters/p08_rl_diagnostics/README.md)|长度混杂 AUROC、配对区间、BF16 更新算例|缺“奖励升但 OOD 降”的完整证据→排假设→修复验证练习|

难度定位：原库主路径适合入门到中阶；本页 A 为中阶（45–60 分钟），B 为中高阶（60–90 分钟），生产追问为高阶口述，不需要 GPU。README 是完整题面和解答，先折起网页答案或只读每题任务再写自己的实现。

## 1. 真正运行：不装原库，不下模型

依赖 Python 3.10+ 和已安装的 PyTorch（本次 CPU 实跑为 Python 3.12.4 / torch 2.9.1；以 `python --version` 核对本机）。无需 CUDA、付费 API、checkpoint、pytest 或网络。缺 PyTorch 时请按 [官方安装选择器](https://pytorch.org/get-started/locally/) 配置自己的隔离环境，不运行归档安装脚本。

在仓库根执行：

```bash
python -m unittest discover -s interview/post-training -p 'test_*.py' -v
python interview/post-training/examples.py
node interview/post-training/test_demo.js  # 仅网页数值/交互测试需 Node，无第三方依赖
```

也可直接打开 `index.html`（无 fetch、无服务端、无外部字体）。所有站内链接相对定位，适配 `/coding-practice/`。上级 `../index.html` 由整合者提供。Python 使用 CPU double，seed=7、单线程；样例只算损失/梯度，不训练模型。测试输出及已知限制见 [VALIDATION.md](VALIDATION.md)。

## 2. 练习 A / 从因果 SFT 到 DPO：你到底在监督谁？

### 白板题与任务

输入 `logits[B,L,V]` 是模型每个位置的词表分数；`labels[B,L]` 是**未 shift** 的目标，prompt 和 padding 置 `-100`。以 V=4、B=2、L=5、全零 logits 为例：

```text
labels[0] = [-100, -100, 2, 3, -100]  # prompt 两位，回答两位
labels[1] = [-100,    1,-100,-100,-100] # prompt 一位，回答一位
```

1. 不调用模型内部 loss，手写 gather log-softmax，返回每条回答序列 logp 和 token 数。
2. 写 SFT token 平均损失，并写出 `logits[0,1,2]` 的梯度。说明为什么监督的是位置 1 的预测，而非位置 2 的预测。
3. 用 chosen/rejected 及固定 reference 的四个回答序列分数实现 DPO。推导 chosen/rejected 梯度，验证 reference 无梯度。
4. 构造序列求和与均值偏好相反、空 mask、添加 padding、reference 意外参与训练的反例。不要把 `-100` 直接拿去 gather。

### 推导、形状和数值答案

设 `m_bt = 1[labels[b,t+1] != -100]`，`p_bt = log_softmax(logits[b,t])[labels[b,t+1]]`。先把无效 target 替成合法索引再 gather，最后按 mask 置零。

```text
shift logits: [B,L-1,V]；shift labels/mask: [B,L-1]
s_b = Σ_t m_bt p_bt                  # 回答序列 logp，nat/sequence
n_b = Σ_t m_bt
L_SFT = -Σ_b s_b / Σ_b n_b           # nat/token
∂L/∂z_btv = m_bt (softmax(z)_v - 1[v=y]) / Σm
```

全零 logits：每个有效 token 的 logp 为 `-ln4 = -1.3862943611`；序列分数 `[-2.7725887222,-1.3862943611]`，计数 `[2,1]`；SFT=`1.3862943611 nat/token`。`∂L/∂logits[0,1,2]=-0.25`，prompt-only 预测位置和最后一个无下一个 target 的位置梯度均为 0。mask 不是 attention mask：prompt 仍是回答的条件；不能让回答看未来，也不能用 loss mask 替代 causal/padding attention mask。此实现只消费模型 logits，不实现 attention；本题是右 padding 无跨样本 packing。生产 packing 还需隔离样本注意力和重设位置。

对同一个 prompt x 的回答偏好 `(y+,y-)`：

```text
Δπ = log πθ(y+|x) - log πθ(y-|x)      # 每个回答都只在自己的 token 上求和
Δref = log πref(y+|x) - log πref(y-|x)
z = β(Δπ - Δref)
L_DPO = mean softplus(-z)
∂L/∂logπ+ = -β sigmoid(-z)/B
∂L/∂logπ- = +β sigmoid(-z)/B
```

白板来源：KL 正则最优策略满足 `r(x,y)=β log(π*(y|x)/πref(y|x))+β log Z(x)`，代入 Bradley–Terry 偏好概率，同 prompt 的 `log Z(x)` 抵消，得到上述 margin。β 在这里是 DPO 的隐式奖励尺度/正则参数；**不能与 SFT 权重或 RL 的 KL 系数混为一个调参含义**。

取 `c=-2,r=-3,rc=rr=-2.5,β=.2`：z=.2，loss=.5981388694，chosen 梯度=-.09003320054、rejected=+.09003320054。`softplus` 避免手写 `log(sigmoid())` 的溢出。`reference.detach()` 是函数层的隔离；生产仍应 `eval()`、`requires_grad_(False)`、`no_grad()` 并与 optimizer 排除，避免显存浪费、dropout 不一致或误更新。

### 目标如何改变行为：必须解释的反例

* chosen 长 2 token，每 token logp=-1，序列和=-2；rejected 长 1，和=-1.5。reference 差为 0 时，DPO margin 为负；改用均值 chosen=-1 则 margin 为正。**均值不是“数值稳定改写”，而是换了目标。** 实际还要看 reference 差，不等于简单偏爱短回答。
* 两边 policy 分数共同减 10，margin 和 DPO loss 完全不变。真实归一化策略可以把两条回答概率都转移到第三类回答，差值仍增加；不能仅凭 relative pair accuracy 判断 chosen 绝对质量。监控 chosen NLL、生成胜率、长度与第三类行为。
* beta 不是学习率；z 随 beta 变化，梯度同时有线性尺度和 sigmoid 饱和。reference-free / 长度归一化 / label smoothing 属不同变体，本实现是原始 sigmoid DPO，不悄悄混入这些变体。
* `completion_scores` 允许空行返回 `(0,0)` 供检查；SFT 全 batch 空监督抛错，不用分母 `clamp(1)` 掩盖数据问题。DPO 分数接口无法推断回答长度：调用者必须用返回 counts **检查每对两侧 >0、同 prompt、相同 tokenizer/template/truncation 规则**；不能把空回答当 logp=0 的“完美 chosen”。若约定 EOS 为监督 token，空文本可能仍有 EOS，需事先声明。本例不给样例标签隐式补 EOS。

### 参考实现、错误定位和验收

参考 `losses.py: completion_scores/sft_loss/dpo_loss`；自动测试做全量 logits 的 double 有限差分 `gradcheck`，验证 shift、padding 不变性、梯度符号和 reference 隔离。时间 O(BLV)，log-softmax 主要额外存储 O(BLV)，gather 后 O(BL)；真实模型前向/激活开销不计入这个损失核。DPO policy/ref 各看两条序列，可拼 batch、缓存固定 reference 的分数；缓存键必须绑定 checkpoint、模板、tokenizer、截断和 EOS 约定。

**排错顺序：** 打印一条 `(input token, target, mask)` → 人工对齐首个回答 token → 核查 counts 和 EOS → policy=reference 时 loss 是否 ln2 → reference 梯度和权重 checksum → 各长度桶 chosen logp 和 margin。面试追问：DDP 各 rank 有效 token 不等怎么办？答案是全局分子/分母，而不是均值的均值；原库 `checks.py` 已有 world-size 补偿数值例，直接复用。

**一分钟复述：** 条件 prompt 不进 loss，但参与预测；logits 与 target 错一位；SFT token 平均，DPO 回答序列和；reference 冻结；偏好差提升不保证绝对好。

## 3. 练习 B / 多 token GRPO：奖励涨、梯度为零，是坏了吗？

### 白板题与任务

每题采样 G 条回答，Q 个题，右 padding 至 T。`new/old/reference[Q,G,T]` 是**已采样 token** 的条件 logp；mask 同形 bool；奖励 `[Q,G]`。这不是完整词表分布。

1. 在每题组内计算优势，处理同奖励和 G=1。比较中心化与标准化。
2. 写逐 token 的 clipped surrogate，加 sampled KL 正则；比较“每条回答等权”和“每 token 等权”。
3. 画出优势 A 为正/负时 ratio 的梯度平台，说明 clip fraction 高并不等于梯度全部为零。
4. 用下述固定证据诊断，分别提出只改变一个变量的验证实验，不准直接说“换优化器”。

### 明确算法变体与损失

```text
μ_q = mean_g reward_qg
σ_q = sqrt(mean_g (reward_qg-μ_q)^2)  # population std；不是 G-1
A_qg = (reward_qg-μ_q)/(σ_q+1e-6)    # 常量，stop-gradient
r_qgt = exp(new_qgt-old_qgt)          # token ratio，不是整序列概率比
h = min(r*A, clamp(r,1-ε,1+ε)*A)
δ = reference-new
k3 = exp(δ)-δ-1 >= 0
ℓ_qgt = -h + β*k3
L_sequence = mean_qg [Σ_t mask*ℓ / n_qg]
L_token = Σ_qgt mask*ℓ / Σ_qgt mask
```

本实现是**GRPO 风格的 outcome advantage + token ratio clipped surrogate**，默认按回答 token 均值再平均回答，显式 KL loss；不声称复现任何完整训练框架。PPO 一般带 value baseline/GAE 和 value loss；本例没有 critic，也没实现时序 credit assignment。原库一 token 实验的精确 categorical KL 不等于此处 sampled k3。GSPO 的序列级 importance ratio、DAPO 的非对称 clip/动态采样与 token 归一化、Dr.GRPO 的固定长度分母，不能仅把名字贴在同一函数上。这里只做 sequence/token 两个明确 reduction 的消融。

`k3` 的数值在 token 由**当前 policy** 采样、同一状态完整分布等条件下，其期望等于 forward KL `KL(πθ||πref)`；实际固定 old rollout 后多轮更新，样本分布是 old，且状态也来自 old，直接平均不是精确当前 policy KL；autograd 仅穿过 logp，也不是包含采样分布导数的精确 KL 梯度。这里把它作为显式定义的 surrogate penalty，绝不把非负样本值当成无偏梯度证明。若只有一个采样动作，不能算精确全词表 KL；可在小词表用 `Σp_new(logp_new-logp_ref)` 作独立审计。old 用于约束本次更新距离，reference 用于约束长期偏离起点；两者不能交换。

正优势的 surrogate 在 r>1+ε 平台；负优势在 r<1-ε 平台。反方向仍给惩罚梯度。`clip_fraction` 只计 `|r-1|>ε`，不判断 A 符号，更不包含 KL 梯度。**裁剪不是把 policy 或 KL 本身硬限制在 ε 内。**

### 数值对拍：变长让归一化改变每个回答的话语权

用 Q=1,G=2，new=old，A=`[1,-1]`（这是直接指定的优势对拍），两回答长度 `[3,1]`，β=0：

* sequence loss = `(-1+1)/2=0`；每个长回答 token 的 PG 梯度为 `-1/6`，短回答为 `+1/2`。
* token loss = `(-3+1)/4=-0.5`；各有效 token 梯度为 `[-1/4,+1/4]`，长回答总梯度权重更大。

所以“只是 mask.mean”不是无害的代码风格差异。标准差缩放也会改变每题权重：reward=[0,1] 和 [0,100] 标准化后近似相同；只中心化时后者影响更大。G=1 或同奖励组 A=0，不是数值故障，但没有 outcome PG 对比信号；若 policy 与 reference 不同，KL 仍然可以更新。空回答与“同奖励”不同：实现拒绝任何全空回答，要求上游按同 prompt 重采样或明确过滤规则；不要把 0/0 替成 0 后静默稀释有效组。

### 训练异常实战：给日志，不给结论

固定样本在 `examples.py`，Q=2,G=2,T=2；rewards=`[[1,0],[1,1]]`，两题回答长度都为 `[2,1]`，old=reference=-2，ratio 第一题 `[1.5,0.5]`、第二题 `[1,1]`，ε=.2：

```text
advantages ≈ [[0.999998,-0.999998],[0,0]]
valid_tokens = 6
clip_fraction = 0.5
PG loss = -0.0999998000004
max |PG gradient| = 0
sampled_k3 token mean = 0.0751860614983
β=.04 后 max |gradient| = 0.01
```

**现象：** 负 loss 看起来正常，但 PG 不再学。先分组查标准差：第二题无对比信号；第一题优势正常，但两个动作方向都进入平台。验证一：保持 rollout 不变，把 new=old，PG 梯度应恢复；验证二：β=0 与 .04 对照，将 PG 和 KL 梯度分别记录，不能把 KL 的非零梯度叫作“奖励学习成功”。修复候选：减少每批更新轮数/学习率、检查 stale rollout 的版本差；对同奖励组先查奖励解析是否全错/全对、奖励粒度与题难度，再考虑增加 G 或按组重采样（会改题分布，必须披露）。不是简单调大 eps 或除以极小 std。

第二段证据是奖励偏差审计（**合成精确期望，不是训练后的真实测量**）：

|行为|代理奖励（无量纲）|ID 真值正确率|OOD 真值正确率|回答长度 token|
|---|---:|---:|---:|---:|
|简洁且能泛化|0.4|1|1|2|
|冗长模板（OOD 失效）|1|1|0|8|

令模板行为的策略概率从 .2 变 .8，代理奖励 `.52→.88`，ID 正确率 `1→1`，OOD 正确率 `.8→.2`，期望长度 `3.2→6.8 token`。这些数字用两行为混合直接算出，代码 `reward_audit()` 自动核对。它证明“训练奖励与真实效用可以背离”，**不证明真实模型已经发生长度投机**。

**完整排错流程：**

1. 先锁定 checkpoint、题目版本、采样温度/预算、reward parser 和长度桶；保留相同 prompt 的 paired before/after 输出。
2. 若代理奖励涨而独立正确性不涨，做长度匹配/格式剥离后复评；拆分解析失败、模板奖励、真实正确。先假设评测泄漏或解析捷径，不先庆祝策略能力。
3. OOD 按难度、语言、来源与时间分层，按 prompt 划分去重；不能把同 prompt 的不同 completion 随机拆进训练/测试。独立 verifier/人工审查，固定 ID 与 OOD 采样预算和失败/超时记分；报告 paired 差异与区间，原库 `diagnostics.py:evaluation` 的配对 bootstrap 可复用。
4. 单变量消融：去长度相关奖励项、改 verifier、固定回答预算、β 扫描，记录正确率/长度/KL/空输出/拒答率和置信区间。修 reward 后必须重新评估，不能在 OOD 集反复选超参；保留最终未触碰测试集。
5. 发布前看每类能力退化、拒答与安全回归；Agent 额外统计工具成功率和环境/执行器版本。高奖励但 OOD 掉时应暂停晋级，不用平均 reward 掩盖。

复杂度：给定采样 logp 后 O(QGT) 时间/内存，优势归一化 O(QG)；模型前向与采样另算。masked padding 在 `exp` 前归零，避免无效位置极值污染梯度；有效值导致指数溢出时抛错，回查策略版本与精度，不 silent clamp。实际训练通常在 float32 算 log-softmax/比率/累计，教学 double 用于有限差分。DDP/梯度累积必须保持相同 reduction 的全局分母、全局组边界和 world-size 梯度尺度；不同长度桶不要各自 mean 后再平均。

**追问：** 为什么 reward scale 影响中心化变体？为什么 token 平均可能偏向长回答？G 增大何时只增加无效样本？异步 actor 的 old logp 应保存哪一版本？β 调大可能改善稳定但伤哪些任务？reference 缓存何时作废？一条回答里所有 token 共用 outcome A 有何 credit assignment 缺陷？

**一分钟复述：** 先确认谁采样、谁更新、谁固定；题内中心化避免跨题混难度；mask 与分母决定行为权重；clip 依赖优势符号；KL 估计有分布条件；reward 不是真值，必须分布外验证。

## 4. 自评与面试官检查表

每项 0/1/2 分：0=说不清，1=能解释，2=能写代码/反例并验证。

1. 手画 shift、prompt/answer mask，算出 SFT 的 -0.25 梯度。
2. 手推 DPO 梯度，解释 reference、长度和绝对 logp 陷阱。
3. 分清 old/reference，给出正负优势裁剪的四种情况。
4. 用变长例说明两种分母，用同奖励/空 mask/G=1 分清无信号与坏数据。
5. 解释 sampled k3 的期望与梯度限制，能设计精确小词表审计。
6. 以固定证据定位零 PG 梯度，并提出单变量验证。
7. 不用 reward 充当能力结论，设计隔离且预算匹配的 OOD 评测。

0–5：补数学/张量；6–9：能做机制题；10–12：可做独立实现与诊断；13–14：继续追问系统约束。评分仅为练习自检，不代表招聘结论。限时口述时要求“结论→公式/证据→反例→工程权衡”，不要只背算法名。

## 5. 可核对的一手资料与阅读体验来源

* [DPO 原论文 §4，arXiv:2305.18290](https://arxiv.org/abs/2305.18290)：隐式奖励与 sigmoid 偏好目标。
* [PPO 原论文 §3，arXiv:1707.06347](https://arxiv.org/abs/1707.06347)：pessimistic clipped surrogate，而非简单 ratio 截断。
* [DeepSeekMath / GRPO §4，arXiv:2402.03300](https://arxiv.org/abs/2402.03300)：组相对优势、逐 token 目标与 KL 正则。
* [DAPO，arXiv:2503.14476](https://arxiv.org/abs/2503.14476) 与 [GSPO，arXiv:2507.18071](https://arxiv.org/abs/2507.18071)：对照阅读，不把所有变体叫同一实现。
* [Schulman: Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)：k1/k2/k3 估计与采样前提。
* [PyTorch cross_entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)、[gradcheck](https://docs.pytorch.org/docs/stable/notes/gradcheck.html)：ignore_index、reduction 和 double 数值验证限制。
* 导航与阅读节奏参考用户的 [Auto Research](https://daiwk.github.io/auto-research/) 的主题→证据层级，以及 [模拟面试](https://daiwk.github.io/mock-interview/) 的专题→练习→反馈；只读参考，不复制其内容或依赖其脚本。
