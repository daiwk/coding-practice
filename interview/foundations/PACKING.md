# 练习 B｜Loss 降了，是语言建模更好还是边界漏了？

[本方向首页](README.md) · [交互面板](index.html#packing) · [参考实现](packing_lab.py) · [测试](test_packing.py)

## 1. 白板题：一行里塞两篇文章（15分钟）

文档 A=`[5,6,2]`，B=`[7,2]`，2是 EOS；pad=0，block 长8。实现**独立文档训练**语义：同一行可以 packing，但不能跨文档读取，不能监督 `EOS_A→B首token`。比较 packed 和逐篇独立前向的有效 logits、NLL 总和及参数梯度。

思考题：

1. 有效输入 token 是5个，目标为什么只有3个？预测 EOS 的目标保留吗？
2. 只把边界 label 设为-100，会阻止 B 读取 A 吗？反过来只加块对角 mask，会修复目标错位吗？
3. 两个微批有效目标数为1和3，分别取 mean 再除2，是否等价于合并后的 token mean？
4. 一整步没有有效目标时，loss=0就可以照常 `AdamW.step()` 吗？

## 2. 同时设计三张表（20分钟）

```text
行内索引      0  1    2  3    4    5    6    7
tokens        5  6    2  7    2    0    0    0
segments      A  A    A  B    B  pad  pad  pad
positions     0  1    2  0    1    0    0    0
labels        6  2 -100  2 -100 -100 -100 -100
可见 key 数   1  2    3  1    2    0    0    0
```

1. **上下文表**：`M[b,i,j] = (segment_i=segment_j) ∧ real_i ∧ real_j ∧ (j≤i)`，广播成 `[B,1,L,L]`。mask 的 True 表示允许。
2. **目标表**：位置 i 的 logit 预测**同文档**的下一个 token。文档内最后一个普通 token 仍预测 EOS；EOS 位置不预测下一文档首 token。我们已把标签左移到当前 logit，所以 loss 不能再次 shift。
3. **位置表**：每篇从0计数，padding 位置无意义。本课原生 RoPE 只依赖相对差，隔离正确时同一文档所有位置加同一常数也等价；不能把“全局连续 position 必然泄漏”当结论。重置是可移植的独立文档契约，对绝对位置、位置依赖缩放等模型则必须重新验证。

EOS 只是一种可学习的 token，不会强制清空上下文。也有预训练方案**有意**把文档作为连续流训练，这不是天然 bug；本题目标是独立文档，必须先说训练目标再判断泄漏。文档级 train/val 去重/切分在 packing **之前**完成；本课只验证打包语义，不实现生产数据治理。

## 3. 从零装箱，再用独立参考验收（20分钟）

参考实现按输入顺序装整篇文档，放不下就开新行；超长明确报错，不静默切掉尾部。空文档非法；只有 EOS 的文档合法但没有目标。这里无 BOS，因而文档首 token 不被预测；若要监督首 token，应显式添加 BOS 并相应修改目标数和断言。

教学模型只有 embedding→QKV→RoPE→单头注意力→残差→词表投影。没有 dropout、BatchNorm、批级 loss 或跨样本操作，因此可以逐篇比较；完整模型存在这些操作时要先解释等价性条件。

```python
# 当前 logit 已对齐 labels；ignore_index=-100
valid = labels != -100
loss_sum = F.cross_entropy(logits[valid], labels[valid], reduction="sum")
count = int(valid.sum())
# mean_nll = loss_sum / count，count=0 时禁止直接做除法
```

`loss_sum` 单位为 nat，mean 为 nat/有效目标 token。与逐文档参考比较**总和**，不能把不同长度文档的 mean 直接平均。自动测试还把同权重 SDPA 路径作为第二参考，比较前向与参数梯度。

## 4. 梯度尺度：写出真正优化的目标（15分钟）

窗口内微批 k 有有效目标数 N_k，负对数似然总和 S_k：

```text
正确：L = (Σ_k S_k) / (Σ_k N_k)
梯度：∇L = Σ_k ∇S_k / N_total
错误：L_bad = (1/K) Σ_k (S_k/N_k)
```

只有各 N_k 相等时，常见的 `loss_mean / accum_steps` 才等价。本课比较一条1目标微批和一条3目标微批的**真实模型参数梯度**，不仅做标量演算。

窗口 token 数应在前向前从标签元数据统计好；若流式场景事先不知道总数，可以先累积未归一化梯度，在 optimizer.step 前统一缩放，但要处理 AMP/溢出、裁剪和日志的一致性，不能每个微批随意改分母。生产多副本还要考虑梯度归约约定，参见原库 `checks.py` 的不等 token 副本案例，通信实现交给 systems。

正确更新顺序：`zero_grad → 累积归一化后的梯度 → (AMP unscale) → 检查 finite → clip 一次 → optimizer.step`。FP32 本课没有 GradScaler；不要假装做过混合精度训练。clip 是非线性操作，`clip(2)+clip(-1)=0`，但 `clip(2-1)=1`。测试同时验证 `clip_grad_norm_` 返回裁剪前范数，且非有限梯度会报错。

整窗口 N_total=0 时，函数返回 None，调用方应跳过优化器步和本次更新计数；0梯度也可能触发 Adam 动量及 AdamW 权重衰减，不能只看 loss 为0。某个微批为0但整窗口非0，可以正常累积它的连图零值。

## 5. 调试路径与真实验证

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest interview.foundations.test_packing -v
CUDA_VISIBLE_DEVICES='' python -m interview.foundations.packing_lab
```

| 现象 | 最小反例 | 定位证据 |
|---|---|---|
| packing 后 loss 莫名更低 | 同样 B，替换前面的 A | B logits 应完全不变；普通 causal 会失败 |
| 隔离后仍与逐篇梯度不符 | 查看 EOS_A 的标签是否7 | 先查 labels，再查计数、shift 次数 |
| padding 比例改变，梯度范数跟着变 | 有效计数1与3的微批 | 比较整窗口 token mean vs mean-of-means 梯度 |
| 全忽略时 NaN | 单文档 `[2]` | 不对空集合做 CE mean；检查是否跳过更新 |
| 参数更新异常但 loss 正常 | 微批前后分别裁剪 | 记录累积完成后的裁剪前范数，不以单批范数替代 |

13 项测试覆盖精确表格、多行/满块/仅EOS、逐文档 logits+loss+梯度、SDPA梯度、跨样本扰动、边界目标负对照、纯RoPE平移性质、非均匀累积、全忽略、空微批、标签零梯度、裁剪顺序与非法输入。

## 6. 权衡、复杂度与追问

- 本装箱过程为 O(总输入 token)，但显式构造 `[B,1,L,L]` mask 占 O(BL²) 布尔存储；教学注意力同样有二次 score 存储。padding 更少不自动等于算得更快，普通 dense kernel 仍计算整块。
- 生产可用 varlen/unpadding 内核和累计长度元数据表达独立序列，避免显式方阵；必须继续复用本题的语义金标准验证，而不是推断更快。
- 超长文档如何处理？需明确分块是否允许延续上下文、是否重叠、末尾/窗口边界目标如何计数；当前选择拒绝，避免隐式改变目标。
- 把长短文档完全按 token 加权一定好吗？这是 token-level MLE 目标；若改为文档平均/领域重加权，应显式定义新目标和抽样概率，不把“改目标”伪装成数值修复。
- 什么测试不能证明？本样例不证明训练收敛、通用语言能力、真实语料去重质量或生产吞吐。参考实现无优化器长程训练，不提供跑分。

复述合格：能独立填三张表并推导 ΣS/ΣN；优秀：能解释两个 mask 各自解决什么问题、纯 RoPE 的平移例外、零目标为何跳过优化器。资料见 [CE、clip 与 AMP 官方依据](README.md#一手依据与阅读体验来源)。
