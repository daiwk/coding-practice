# 练习 A｜分块解码结果不一致，你先查哪里？

[本方向首页](README.md) · [交互面板](index.html#attention) · [参考实现](attention_lab.py) · [测试](test_attention.py)

## 1. 白板题：先定义契约（15分钟）

给定 Q=`[B,Hq,T,D]`，K/V=`[B,Hkv,S,D]`，`Hq%Hkv=0`。写出无 dropout 的注意力；支持布尔可见性 mask；padding 查询可能没有任何可见 key。再用同一投影输入，比较整段前向和先3后2的分块前向。

**先回答，不看实现：**

1. logits 是 `[10000,10001]` 时直接 `exp/sum(exp)` 怎么失败？减最大值为什么不改概率？如果两个 logit 都被屏蔽，还能直接套用吗？
2. `C=3,T=2,S=5`，画出2×5 mask。方形 `tril` 或 `is_causal=True` 可直接替代吗？
3. GQA 的 Q 头0、1对应哪个 KV 头？用 `repeat` 而不是 `repeat_interleave` 会怎样？
4. cache 存旋转前还是旋转后的 K？为什么旧 K 不能再旋转？V 要不要做 RoPE？

## 2. 推导与形状（15分钟）

`A = softmax(QKᵀ / √D + mask) V`，score=`[B,Hq,T,S]`，输出=`[B,Hq,T,D]`。QK 的方差随 D 增大，因此缩放用**每头**维 D，不是模型总维度。

对有效行，`exp(s_j-a)/Σexp(s_k-a)=exp(s_j)/Σexp(s_k)`，取 `a=max(s)` 后最大指数为1。mask 不可见处应在 max/exp **之前**置为负无穷，不是 softmax 后再乘0。

全屏蔽行 max 为负无穷，`-inf - -inf` 会 NaN。本课选择“空集合读出为0”的接口：先检测 `any(mask)`，空行 max 替0，指数全0，分母替1。输出和该行 Q 梯度都是0；全局不可见的 K/V 梯度也为0。也可在上游拒绝空行，但必须明确契约。有限负数（例如-1e9）会使全屏蔽行得到均匀分布，并不等价。

半精度路径先把 Q/K 升为 FP32 再点积，softmax 用 FP32，最后输出转回输入 dtype。只把已经溢出的 score 转为 FP32 来不及。稳定算法也不能拯救本来就是 NaN/Inf 的输入，参考实现对此报错。

RoPE 每对相邻通道：`R(p)[a,b]=[a cosφ-b sinφ, a sinφ+b cosφ]`，`φ=p·θ^(-2r/D)`。由旋转矩阵性质，`(R(m)q)ᵀ(R(n)k)=qᵀR(n-m)k`。**通道配对布局是模型契约**；本课相邻配对不等于所有模型的 split-half 配对，加载已有权重不能随意替换。

## 3. cache 状态机（15分钟）

```text
旧状态：Krot,V [B,Hkv,C,D]
新投影：Q [B,Hq,T,D]，K,V [B,Hkv,T,D]
positions = C ... C+T-1
仅新 Q/K 做 RoPE → 拼接旧 Krot/V → 可见性 j <= C+i
新状态：[B,Hkv,C+T,D]；输出：[B,Hq,T,D]
```

`C=3,T=2` 必须有每行可见键数 `[4,5]`。左上角对齐会变成 `[1,2]`，不一定 NaN，但读错上下文。参考代码不原地改旧 cache，便于回放；生产系统可以预分配并原地写，但须明确所有权、有效长度和请求隔离。

## 4. 从零写到框架对照（15分钟）

```python
# 省略输入校验，完整版本见 attention_lab.py
masked = scores.masked_fill(~allowed, -torch.inf)
maximum = torch.where(allowed.any(-1, keepdim=True),
                      masked.amax(-1, keepdim=True), 0.0)
w = (masked - maximum).exp()
p = w / w.sum(-1, keepdim=True).clamp_min(1.0)
```

先独立写此函数，再用测试驱动完成 GQA、旋转与 cache。对照 PyTorch SDPA 时，两边用**同一个上游随机张量**，对标量 `(output*upstream).sum()` 求 Q/K/V 导数；只比前向会漏掉 detach、误共享及反向 NaN。测试 float64 容差 `atol=1e-10,rtol=1e-9`；低精度不能照抄该容差。

## 5. 调试实验与验收

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest interview.foundations.test_attention -v
CUDA_VISIBLE_DEVICES='' python -m interview.foundations.attention_lab
```

| 故障注入 | 可重复证据 | 排查顺序 |
|---|---|---|
| 不减 max | `[10000,10001]` 直接 exp 得 NaN | 先查输入有限性，再查点积/softmax 的计算 dtype |
| 空行直接 softmax | padding 行 NaN；mask 后乘0依然 NaN | 画出每行 `any(mask)`，定义空集合语义 |
| cache 忘 offset | 可见数 `[1,2]` 而不是 `[4,5]` | 打印绝对 q/k 位置，不先改 kernel |
| cache 后缀 RoPE 从0开始 | full/chunk 输出差超过 `1e-3`（固定样例） | 对照新 K positions，检查旧 K 是否二次旋转 |
| GQA 用错误复制顺序 | MHA 可能通过，GQA 才错 | 测 Hkv=Hq、Hq/2、1 三档及 KV 梯度 |

11 项测试覆盖空行及梯度、平移稳定性、MHA/GQA/MQA、低精度极值、非方形 mask、未来 K/V 扰动、复数 RoPE 参考、多种分块、位置错误负对照、原 TinyLM 集成、非法输入。原库已有一般注意力验证，本课重点是组合契约和能触发错误的负样例。

## 6. 复杂度、追问与生产扩展

显式实现的点积/加权读出算术量 `O(B·Hq·T·S·D)`，score 存储 `O(B·Hq·T·S)`。每层 cache 两个张量需要 `2·B·Hkv·S·D·b` **字节**，b 是每元素字节数；例如 B=1,Hkv=2,S=5,D=8,FP64 得 **1280字节/层**。这是紧凑 cache，不含本课 `repeat_interleave` 临时展开，不是完整模型显存预算。

面试追问（先说权衡，再说工具）：

- **为什么不直接用 SDPA？** 生产通常应优先成熟实现，手写是定义正确性金标准；SDPA 是调度接口，不保证特定 FlashAttention 内核。
- **decode T=1 可以不传 mask 吗？** 单请求、cache 没有无效槽且全部 key 属于过去时可；预分配 cache 的无效槽、padding、滑窗仍需长度/可见性约束。
- **每行都零输出会不会影响残差？** 注意力分支为0，不代表残差/MLP/偏置也为0；padding 目标仍必须从 loss 排除。
- **怎么延伸到左 padding/多请求？** 需要每样本有效长度、position IDs 与 cache slot 映射；本函数只处理单一公共 offset 的纯投影，不声称实现连续批处理。
- **怎样验证高效实现？** 先保持数学契约对拍，再由 systems 方向测正确性/误差预算、内核与内存行为，不能以 CPU 微样例推断吞吐。

复述合格：能不看代码画出非方形 mask，解释空行0梯度和 RoPE 状态；优秀：能给出让“错误实现也通过普通方形测试”的反例。理论依据见[一手资料](README.md#一手依据与阅读体验来源)。
