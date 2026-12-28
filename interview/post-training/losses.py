"""CPU 白板参考实现。仅定义目标；不下载模型、不自动选择 GPU。"""
import math

import torch
from torch.nn import functional as F


def _finite(x, name):
    """校验任意形状 x 为有限浮点张量；失败以 name 标识报 ValueError，成功返回 None。"""
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError(f"{name} 必须为有限浮点张量")


def _mask(mask, shape):
    """要求 mask 是精确等于 shape 的 bool 张量，不接受隐式广播；成功返回 None。"""
    if mask.dtype != torch.bool or mask.shape != shape:
        raise ValueError("mask 必须为同形状 bool 张量")


def completion_scores(logits, labels):
    """logits [B,L,V]，未 shift 的 labels [B,L]；-100 表示不监督。

    输入已含 prompt/answer；logits[:,t] 预测 labels[:,t+1]。
    返回回答 logp 的和 [B] 和有效 token 数 [B]。空行返回 0,0。

    B 是样本数，L>=2 是含 prompt/回答/padding 的长度，V 是词表大小。
    logits 必须为有限浮点，labels 为 long，移位后的有效标签在 [0,V)；
    只检查实际用到的 labels[:,1:]。返回 sums 与 logits 同 dtype、保留梯度，
    counts 为 long；不修改入参。例如标签 [-100,-100,2,3] 仅用
    logits[0,1] 预测2、logits[0,2] 预测3，首尾预测位置都不直接计损失。
    """
    _finite(logits, "logits")
    if (logits.ndim != 3 or min(logits.shape) < 1 or logits.shape[1] < 2
            or labels.shape != logits.shape[:2] or labels.dtype != torch.long):
        raise ValueError("需要 [B,L>=2,V] logits 和 [B,L] long labels")
    target = labels[:, 1:]
    mask = target.ne(-100)
    if ((target[mask] < 0) | (target[mask] >= logits.shape[-1])).any():
        raise ValueError("有效标签越界")
    safe = target.masked_fill(~mask, 0)
    # -100 不能拿来 gather；先替成合法下标，取 logp 后再按 bool mask 清零。
    # 原始标签不原地修改，否则后续统计和对照可能看见已污染的输入。
    lp = logits[:, :-1].log_softmax(-1).gather(-1, safe[..., None]).squeeze(-1)
    # [B,L-1,V] → gather [B,L-1,1] → [B,L-1]，最后只沿时间轴求和。
    return lp.masked_fill(~mask, 0).sum(-1), mask.sum(-1)


def sft_loss(logits, labels):
    """以 completion_scores 的 [B,L,V]/[B,L] 输入计算可微0维 SFT NLL。

    分子是所有有效目标的负 logp，分母是有效 token 总数，单位 nat/token；
    不是先对每条变长回答取均值。允许个别空监督行；整批都空时报 ValueError，
    调用方应跳过更新，不应靠给分母加1把异常 batch 伪装成零损失。
    """
    sums, counts = completion_scores(logits, labels)
    if counts.sum() == 0:
        raise ValueError("SFT 全 batch 空监督：跳过 batch，不执行 optimizer.step")
    return -sums.sum() / counts.sum()


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """四组 [B] 回答序列 logp（求和，不是 token 均值），单位 nat。

    调用者保证配对同 prompt、两侧有效 token 数 > 0；reference 自动 detach。

    chosen/rejected 是当前策略给胜者/败者的有限浮点 [B]，ref_chosen/
    ref_rejected 为相同答案在参考模型下的 [B]，B>0、形状完全一致。
    beta 是有限正数。返回 (0维 loss, [B] margin)，margin 已 detach，
    loss 对 chosen/rejected 可微，参考两项无梯度；不从分数反推长度或配对。
    如策略偏好差1、参考差0、beta=.2，margin=.2、loss约.59814。
    """
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta 必须有限且 > 0")
    for x in (chosen, rejected, ref_chosen, ref_rejected):
        _finite(x, "sequence logp")
        if x.ndim != 1 or x.shape != chosen.shape or x.numel() == 0:
            raise ValueError("四组 logp 必须为同形状非空 [B]")
    margin = beta * ((chosen - rejected) - (ref_chosen.detach() - ref_rejected.detach()))
    # softplus(-x) 等于 -log(sigmoid(x))，但极大负 margin 时不会先下溢到 log(0)。
    return F.softplus(-margin).mean(), margin.detach()


def group_advantages(rewards, eps=1e-6, scale=True):
    """把有限浮点奖励 [Q,G] 变为同形状、无梯度的组内相对优势。

    Q>0 是题数，G>0 是每题回答数；每行独立减均值。eps 为有限正数，
    scale=True 时再除总体 std+eps，False 时仅中心化，仍不恢复奖励梯度。
    [1,0] 约得 [1,-1]；同奖励或 G=1 返回全零。std 用 G 而非 G-1 作分母，
    不能把不同题拼成一行，否则难度差会被误认成同题相对质量。
    """
    _finite(rewards, "rewards")
    if rewards.ndim != 2 or min(rewards.shape) < 1 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("需要非空 [Q,G] rewards 和正 eps")
    r = rewards.detach()
    centered = r - r.mean(-1, keepdim=True)
    std = r.std(-1, keepdim=True, unbiased=False)
    return centered / (std + eps) if scale else centered


def grpo_loss(new, old, reference, advantages, mask, clip=0.2, beta=0.04,
              reduction="sequence"):
    """[Q,G,T] token logp，advantages [Q,G]，bool mask；old/ref/A 冻结。

    sequence: 每条回答 token 均值，再平均回答；token: 所有有效 token 均值。
    使用 sampled k3 = exp(ref-new)-(ref-new)-1 正则项；不是精确 categorical KL。

    Q 是题数、G 是同题回答数、T 是补齐后的回答长度，三者均>0。
    new/old/reference 为同形状有限浮点 [Q,G,T]，每格是同一前缀和采样词的
    logp（nat），而非全词表 logits；advantages 是有限浮点 [Q,G]。
    mask 为精确同形状 bool [Q,G,T]，True 表示有效回答词，每条至少1词。
    old/ref/优势在本函数内 detach；仅 new 分支参与反传，padding 梯度为0。
    logp差在同一采样词上形成ratio；本函数不沿词表归一化或执行因果shift，
    调用方须先对齐前缀与采样词。三组logp/优势需在兼容设备与dtype上运算。
    clip∈(0,1)、beta>=0，均有限；beta 是KL权重，不是 DPO 的缩放约定。
    返回 (0维 loss, stats字典)，stats 三项都是无梯度0维张量：clip_fraction
    按有效 token 统计越界比例，sampled_k3 为 token 均值，valid_tokens 为
    long 总数。越界不等于梯度平台，常奖励时KL也可能有梯度；空回答、坏
    形状/数值或指数溢出均报 ValueError。不训练模型、不写文件。
    """
    for x in (new, old, reference):
        _finite(x, "token logp")
        if x.shape != new.shape or x.ndim != 3 or min(x.shape) < 1:
            raise ValueError("logp 必须为相同非空 [Q,G,T]")
    _mask(mask, new.shape)
    _finite(advantages, "advantages")
    if advantages.shape != new.shape[:2]:
        raise ValueError("advantages 必须为 [Q,G]")
    if not (math.isfinite(clip) and 0 < clip < 1 and math.isfinite(beta) and beta >= 0):
        raise ValueError("需要 0<clip<1, beta>=0")
    if reduction not in ("sequence", "token"):
        raise ValueError("未知归一化")
    counts = mask.sum(-1)
    if (counts == 0).any():
        raise ValueError("存在空回答：上游过滤并重组同题采样，不能静默稀释损失")
    # 在 exp 前清除 padding，避免 padding 的极值制造 inf*0/NaN。
    log_ratio = (new - old.detach()).masked_fill(~mask, 0)
    delta = (reference.detach() - new).masked_fill(~mask, 0)
    ratio = log_ratio.exp()
    k3 = delta.expm1() - delta
    if not torch.isfinite(ratio).all() or not torch.isfinite(k3).all():
        raise ValueError("指数溢出：核对 rollout 版本/精度；不能用裁剪掩盖坏数据")
    a = advantages.detach()[..., None]
    # [Q,G] → [Q,G,1]，同一回答的结果优势广播到 T 个有效词，不跨题广播。
    # min 取收益下界：负优势时也必须使用同一表达式，不能只按 ratio 越界与否裁梯度。
    surrogate = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    per_token = (-surrogate + beta * k3).masked_fill(~mask, 0)
    # sequence 的 counts 是 [Q,G]，先每回答除自己的长度，再平均 Q*G 条；
    # token 仅除一次有效总数。例如优势[1,-1]、长度[3,1]、ratio=1、beta=0，
    # 前者为0、后者为-.5，二者不是等价的实现优化。
    loss = ((per_token.sum(-1) / counts).mean() if reduction == "sequence"
            else per_token.sum() / mask.sum())
    with torch.no_grad():
        stats = {"clip_fraction": (((ratio - 1).abs() > clip) & mask).sum() / mask.sum(),
                 "sampled_k3": k3.masked_fill(~mask, 0).sum() / mask.sum(),
                 "valid_tokens": mask.sum()}
    return loss, stats
