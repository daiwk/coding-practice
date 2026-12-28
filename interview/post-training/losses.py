"""CPU 白板参考实现。仅定义目标；不下载模型、不自动选择 GPU。"""
import math

import torch
from torch.nn import functional as F


def _finite(x, name):
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError(f"{name} 必须为有限浮点张量")


def _mask(mask, shape):
    if mask.dtype != torch.bool or mask.shape != shape:
        raise ValueError("mask 必须为同形状 bool 张量")


def completion_scores(logits, labels):
    """logits [B,L,V]，未 shift 的 labels [B,L]；-100 表示不监督。

    输入已含 prompt/answer；logits[:,t] 预测 labels[:,t+1]。
    返回回答 logp 的和 [B] 和有效 token 数 [B]。空行返回 0,0。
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
    return lp.masked_fill(~mask, 0).sum(-1), mask.sum(-1)


def sft_loss(logits, labels):
    sums, counts = completion_scores(logits, labels)
    if counts.sum() == 0:
        raise ValueError("SFT 全 batch 空监督：跳过 batch，不执行 optimizer.step")
    return -sums.sum() / counts.sum()


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """四组 [B] 回答序列 logp（求和，不是 token 均值），单位 nat。

    调用者保证配对同 prompt、两侧有效 token 数 > 0；reference 自动 detach。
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
    """[Q,G]；同题内总体标准差，奖励 detached。scale=False 是仅中心化变体。"""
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
    # min 取收益下界：负优势时也必须使用同一表达式，不能只按 ratio 越界与否裁梯度。
    surrogate = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    per_token = (-surrogate + beta * k3).masked_fill(~mask, 0)
    loss = ((per_token.sum(-1) / counts).mean() if reduction == "sequence"
            else per_token.sum() / mask.sum())
    with torch.no_grad():
        stats = {"clip_fraction": (((ratio - 1).abs() > clip) & mask).sum() / mask.sum(),
                 "sampled_k3": k3.masked_fill(~mask, 0).sum() / mask.sum(),
                 "valid_tokens": mask.sum()}
    return loss, stats
