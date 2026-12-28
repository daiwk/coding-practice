"""练习 A：稳定 softmax、可见性契约与紧凑 GQA 缓存。CPU 小矩阵，不计时。"""
import json
import math

import torch
from torch.nn import functional as F


def visible_mask(query_len, key_len, offset=0):
    """[T,S]，True=可见；查询绝对位置为 offset+i。"""
    if min(query_len, key_len) <= 0 or offset < 0:
        raise ValueError("query/key lengths > 0 and offset >= 0")
    return torch.arange(key_len)[None, :] <= offset + torch.arange(query_len)[:, None]


def stable_masked_softmax(scores, allowed):
    """全屏蔽行概率/导数均为0；只接受有限 logits 和 bool mask。"""
    if not scores.is_floating_point() or not torch.isfinite(scores).all():
        raise ValueError("scores must be finite floating point values")
    if allowed.dtype != torch.bool:
        raise ValueError("mask must be bool; True means allowed")
    allowed = torch.broadcast_to(allowed, scores.shape)
    work = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
    masked = work.masked_fill(~allowed, -torch.inf)
    has_key = allowed.any(-1, keepdim=True)
    # 全屏蔽行 max=-inf；先替换为0，不能先做 -inf - (-inf) 再清理 NaN。
    maximum = torch.where(has_key, masked.amax(-1, keepdim=True), 0.0)
    weights = (masked - maximum).exp()
    # 有效行至少有一个 exp(0)=1；空行分母用1，其分子为0。
    return weights / weights.sum(-1, keepdim=True).clamp_min(1.0)


def attention(q, k, v, allowed, backend="manual"):
    """Q=[B,Hq,T,D]，K/V=[B,Hkv,S,D]；此教学版显式展开 KV 计算。"""
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("expected Q and matching K/V rank-4 tensors")
    if q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError("batch and head dimension must match")
    if min(*q.shape, *k.shape) <= 0 or q.shape[1] % k.shape[1]:
        raise ValueError("positive dimensions; Hq must be divisible by Hkv")
    if not q.is_floating_point() or not k.is_floating_point() or not v.is_floating_point():
        raise ValueError("floating point Q/K/V required")
    if q.dtype != k.dtype or q.dtype != v.dtype or q.device != k.device or q.device != v.device:
        raise ValueError("Q/K/V dtype and device must match")
    if allowed.dtype != torch.bool:
        raise ValueError("mask must be bool")
    if not all(torch.isfinite(x).all() for x in (q, k, v)):
        raise ValueError("finite Q/K/V required")
    repeats = q.shape[1] // k.shape[1]
    # 紧凑存储不等于没有临时展开；本课不声称实现了高效 GQA 内核。
    kr, vr = (x.repeat_interleave(repeats, dim=1) for x in (k, v))
    if backend == "sdpa":
        return F.scaled_dot_product_attention(q, kr, vr, attn_mask=allowed, dropout_p=0.0)
    if backend != "manual":
        raise ValueError("backend must be manual or sdpa")
    work = lambda x: x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    scores = (work(q) @ work(kr).transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return (stable_masked_softmax(scores, allowed) @ work(vr)).to(q.dtype)


def rotate(x, positions, theta=10000.0):
    """相邻偶/奇通道配对；positions=[T]，不是 Llama 的 split-half 布局。"""
    if x.ndim != 4 or x.shape[-1] % 2 or theta <= 0 or not math.isfinite(theta):
        raise ValueError("rank 4, even D and finite theta > 0 required")
    if positions.ndim != 1 or len(positions) != x.shape[-2] or (positions < 0).any():
        raise ValueError("positions must be a nonnegative vector of length T")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv = theta ** (-torch.arange(0, x.shape[-1], 2, dtype=dtype, device=x.device) / x.shape[-1])
    angles = positions.to(device=x.device, dtype=dtype)[:, None] * inv
    c, s = angles.cos()[None, None], angles.sin()[None, None]
    a, b = x[..., 0::2].to(dtype), x[..., 1::2].to(dtype)
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2).to(x.dtype)


def cached_chunk(q, k, v, cache=None, backend="manual"):
    """输入尚未旋转的投影；cache 保存已旋转 K 和未旋转 V，不原地改旧状态。"""
    offset = 0 if cache is None else cache[0].shape[-2]
    positions = torch.arange(offset, offset + q.shape[-2], device=q.device)
    q, k = rotate(q, positions), rotate(k, positions)
    if cache is not None:
        k, v = torch.cat((cache[0], k), dim=-2), torch.cat((cache[1], v), dim=-2)
    mask = visible_mask(q.shape[-2], k.shape[-2], offset).to(q.device)
    return attention(q, k, v, mask, backend), (k, v)


def demo():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    q = torch.randn(1, 4, 5, 8, dtype=torch.float64)
    k, v = [torch.randn(1, 2, 5, 8, dtype=torch.float64) for _ in range(2)]
    full, _ = cached_chunk(q, k, v)
    _, cache = cached_chunk(q[..., :3, :], k[..., :3, :], v[..., :3, :])
    tail, cache = cached_chunk(q[..., 3:, :], k[..., 3:, :], v[..., 3:, :], cache)
    reference = attention(rotate(q, torch.arange(5)), rotate(k, torch.arange(5)), v,
                          visible_mask(5, 5), "sdpa")
    torch.testing.assert_close(full, reference, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(full[..., 3:, :], tail, atol=1e-10, rtol=1e-9)
    p = stable_masked_softmax(torch.tensor([[10000., 10001.], [3., 4.]]),
                              torch.tensor([[True, True], [False, False]]))
    return {"seed": 17, "device": "cpu", "offset_mask": visible_mask(2, 5, 3).int().tolist(),
            "stable_probabilities": p.tolist(), "cache_shape": list(cache[0].shape),
            "sdpa_max_abs_error": (full - reference).abs().max().item(),
            "chunk_max_abs_error": (full[..., 3:, :] - tail).abs().max().item()}


if __name__ == "__main__":
    print(json.dumps(demo(), ensure_ascii=False, indent=2))
