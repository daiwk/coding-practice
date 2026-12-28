"""复用已验证的注意力核心，加手算、显式反向、缓存偏移与扩窗反例。"""
import math

import torch
from torch.nn import functional as F

from interview.foundations.attention_lab import (
    attention, cached_chunk, rotate, stable_masked_softmax, visible_mask,
)
from ._runner import run


def masked_demo():
    scores = torch.tensor([[1001., 1000., 998., 5000.], [1., 2., 3., 4.]],
                          dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True, True, False], [False]*4])
    p = stable_masked_softmax(scores, mask)
    torch.testing.assert_close(p[0, :3], scores[0, :3].softmax(-1))
    assert p[0, 3] == 0 and p[1].sum() == 0
    (p * torch.arange(4)).sum().backward()
    assert torch.isfinite(scores.grad).all() and scores.grad[1].abs().sum() == 0
    assert not torch.isfinite(scores.detach().exp()).all()
    return {"probabilities": p.tolist(), "empty_row_gradient": scores.grad[1].tolist(),
            "naive_exp_overflows": True, "mask_contract": "True=可见；最后一维为键；全屏蔽行输出及梯度为0"}


def causal_demo():
    # D=1，Q/K=0 时所有可见键等权。第 i 行读 [0..i]，不是第 i 列。
    q = k = torch.zeros(1, 1, 3, 1, dtype=torch.float64)
    v = torch.tensor([2., 4., 8.], dtype=torch.float64).reshape(1, 1, 3, 1)
    mask = visible_mask(3, 3)
    out = attention(q, k, v, mask)
    torch.testing.assert_close(out.flatten(), torch.tensor([2., 3., 14/3], dtype=torch.float64))
    changed = v.clone()
    changed[..., -1, :] = -100
    torch.testing.assert_close(out[..., :-1, :], attention(q, k, changed, mask)[..., :-1, :], atol=0, rtol=0)
    return {"mask_query_rows_key_columns": mask.int().tolist(), "output": out.flatten().tolist(),
            "future_value_change_leaves_first_two_unchanged": True}


def attention_backward(q, k, v, allowed, upstream):
    """MHA 显式反向；均为 [B,H,T/S,D]，不物化 [S,S] softmax 雅可比。

    上游 G=dL/dO；dP=G Vᵀ。每行 softmax 的向量-雅可比积是
    dS=P⊙(dP−sum(P⊙dP))，sum 沿键轴 S，保留维度用于广播。
    缩放来自前向 QKᵀ/√D；dQ、dK 都要乘，漏一处前向仍可完全正确。
    """
    scale = q.shape[-1]**-0.5
    p = stable_masked_softmax(q @ k.transpose(-1, -2)*scale, allowed)
    dp = upstream @ v.transpose(-1, -2)
    ds = p * (dp-(p*dp).sum(-1, keepdim=True))
    return ds @ k * scale, ds.transpose(-1, -2) @ q * scale, p.transpose(-1, -2) @ upstream


def backward_demo():
    g = torch.Generator().manual_seed(41)
    q, k, v = [torch.randn(2, 2, 3, 4, generator=g, dtype=torch.float64, requires_grad=True)
               for _ in range(3)]
    mask = visible_mask(3, 3)
    actual = attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    upstream = torch.randn(actual.shape, generator=g, dtype=actual.dtype)
    grads = attention_backward(q, k, v, mask, upstream)
    refs = torch.autograd.grad((ref*upstream).sum(), (q, k, v))
    errors = [(a-b).abs().max().item() for a, b in zip(grads, refs)]
    torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-10)
    for a, b in zip(grads, refs):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-10)
    return {"Q_K_V_shape": list(q.shape), "output_sdpa_max_error": (actual-ref).abs().max().item(),
            "explicit_backward_Q_K_V_max_errors": errors}


def gqa_demo():
    g = torch.Generator().manual_seed(43)
    q = torch.randn(1, 4, 5, 4, generator=g, dtype=torch.float64)
    observations = []
    for hkv in (4, 2, 1):
        k, v = [torch.randn(1, hkv, 5, 4, generator=g, dtype=torch.float64) for _ in range(2)]
        full, _ = cached_chunk(q, k, v)
        _, cache = cached_chunk(q[..., :3, :], k[..., :3, :], v[..., :3, :])
        tail, cache = cached_chunk(q[..., 3:, :], k[..., 3:, :], v[..., 3:, :], cache)
        torch.testing.assert_close(tail, full[..., 3:, :], atol=1e-12, rtol=1e-10)
        # 比较紧凑缓存与逐查询头展开计算，不比较不同随机权重的三个模型质量。
        qr, kr = rotate(q, torch.arange(5)), rotate(k, torch.arange(5))
        ref = F.scaled_dot_product_attention(qr, kr.repeat_interleave(4//hkv, 1),
                                            v.repeat_interleave(4//hkv, 1), is_causal=True)
        torch.testing.assert_close(full, ref, atol=1e-12, rtol=1e-10)
        elements = sum(x.numel() for x in cache)
        assert elements == 2*hkv*5*4
        observations.append({"Hkv": hkv, "cache_elements": elements,
                             "cache_bytes_float64": elements*8,
                             "chunk_error": (tail-full[..., 3:, :]).abs().max().item()})
    mask = visible_mask(2, 5, offset=3)
    assert mask.sum(-1).tolist() == [4, 5]
    assert torch.ones(2, 5).tril().sum(-1).tolist() == [1, 2]
    return {"MHA_GQA_MQA": observations, "cached_mask": mask.int().tolist(),
            "scope": "紧凑存储，计算显式 repeat；不是高性能 GQA 内核"}


def rope_demo():
    x = torch.tensor([1., 0., 2., 0.], dtype=torch.float64).reshape(1, 1, 1, 4)
    a = rotate(x, torch.tensor([3]))
    angle = torch.tensor([3., 0.03], dtype=torch.float64)
    complex_ref = torch.view_as_real(torch.view_as_complex(x.reshape(1, 1, 1, 2, 2)) *
                                     torch.polar(torch.ones_like(angle), angle)).flatten(-2)
    torch.testing.assert_close(a, complex_ref, atol=1e-12, rtol=1e-10)
    dot = lambda m, n: (rotate(x, torch.tensor([m]))*rotate(x, torch.tensor([n]))).sum()
    torch.testing.assert_close(dot(3, 9), dot(103, 109), atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(a.norm(), x.norm())
    return {"input": x.flatten().tolist(), "rotated_at_3": a.flatten().tolist(),
            "norm_squared": a.square().sum().item(), "relative_dot": dot(3, 9).item(),
            "layout": "相邻偶奇通道配对，不是 split-half"}


def long_rope_demo():
    x = torch.tensor([1., 0., 1., 0.], dtype=torch.float64).reshape(1, 1, 1, 4)
    # PI 将坐标除以4，浮点位置是有意的。这里只实现全频 PI，不冒充完整 YaRN。
    pi = rotate(x, torch.tensor([8/4]))
    torch.testing.assert_close(pi, rotate(x, torch.tensor([2])))
    old_k = rotate(x, torch.tensor([8]))
    new_q = rotate(x, torch.tensor([9/4]))
    stale = (new_q*old_k).sum().item()
    rebuilt = (new_q*pi).sum().item()
    assert abs(stale-rebuilt) > 0.1
    return {"original_adjacent_phase_rad": [1., 0.01], "PI_adjacent_phase_rad": [0.25, 0.0025],
            "stale_cache_dot": stale, "rebuilt_cache_dot": rebuilt,
            "scope": "仅固定向量的全频位置插值与换频缓存反例；不验证长文能力，不含完整 YaRN/稀疏选择"}


CASES = {"masked": masked_demo, "causal": causal_demo, "backward": backward_demo,
         "gqa": gqa_demo, "rope": rope_demo, "long-rope": long_rope_demo}

if __name__ == "__main__":
    run(CASES)
