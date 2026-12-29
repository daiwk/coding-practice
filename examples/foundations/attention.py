"""复用已验证的注意力核心，加手算、显式反向、缓存偏移与扩窗反例。"""
import math

import torch
from torch.nn import functional as F

from interview.foundations.attention_lab import (
    attention, cached_chunk, rotate, stable_masked_softmax, visible_mask,
)
from ._runner import run


def masked_demo():
    """无形参：用两行 float64 分数演示溢出与空行，内部反传但不打印。

    scores/mask=[2,4]（行、候选键），第一行屏蔽最大的5000，第二行全屏蔽。
    返回dict：probabilities为2×4浮点列表；empty_row_gradient为4个float；
    naive_exp_overflows为bool；mask_contract为str，描述本实验的空行约定。
    """
    scores = torch.tensor([[1001., 1000., 998., 5000.], [1., 2., 3., 4.]],
                          dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, True, True, False], [False]*4])
    p = stable_masked_softmax(scores, mask)
    torch.testing.assert_close(p[0, :3], scores[0, :3].softmax(-1))
    assert p[0, 3] == 0 and p[1].sum() == 0
    # [4]沿两行广播，构造不恒为常数的加权损失；若只对概率求和，
    # 正常行本来就恒为1，零梯度无法证明屏蔽实现正确。
    (p * torch.arange(4)).sum().backward()
    assert torch.isfinite(scores.grad).all() and scores.grad[1].abs().sum() == 0
    assert not torch.isfinite(scores.detach().exp()).all()
    return {"probabilities": p.tolist(), "empty_row_gradient": scores.grad[1].tolist(),
            "naive_exp_overflows": True, "mask_contract": "True=可见；最后一维为键；全屏蔽行输出及梯度为0"}


def causal_demo():
    """无形参：自造Q/K=[1,1,3,1]与V=[2,4,8]，核对因果前缀均值。

    轴顺序为批、头、查询/键位置、头内通道；float64输出同Q形状。
    返回dict：mask_query_rows_key_columns为3×3整数列表，output为3个float，
    future_value_change_leaves_first_two_unchanged为bool；只断言、不打印。
    """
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
    """MHA显式反向；按行计算导数，不物化[S,S]的softmax雅可比。

    上游 G=dL/dO；dP=G Vᵀ。每行 softmax 的向量-雅可比积是
    dS=P⊙(dP−sum(P⊙dP))，sum 沿键轴 S，保留维度用于广播。
    缩放来自前向 QKᵀ/√D；dQ、dK 都要乘，漏一处前向仍可完全正确。

    q=[B,H,T,D]，k=[B,H,S,D]，v=[B,H,S,Dv]；这里不做GQA头展开。
    upstream=[B,H,T,Dv]为同一个标量损失对输出的梯度，不能另换随机值。
    输入使用同设备、同浮点dtype（对拍用float64）；allowed为bool，
    可广播到[B,H,T,S]，True可见；空行概率和对应Q梯度为0。
    返回(dQ,dK,dV)三个Tensor，形状分别同q/k/v；不写入输入的.grad。
    """
    scale = q.shape[-1]**-0.5
    p = stable_masked_softmax(q @ k.transpose(-1, -2)*scale, allowed)
    # [B,H,T,Dv]@[B,H,Dv,S] -> [B,H,T,S]，对值通道求和。
    dp = upstream @ v.transpose(-1, -2)
    ds = p * (dp-(p*dp).sum(-1, keepdim=True))
    return ds @ k * scale, ds.transpose(-1, -2) @ q * scale, p.transpose(-1, -2) @ upstream


def backward_demo():
    """无形参：种子41生成三组[2,2,3,4]双精度Q/K/V及同形上游梯度。

    比较手写前向、显式反向与SDPA自动求导；不打印，不累积叶子的.grad。
    返回dict：Q_K_V_shape是4个int，output_sdpa_max_error是float，
    explicit_backward_Q_K_V_max_errors按Q/K/V顺序含3个float。
    """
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
    """无形参：种子43固定Q=[1,4,5,4]，改变KV头数4/2/1验证紧凑缓存。

    float64的K/V=[1,Hkv,5,4]；先3后2的输出必须等于整段后两项。
    返回dict：MHA_GQA_MQA为3个记录，每项Hkv/cache_elements/
    cache_bytes_float64为int、chunk_error为float；cached_mask为2×5整数表，
    scope为str。不测耗时，不打印，缓存字节只计两份KV而非临时展开。
    """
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


def rope_demo(device="cpu"):
    """device=cpu/cuda：用一个4通道向量核对RoPE的布局、相对位置及保长性质。

    数据在函数内手写：x=[1,0,2,0]，float64，按rotate的API扩为
    [B,H,T,D]=[1,1,1,4]（批、注意力头、序列位置、头内通道）。
    轴顺序由rotate和调用方Q/K的[B,H,T,D]契约确定，不是因为三个轴都为1。
    这里只旋转固定内容向量，不运行完整语言模型，不打印或写文件。

    输入device='cpu'（默认）或'cuda'，决定输入、位置、复数参考和输出设备；
    显式CUDA不可用时报错，不静默回退CPU。位置是同设备int64[1]，
    复数参考先为complex128[1,1,1,2]，还原后同输入float64[1,1,1,4]。

    返回dict逐键为：input是原向量的4个Python float；rotated_at_3是
    位置3旋转结果的4个float；norm_squared是全张量平方和的Python float
    （本例5.0）；relative_dot是位置3与9的两个旋转副本点积的float；
    layout是说明相邻配对而非split-half布局的str；device/position_device/
    reference_device/output_device为四项实际设备的字符串。返回值均非Tensor。
    """
    # 一个token、一个头。相邻通道组成(1,0)、(2,0)两个二维旋转平面；
    # 不是把前半[1,0]与后半[2,0]按相同索引组成split-half的配对。
    x = torch.tensor([1., 0., 2., 0.], dtype=torch.float64, device=device).reshape(1, 1, 1, 4)
    position = torch.tensor([3], device=x.device)
    a = rotate(x, position)
    # theta=10000，D=4：两对角速度为10000^0=1、10000^(-2/4)=.01
    # 弧度/token；绝对位置3乘角速度，得到3与.03弧度，不是角度制。
    angle = torch.tensor([3., 0.03], dtype=torch.float64, device=x.device)
    # 独立复数参考：reshape [1,1,1,4] -> [1,1,1,2,2]，倒数第二轴
    # 是通道对，末轴的两个数是实部/虚部。view_as_complex合并末轴，
    # 得[1,1,1,2]的complex128，即[1+0j,2+0j]；float64保证参考精度。
    # polar输入模长与相位均为[2]，输出[2]的complex128单位旋转因子。
    # 乘法沿最后的通道对轴匹配[2]，在B/H/T轴广播，不混合两个平面。
    # view_as_real再得[1,1,1,2,2]，flatten(-2)只合并末两轴，
    # 按实/虚交错顺序还原[1,1,1,4]的float64，与rotate返回形状一致。
    complex_ref = torch.view_as_real(torch.view_as_complex(x.reshape(1, 1, 1, 2, 2)) *
                                     torch.polar(torch.ones_like(angle), angle)).flatten(-2)
    assert x.device == position.device == complex_ref.device == a.device
    # 断言一：实数公式应等于复数乘法；可抓出sin符号、配对顺序或展平错误。
    torch.testing.assert_close(a, complex_ref, atol=1e-12, rtol=1e-10)
    # 局部helper接收两个标量绝对位置m/n，返回0维Tensor（非Python float）：
    # 将同一个x在两处旋转，逐通道乘后求和。本例仅B=H=T=1才是一个点积。
    dot = lambda m, n: (rotate(x, torch.tensor([m], device=x.device))*
                        rotate(x, torch.tensor([n], device=x.device))).sum()
    # 断言二：(3,9)与(103,109)的绝对位置不同，但距离均为6。
    # R(m)^T R(n)=R(n-m)，内容x和频率均固定，因此每一对的夹角不变，
    # 两个点积都为cos(6)+4*cos(.06)≈4.9529724464；可抓出相位偏移不一致。
    torch.testing.assert_close(dot(3, 9), dot(103, 109), atol=1e-12, rtol=1e-10)
    # 断言三：每个二维旋转保欧氏长度，原平方范数1²+0²+2²+0²=5；
    # 可抓出无意缩放或漏掉通道（这里只保长，不保证完整模型平移不变）。
    torch.testing.assert_close(a.norm(), x.norm())
    return {"device": str(x.device), "position_device": str(position.device),
            "reference_device": str(complex_ref.device), "output_device": str(a.device),
            "input": x.flatten().tolist(), "rotated_at_3": a.flatten().tolist(),
            "norm_squared": a.square().sum().item(), "relative_dot": dot(3, 9).item(),
            "layout": "相邻偶奇通道配对，不是 split-half"}


def long_rope_demo(device="cpu"):
    """device=cpu/cuda：用[1,1,1,4]双精度固定向量演示位置插值与旧频缓存错配。

    位置8除4后等同旧坐标2；新Q用9/4，旧K若仍按8旋转就不在同一坐标系。
    输入device='cpu'（默认）或'cuda'，输入、位置、旋转参考与输出均同设备；
    显式CUDA不可用时报错，不静默回退CPU。输入/输出float64[1,1,1,4]，
    四个测试位置合为float64[4]，每次rotate只取[1]位置。
    返回dict：original_adjacent_phase_rad/PI_adjacent_phase_rad各2个float
    （两频段弧度/token）；stale_cache_dot/rebuilt_cache_dot为float点积，
    scope为str；device/position_device/reference_device/output_device均为
    实际设备字符串。返回值均非Tensor，只断言反例差异，不测长文能力、不打印。
    """
    x = torch.tensor([1., 0., 1., 0.], dtype=torch.float64, device=device).reshape(1, 1, 1, 4)
    # PI 将坐标除以4，浮点位置是有意的。这里只实现全频 PI，不冒充完整 YaRN。
    positions = torch.tensor([8/4, 2, 8, 9/4], dtype=x.dtype, device=x.device)
    pi, ref, old_k, new_q = [rotate(x, p.reshape(1)) for p in positions]
    assert all(t.device == x.device for t in (positions, pi, ref, old_k, new_q))
    torch.testing.assert_close(pi, ref)
    stale = (new_q*old_k).sum().item()
    rebuilt = (new_q*pi).sum().item()
    assert abs(stale-rebuilt) > 0.1
    return {"device": str(x.device), "position_device": str(positions.device),
            "reference_device": str(ref.device), "output_device": str(pi.device),
            "original_adjacent_phase_rad": [1., 0.01], "PI_adjacent_phase_rad": [0.25, 0.0025],
            "stale_cache_dot": stale, "rebuilt_cache_dot": rebuilt,
            "scope": "仅固定向量的全频位置插值与换频缓存反例；不验证长文能力，不含完整 YaRN/稀疏选择"}


CASES = {"masked": masked_demo, "causal": causal_demo, "backward": backward_demo,
         "gqa": gqa_demo, "rope": rope_demo, "long-rope": long_rope_demo}

if __name__ == "__main__":
    run(CASES, device_cases=("rope", "long-rope"))
