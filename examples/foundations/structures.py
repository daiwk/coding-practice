"""归一化、门控 FFN 与解耦位置的低秩 KV；复用模型块而非复制模型。"""
import math

import torch
from torch.nn import functional as F

from llm_lab.model import Block, ModelConfig, RMSNorm
from interview.foundations.attention_lab import rotate, visible_mask
from ._runner import run


def norm_demo():
    """无形参：float64输入x形状[1,2]、数值[3,4]，核对RMSNorm值与输入梯度。

    还检查LayerNorm/RMSNorm的平移差别及残差恒等路径。返回dict中
    RMSNorm_3_4/LayerNorm_3_4/zero_sublayer_residual_gradient为1×2 float表，
    eps为float；只用局部模块与autograd.grad，不打印或更新参数。
    """
    x = torch.tensor([[3., 4.]], dtype=torch.float64, requires_grad=True)
    rms = RMSNorm(2).double()
    y = rms(x)
    reference = F.rms_norm(x, (2,), rms.weight, eps=rms.eps)
    torch.testing.assert_close(y, reference)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x, retain_graph=True)[0],
                               torch.autograd.grad(reference.sum(), x)[0])
    torch.testing.assert_close(F.layer_norm(x, (2,)), F.layer_norm(x+10, (2,)))
    assert not torch.allclose(rms(x), rms(x+10))
    # 令子层 f 的参数全零，Pre-Norm 残差留下恒等梯度；不是“归一化本身恒等”。
    z = x + 0*rms(x)
    identity_grad, = torch.autograd.grad(z.sum(), x)
    assert identity_grad.tolist() == [[1., 1.]]
    zero = rms(torch.zeros(1, 2, dtype=torch.float64))
    assert zero.abs().sum() == 0
    return {"RMSNorm_3_4": y.tolist(), "LayerNorm_3_4": F.layer_norm(x, (2,)).tolist(),
            "zero_sublayer_residual_gradient": identity_grad.tolist(), "eps": rms.eps}


def swiglu_demo():
    """无形参：种子47构建D=6、F=16的块，只取其中三矩阵FFN对拍公式。

    float64输入[1,6]投影gate/up为[1,16]，相乘后down回[1,6]；同时核对
    输入梯度和等参数量。返回dict：D_F为2个int，两项参数量为int，
    silu_negative_gate为float，output为1×6 float表；设置全局种子但不打印。
    """
    torch.manual_seed(47)
    block = Block(ModelConfig(dim=6, heads=1, kv_heads=1, hidden_dim=16, layers=1)).double()
    x = torch.tensor([[1., -1., 2., -2., 3., -3.]], dtype=torch.float64, requires_grad=True)
    gate, up = block.gate(x), block.up(x)
    y = block.down(F.silu(gate)*up)
    # SiLU(z)=z sigmoid(z)，并非 sigmoid 门；用独立逐公式路径比较值和输入梯度。
    reference = ((x @ block.gate.weight.T)*torch.sigmoid(x @ block.gate.weight.T) *
                 (x @ block.up.weight.T)) @ block.down.weight.T
    torch.testing.assert_close(y, reference)
    ga, = torch.autograd.grad(y.sum(), x, retain_graph=True)
    gb, = torch.autograd.grad(reference.sum(), x)
    torch.testing.assert_close(ga, gb)
    params = sum(layer.weight.numel() for layer in (block.gate, block.up, block.down))
    assert params == 3*6*16 == 8*6**2
    assert F.silu(torch.tensor(-1.)).item() < 0
    return {"D_F": [6, 16], "swiglu_parameters": params, "standard_4D_ffn_parameters": 8*6**2,
            "silu_negative_gate": F.silu(torch.tensor(-1.)).item(), "output": y.tolist()}


def mla_outputs(qc, qr, latent, positional_key, wk, wv, allowed):
    """简化 MLA：不含训练投影、输出门、RMSNorm 和生产内核。

    qc=[H,T,Dk], qr=[H,T,Dr]，latent=[S,R]，wk=[H,R,Dk], wv=[H,R,Dv]。
    位置键 [S,Dr] 跨头共享，已经按各自位置旋转，不能连同内容吸收到固定 wk。
    显式版恢复 K/V；吸收版先把查询变成 [H,T,R]，再读 latent。

    H头、T查询数、S历史键数、R压缩秩、Dk/Dr为内容/位置键宽、Dv值宽。
    上述输入均同设备同浮点dtype；allowed为bool，可广播到[H,T,S]，
    True可见且每行须至少一个键。函数未验证这些条件，空行softmax会NaN。
    返回(full,absorbed)，两个Tensor均[H,T,Dv]，可对所有浮点输入求导，
    不原地修改数据，也不把重建出的K/V保存成跨步缓存。
    """
    scale = math.sqrt(qc.shape[-1]+qr.shape[-1])
    # 收缩R：共享内容latent[S,R]经每头上投影，恢复K=[H,S,Dk]、V=[H,S,Dv]。
    keys = torch.einsum("sr,hrd->hsd", latent, wk)
    values = torch.einsum("sr,hrv->hsv", latent, wv)
    # 共享位置键[S,Dr]和每头查询[H,T,Dr]沿Dr点积，得[H,T,S]。
    # 这个随位置旋转的分支单独加分，不能误吸收到内容wk的固定线性映射。
    positional = torch.einsum("htd,sd->hts", qr, positional_key)
    scores_full = (qc @ keys.transpose(-1, -2) + positional)/scale
    p = scores_full.masked_fill(~allowed, -torch.inf).softmax(-1)
    full = p @ values
    # 改收缩次序：(Q Wkᵀ)[H,T,R]再乘Cᵀ[R,S]；分数仍为[H,T,S]。
    absorbed_q = torch.einsum("htd,hrd->htr", qc, wk)
    scores_small = (absorbed_q @ latent.T+positional)/scale
    p_small = scores_small.masked_fill(~allowed, -torch.inf).softmax(-1)
    # 对值也换求和次序：(P C) Wv，保持每个头独立的上投影。
    absorbed = torch.einsum("htr,hrv->htv", p_small @ latent, wv)
    return full, absorbed


def mla_demo():
    """无形参：种子53生成双精度H=2,T=S=3,Dk=Dv=4,R=Dr=2的MLA样本。

    六输入形状逐项见shapes；位置路径插批轴后按BHTD旋转，不旋转内容latent。
    核对两条路径的输出和六组梯度。返回dict：latent_shape_S_R为2个int，
    output_shape_H_T_Dv为3个int，compressed_expanded_cache_elements为2个int，
    output_max_error为float，scope为str；不打印、不测真实性能。
    """
    g = torch.Generator().manual_seed(53)
    h, t, dk, dv, rank, dr = 2, 3, 4, 4, 2, 2
    shapes = [(h,t,dk), (h,t,dr), (t,rank), (t,dr), (h,rank,dk), (h,rank,dv)]
    qc, qr, c, kp, wk, wv = [torch.randn(s, generator=g, dtype=torch.float64, requires_grad=True)
                            for s in shapes]
    # 使用不同位置旋转 Qr/Kr，但不旋转内容 latent；只保留短小的独立位置路径。
    qr_rot = rotate(qr[None], torch.arange(t))[0]
    kp_rot = rotate(kp[None, None], torch.arange(t))[0, 0]
    full, small = mla_outputs(qc, qr_rot, c, kp_rot, wk, wv, visible_mask(t, t))
    torch.testing.assert_close(full, small, atol=1e-12, rtol=1e-10)
    inputs = (qc, qr, c, kp, wk, wv)
    ga = torch.autograd.grad(full.square().sum(), inputs, retain_graph=True)
    gb = torch.autograd.grad(small.square().sum(), inputs)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-9)
    # 下列只计跨步缓存，不包括权重、Q 或临时重建缓冲。单位是元素，而非声称实测显存。
    compressed, expanded = t*(rank+dr), t*(h*(dk+dv)+dr)
    assert (compressed, expanded) == (12, 54)
    return {"latent_shape_S_R": list(c.shape), "output_shape_H_T_Dv": list(full.shape),
            "compressed_expanded_cache_elements": [compressed, expanded],
            "output_max_error": (full-small).abs().max().item(),
            "scope": "含解耦 RoPE 的低秩代数验证；不兼容现成 MLA 权重或内核"}


if __name__ == "__main__":
    run({"norm": norm_demo, "swiglu": swiglu_demo, "mla": mla_demo})
