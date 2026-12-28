"""练习 A：稳定 softmax、可见性契约与紧凑 GQA 缓存。CPU 小矩阵，不计时。"""
import json
import math

import torch
from torch.nn import functional as F


def visible_mask(query_len, key_len, offset=0):
    """按绝对位置返回CPU bool掩码[T,S]，行=query、列=key，True=可见。

    query_len=T、key_len=S为正整数长度，offset>=0是已缓存前缀长度。
    query i位于offset+i，因此key j仅在j<=offset+i时可读。
    如T=2,S=5,offset=3返回[11110;11111]；不是左上角tril的[10000;11000]。
    无padding语义；非CPU调用方应自行将结果搬到Q所在设备。
    """
    if min(query_len, key_len) <= 0 or offset < 0:
        raise ValueError("query/key lengths > 0 and offset >= 0")
    return torch.arange(key_len)[None, :] <= offset + torch.arange(query_len)[:, None]


def stable_masked_softmax(scores, allowed):
    """沿最后的键轴S归一化分数，返回与scores同形状的概率Tensor。

    scores为有限浮点[...,S]，S>0；allowed为同设备bool且可广播到该形状，
    True才参与max及分母。常见分数[B,H,T,S]配掩码[T,S]或[B,1,T,S]。
    输出正常行和为1，被遮项为0；空行概率与对scores的梯度约定为0。
    FP16/BF16先升FP32，输出也保留FP32；float32/64维持原dtype。
    不原地修改输入；非有限分数/非bool mask显式报错，广播不匹配由框架报错。
    """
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
    """读取可见KV，返回[B,Hq,T,D]；此教学版显式展开KV计算。

    q=[B,Hq,T,D]、k/v=[B,Hkv,S,D]，B批、H头、T查询数、S键数、
    D头内维度。所有维度为正，Hq须为Hkv的整数倍；本实现要求V与K完全同形。
    三者同设备、同浮点dtype且有限；allowed为同设备bool，可广播到
    [B,Hq,T,S]，True=可见。backend为manual或sdpa，不使用dropout。
    返回dtype同q；手算分支半精度的点积、softmax、加权和先用FP32。
    空行读出为0，不返回概率或缓存，也不原地修改Q/K/V。
    """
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
    # [B,Hkv,S,D] -> [B,Hq,S,D]；相邻repeats个Q头共享同一个KV头。
    # repeat而非repeat_interleave会把组交错，形状对了但头的对应关系错了。
    kr, vr = (x.repeat_interleave(repeats, dim=1) for x in (k, v))
    if backend == "sdpa":
        return F.scaled_dot_product_attention(q, kr, vr, attn_mask=allowed, dropout_p=0.0)
    if backend != "manual":
        raise ValueError("backend must be manual or sdpa")
    # 局部转换helper：Tensor形状不变；先升精度再QK点积，避免升得太晚。
    work = lambda x: x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    scores = (work(q) @ work(kr).transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return (stable_masked_softmax(scores, allowed) @ work(vr)).to(q.dtype)


def rotate(x, positions, theta=10000.0):
    """用相邻偶/奇通道实现RoPE，输入输出均为[B,H,T,D]，不交换轴。

    B批、H注意力头、T序列位置、D头内通道；调用方传入浮点x且D为偶数。
    positions是一维非负位置[T]，可为整数或位置插值用的浮点数；函数将其
    搬到x.device并转计算dtype。theta须有限且>0，默认10000；每对通道j
    使用角速度theta^(-2j/D)，单位弧度/token。返回新Tensor同设备、同dtype。
    float64输入用float64三角函数，其余浮点输入用FP32计算后转回。
    与split-half实现的配对不同，不能不调整权重就互换；位置长度须与T一致。
    """
    if x.ndim != 4 or x.shape[-1] % 2 or theta <= 0 or not math.isfinite(theta):
        raise ValueError("rank 4, even D and finite theta > 0 required")
    if positions.ndim != 1 or len(positions) != x.shape[-2] or (positions < 0).any():
        raise ValueError("positions must be a nonnegative vector of length T")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv = theta ** (-torch.arange(0, x.shape[-1], 2, dtype=dtype, device=x.device) / x.shape[-1])
    # inv=[D/2]；[T,1]*[D/2] -> [T,D/2]，位置与每对角速度外积。
    # 如D=4、位置3：inv=[1,.01]，angles=[3,.03]弧度。
    angles = positions.to(device=x.device, dtype=dtype)[:, None] * inv
    # [1,1,T,D/2]在批B与头H广播；T必须对准倒数第二轴而不是头轴。
    c, s = angles.cos()[None, None], angles.sin()[None, None]
    # a/b均为[B,H,T,D/2]，分别取每对的偶/奇通道；不把前后半段配在一起。
    a, b = x[..., 0::2].to(dtype), x[..., 1::2].to(dtype)
    # 二维旋转(a cos-b sin, a sin+b cos)先stack成[B,H,T,D/2,2]，
    # 再只合并最后两轴恢复[B,H,T,D]，故相邻实/虚（偶/奇）顺序没有改变。
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2).to(x.dtype)


def cached_chunk(q, k, v, cache=None, backend="manual"):
    """追加一段尚未旋转的Q/K/V投影，返回(本段输出, 新KV缓存)。

    q=[B,Hq,T,D]、k/v=[B,Hkv,T,D]，dtype/头约束同attention；D为偶数。
    cache为None（前缀长度C=0），或同设备同dtype的(Krot,V)元组，
    两者均[B,Hkv,C,D]，旧K已经按绝对位置旋转、旧V未旋转。
    输出[B,Hq,T,D]；新缓存两项均[B,Hkv,C+T,D]，不原地改旧cache。
    backend转交attention；新位置必须用C..C+T-1，不能从0重启或再旋转旧K。
    不自动detach缓存，跨片段计算图会保留；推理时由外层关闭梯度。
    """
    offset = 0 if cache is None else cache[0].shape[-2]
    positions = torch.arange(offset, offset + q.shape[-2], device=q.device)
    q, k = rotate(q, positions), rotate(k, positions)
    if cache is not None:
        k, v = torch.cat((cache[0], k), dim=-2), torch.cat((cache[1], v), dim=-2)
    mask = visible_mask(q.shape[-2], k.shape[-2], offset).to(q.device)
    return attention(q, k, v, mask, backend), (k, v)


def demo():
    """无形参：种子17生成Q=[1,4,5,8]、KV=[1,2,5,8]双精度CPU样本。

    检查整段/3+2分块/SDPA一致，并展示巨大logits和全屏蔽行；设置全局种子
    与线程数1但不打印。返回dict含seed(int)、device(str)、offset_mask
    (2×5 int列表)、stable_probabilities(2×2 float列表)、cache_shape
    (4个int)、sdpa_max_abs_error与chunk_max_abs_error(两个float)。
    """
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
