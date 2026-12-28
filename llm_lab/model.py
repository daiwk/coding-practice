"""B1/B2/B7：Pre-RMSNorm + RoPE + GQA + SwiGLU，支持增量 KV cache。

形状约定：B=batch，T=本次输入长度，C=已缓存长度，H=查询头数，
Hkv=KV头数，D=model dim，Dh=D/H。训练输出 [B,T,vocab]，
每层缓存只保存 [B,Hkv,C,Dh] 的 K/V，不保存注意力分数矩阵。
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 256
    dim: int = 128
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    hidden_dim: int = 352
    rope_theta: float = 10000.0
    attention: str = "sdpa"

    def __post_init__(self):
        # GQA 将多个 Q 头分为一组，共用一个 KV 头；两级切分都必须整除。
        if min(self.vocab_size, self.dim, self.layers, self.heads,
               self.kv_heads, self.hidden_dim) <= 0:
            raise ValueError("模型维度必须为正")
        if self.dim % self.heads or self.heads % self.kv_heads:
            raise ValueError("dim 必须能被 heads 整除，heads 必须能被 kv_heads 整除")
        if (self.dim // self.heads) % 2 or self.rope_theta <= 0:
            raise ValueError("RoPE 头维必须为偶数且 theta > 0")
        if self.attention not in ("manual", "sdpa"):
            raise ValueError("attention 必须为 manual 或 sdpa")


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # 低精度训练时统计量用 FP32；double 验证仍保留 double。
        # RMSNorm 只按最后一个特征维求均方，不像 LayerNorm 那样减去均值。
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def rope(x, positions, theta=10000.0):
    """x: [B,H,T,D]；相邻的两个通道构成一个旋转平面。"""
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv_freq = theta ** (-torch.arange(0, x.size(-1), 2, device=x.device,
                                      dtype=dtype) / x.size(-1))
    angles = positions.to(dtype)[:, None] * inv_freq[None, :]
    # [T,D/2] 扩成 [1,1,T,D/2]，在 batch 和 head 维广播。
    c, s = angles.cos()[None, None], angles.sin()[None, None]
    even, odd = x[..., 0::2].to(dtype), x[..., 1::2].to(dtype)
    # 对每一对通道应用 [[cos,-sin],[sin,cos]]，最后还原原始通道顺序。
    return torch.stack((even * c - odd * s, even * s + odd * c), -1).flatten(-2).to(x.dtype)


def causal_mask(query_len, key_len, device, offset=0):
    """缓存后的查询 i 可以读取 j <= offset+i；True 表示可见。"""
    # 查询实际位置是 C+i。缓存时直接 tril([T,C+T]) 会误删有效前缀。
    q = torch.arange(query_len, device=device) + offset
    k = torch.arange(key_len, device=device)
    return k[None, :] <= q[:, None]


def manual_attention(q, k, v, mask):
    """显式实现 softmax(QK^T / sqrt(Dh) + mask)V，供数值/梯度对照。

    调用者保证每行至少有一个可见 key；TinyLM 的 causal_mask 保留自身位置。
    这与支持全屏蔽空行的 interview.foundations.attention_lab 契约不同：
    后者需要显式定义空行输出和梯度为零，不能直接交换两个参考实现。
    """
    # 独立分量点积的方差随 Dh 增长；除 sqrt(Dh) 而非 Dh，抑制 softmax 过早饱和。
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
    # 必须先遮分数再归一化；事后把概率清零会改变行和，也会丢失正确梯度。
    scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(-1) @ v


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d, h, kh = config.dim, config.heads, config.kv_heads
        self.head_dim = d // h
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kh * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, kh * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cache=None, use_cache=False):
        b, t, _ = x.shape
        c = self.config
        # Linear 后先拆出头维，再交换 T/H；Q 有 H 个头，K/V 仅有 Hkv 个头。
        q = self.q_proj(x).view(b, t, c.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, c.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, c.kv_heads, self.head_dim).transpose(1, 2)
        offset = 0 if cache is None else cache[0].size(2)
        # RoPE 使用绝对 token 位置；增量解码必须从旧缓存末尾继续旋转。
        positions = torch.arange(offset, offset + t, device=x.device)
        q, k = rope(q, positions, c.rope_theta), rope(k, positions, c.rope_theta)
        if cache is not None:
            # 旧 K 已在写入时旋转，不能再次做 RoPE；只追加本次旋转后的 K。
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        # 保存紧凑 KV，扩展只服务于计算。生产 GQA 内核可避免 repeat 的临时开销。
        new_cache = (k, v) if use_cache else None
        repeats = c.heads // c.kv_heads
        kr, vr = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
        if c.attention == "manual":
            mask = causal_mask(t, k.size(2), x.device, offset)
            y = manual_attention(q, kr, vr, mask)
        elif cache is None:
            # 方形 prefill 用原生 causal 路径；SDPA 由 PyTorch 选择实际内核。
            y = F.scaled_dot_product_attention(q, kr, vr, is_causal=True)
        else:
            # 非方形 cache attention 显式传 mask，避免 SDPA 的左上角因果对齐。
            mask = causal_mask(t, k.size(2), x.device, offset)
            y = F.scaled_dot_product_attention(q, kr, vr, attn_mask=mask)
        # [B,H,T,Dh] → [B,T,D]，o_proj 混合各个头的读出结果。
        return self.o_proj(y.transpose(1, 2).reshape(b, t, c.dim)), new_cache


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.dim), RMSNorm(config.dim)
        self.attn = Attention(config)
        self.gate = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.up = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.down = nn.Linear(config.hidden_dim, config.dim, bias=False)

    def forward(self, x, cache=None, use_cache=False):
        # Pre-Norm：两个子层先归一化，再把各自输出加回残差流。
        y, new_cache = self.attn(self.norm1(x), cache, use_cache)
        x = x + y
        z = self.norm2(x)
        # SwiGLU 的 gate/up 同时扩宽，逐元素相乘后由 down 投影回 D。
        return x + self.down(F.silu(self.gate(z)) * self.up(z)), new_cache


class TinyLM(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.dim)
        self.blocks = nn.ModuleList([Block(self.config) for _ in range(self.config.layers)])
        self.norm = RMSNorm(self.config.dim)
        self.lm_head = nn.Linear(self.config.dim, self.config.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens, cache=None, use_cache=False):
        # tokens 为 [B,T] 的整数ID；预测位置 i 的 logits 对应下一 token。
        x = self.embedding(tokens)
        next_cache = []
        for i, block in enumerate(self.blocks):
            # 每一层有独立的 KV cache，不能将不同层的键值混用。
            x, layer_cache = block(x, None if cache is None else cache[i], use_cache)
            next_cache.append(layer_cache)
        return self.lm_head(self.norm(x)), next_cache if use_cache else None


class LoRALinear(nn.Module):
    """PyTorch权重布局为 [out,in]；ΔW=(alpha/rank)·B·A。"""
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        # B 初始为0，替换后的前向与基座完全相同；第一步主要更新 B。
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


def add_lora(model, rank=8, alpha=16, targets=("q_proj", "v_proj")):
    if rank <= 0:
        raise ValueError("rank > 0")
    # 先冻结所有基座参数；新建 A/B 参数默认可训练。
    model.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank, alpha))
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("LoRA 没有匹配任何模块")
    return model


def save_model(path, model):
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)


def load_model(path, device="cpu"):
    # map_location 允许在 CPU/其他 GPU 上恢复；先建结构，再加载权重。
    value = torch.load(path, map_location=device, weights_only=True)
    model = TinyLM(ModelConfig(**value["config"])).to(device)
    if value.get("lora_rank"):
        add_lora(model, rank=value["lora_rank"], alpha=2 * value["lora_rank"],
                 targets=tuple(value.get("lora_targets", ["q_proj", "v_proj"])))
    model.load_state_dict(value["model"])
    return model
