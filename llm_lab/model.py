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
    """模型结构配置；维度应为整数，构造后检查正值、整除与注意力后端。

    vocab_size为ID总数，dim为残差宽度D，layers为块数；heads=H、
    kv_heads=Hkv，头宽Dh=D/H必须为偶数。hidden_dim为SwiGLU中间宽度，
    rope_theta为正位置基数，attention选择manual或sdpa；不包含权重/缓存。
    """
    vocab_size: int = 256
    dim: int = 128
    layers: int = 2
    heads: int = 4
    kv_heads: int = 2
    hidden_dim: int = 352
    rope_theta: float = 10000.0
    attention: str = "sdpa"

    def __post_init__(self):
        """返回None；拒绝非正维度、不整除的分头、奇数头宽及未知注意力后端。"""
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
    """只归一化最后一轴的均方根；状态为可训练缩放weight=[dim]及eps。"""
    def __init__(self, dim, eps=1e-6):
        """按特征数dim建立初值全1的缩放参数；eps加在均方内以保护零向量。"""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        """浮点x=[...,dim] -> 同形Tensor；前缀轴各自归一化，不混批或位置。

        统计量[...,1]向特征轴广播；半精度先升FP32，归一化后转回x.dtype。
        最终乘weight时遵循PyTorch类型提升；常规调用把模块与x设为相同dtype。
        """
        # 低精度训练时统计量用 FP32；double 验证仍保留 double。
        # RMSNorm 只按最后一个特征维求均方，不像 LayerNorm 那样减去均值。
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def rope(x, positions, theta=10000.0):
    """模型实际使用的RoPE：浮点x=[B,H,T,D] -> 同形、同dtype的新Tensor。

    此函数D指头宽（模块级约定的Dh），B批、H头、T本次位置数。
    positions=[T]为绝对位置，同设备，可为整数或插值用浮点；theta为正基数。
    调用方ModelConfig保证头宽为偶数，Attention.forward保证位置对齐；
    这里不重复验证，也不会替调用方移动positions的设备。
    相邻通道(0,1)、(2,3)...构成平面，不是split-half布局；只旋转Q/K。
    """
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv_freq = theta ** (-torch.arange(0, x.size(-1), 2, device=x.device,
                                      dtype=dtype) / x.size(-1))
    # inv_freq=[D/2]，第j对速度theta^(-2j/D)，不是每个通道独立旋转。
    # [T,1]*[1,D/2] -> [T,D/2]；D=4、位置3时得到[3,.03]弧度。
    angles = positions.to(dtype)[:, None] * inv_freq[None, :]
    # [T,D/2] 扩成 [1,1,T,D/2]，在 batch 和 head 维广播。
    c, s = angles.cos()[None, None], angles.sin()[None, None]
    even, odd = x[..., 0::2].to(dtype), x[..., 1::2].to(dtype)
    # even/odd=[B,H,T,D/2]，对每对应用[[cos,-sin],[sin,cos]]。
    # stack先得[B,H,T,D/2,2]，flatten只合并末两轴还原[B,H,T,D]。
    # float64始终保留双精度；其他输入FP32计算后转回，避免半精度相位误差。
    return torch.stack((even * c - odd * s, even * s + odd * c), -1).flatten(-2).to(x.dtype)


def causal_mask(query_len, key_len, device, offset=0):
    """返回device上的bool[T,S]：T=query_len查询行、S=key_len键列。

    调用方传非负长度、offset为缓存长度C；key从0编号、query从C编号。
    True表示j<=C+i，可广播到[B,H,T,S]；不处理padding或不同样本的C。
    例如C=3,T=2,S=5时是[11110;11111]；函数本身不验证长度范围。
    """
    # 查询实际位置是 C+i。缓存时直接 tril([T,C+T]) 会误删有效前缀。
    q = torch.arange(query_len, device=device) + offset
    k = torch.arange(key_len, device=device)
    return k[None, :] <= q[:, None]


def manual_attention(q, k, v, mask):
    """显式实现 softmax(QK^T / sqrt(Dh) + mask)V，供数值/梯度对照。

    调用者保证每行至少有一个可见 key；TinyLM 的 causal_mask 保留自身位置。
    这与支持全屏蔽空行的 interview.foundations.attention_lab 契约不同：
    后者需要显式定义空行输出和梯度为零，不能直接交换两个参考实现。

    q=[B,H,T,Dh]、k=[B,H,S,Dh]、v=[B,H,S,Dv]为同设备浮点Tensor；
    mask为可广播到[B,H,T,S]的bool，True可见。返回[B,H,T,Dv]。
    此参考不主动升精度或展开GQA，调用方须先对齐头数；不返回概率矩阵。
    """
    # 独立分量点积的方差随 Dh 增长；除 sqrt(Dh) 而非 Dh，抑制 softmax 过早饱和。
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
    # 必须先遮分数再归一化；事后把概率清零会改变行和，也会丢失正确梯度。
    scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(-1) @ v


class Attention(nn.Module):
    """GQA自注意力层，保存Q/K/V/O四个无偏置投影及头宽，不持有请求缓存。

    配置D=dim、H=heads、Hkv=kv_heads；请求自己的紧凑缓存由forward传入传出，
    避免不同请求/层误用同一个全局状态。缓存K已做RoPE，V未旋转。
    """
    def __init__(self, config):
        """读取已校验的ModelConfig，建D→D的Q/O及D→Hkv*Dh的K/V权重。"""
        super().__init__()
        self.config = config
        d, h, kh = config.dim, config.heads, config.kv_heads
        self.head_dim = d // h
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kh * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, kh * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cache=None, use_cache=False):
        """x=[B,T,D]浮点表示 -> (输出[B,T,D], 新缓存或None)。

        cache为None或(Krot,V)两项[B,Hkv,C,Dh]，须与x设备/dtype相配。
        use_cache仅控制是否返回缓存，不控制是否读取旧cache；True时新缓存
        为[B,Hkv,C+T,Dh]两项。无padding/dropout，T为本次片段长度。
        """
        b, t, _ = x.shape
        c = self.config
        # [B,T,D]投影后先view为[B,T,H,Dh]，再transpose(1,2)
        # 才得到RoPE/SDPA需要的[B,H,T,Dh]；不能把这个中间布局误认成最终布局。
        # K/V同理但只有Hkv个头；因此rope_demo的轴约定确实是BHTD。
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
    """一个Pre-RMSNorm残差块：注意力跨位置读，SwiGLU逐位置加工。

    norm1/norm2各持有[D]缩放，attn管理投影；gate/up是D→F、down是F→D。
    本对象不持有历史KV，每次forward独立传递所在层的cache。
    """
    def __init__(self, config):
        """按ModelConfig构造两个归一化、一个注意力层及三个无偏置FFN投影。"""
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.dim), RMSNorm(config.dim)
        self.attn = Attention(config)
        self.gate = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.up = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.down = nn.Linear(config.hidden_dim, config.dim, bias=False)

    def forward(self, x, cache=None, use_cache=False):
        """x=[B,T,D] -> (同形残差输出, KV缓存或None)，缓存契约同Attention。

        gate/up将归一化后的z投到[B,T,F]，逐元素相乘后down还原[B,T,D]，
        因而可以加回残差；SiLU门能为负，并非[0,1]概率门。
        """
        # Pre-Norm：两个子层先归一化，再把各自输出加回残差流。
        y, new_cache = self.attn(self.norm1(x), cache, use_cache)
        x = x + y
        z = self.norm2(x)
        # SwiGLU 的 gate/up 同时扩宽，逐元素相乘后由 down 投影回 D。
        return x + self.down(F.silu(self.gate(z)) * self.up(z)), new_cache


class TinyLM(nn.Module):
    """教学解码模型：embedding、layers个独立Block、末端RMSNorm和词表头。

    输入嵌入与输出头未绑权，无dropout；构造时随机初始化权重，会消耗torch RNG。
    模型不在内部留存KV，forward返回的逐层列表由调用方绑定到具体请求。
    """
    def __init__(self, config=None):
        """config可为None（采用ModelConfig默认值）；建立参数并执行正态初始化。"""
        super().__init__()
        self.config = config or ModelConfig()
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.dim)
        self.blocks = nn.ModuleList([Block(self.config) for _ in range(self.config.layers)])
        self.norm = RMSNorm(self.config.dim)
        self.lm_head = nn.Linear(self.config.dim, self.config.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        """供Module.apply逐子模块调用；只将Linear/Embedding权重原地设为N(0,.02²)。"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens, cache=None, use_cache=False):
        """tokens为long[B,T]、值域[0,vocab_size)，返回(logits, cache或None)。

        logits为浮点[B,T,vocab_size]，第i项预测下一个token，本函数不shift标签。
        cache为None或长度layers的列表，每项(Krot,V)=[B,Hkv,C,Dh]×2；
        启用缓存时返回同样层数、长度C+T的新列表，不原地改旧缓存。
        不计算loss、不采样、不更新参数；是否构图由外层grad模式决定。
        """
        # tokens 为 [B,T] 的整数ID；预测位置 i 的 logits 对应下一 token。
        x = self.embedding(tokens)
        next_cache = []
        for i, block in enumerate(self.blocks):
            # 每一层有独立的 KV cache，不能将不同层的键值混用。
            x, layer_cache = block(x, None if cache is None else cache[i], use_cache)
            next_cache.append(layer_cache)
        return self.lm_head(self.norm(x)), next_cache if use_cache else None


class LoRALinear(nn.Module):
    """冻结base线性层，另存可训练a/b与标量scale，不直接合并进基座权重。

    PyTorch权重布局为[out,in]；ΔW=(alpha/rank)·B·A，rank远小于输入/输出宽度
    时才节约可训练参数；本类不包含dropout或偏置适配。
    """
    def __init__(self, base, rank=8, alpha=16):
        """冻结已有nn.Linear base；新A=[r,in]随机、B=[out,r]全0，scale=alpha/r。

        r=rank须由调用方保证为正；参数在base设备上构造，dtype用torch默认值，
        非默认精度模型应再统一转换模块dtype。此构造会改变base.requires_grad。
        """
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        # B 初始为0，替换后的前向与基座完全相同；第一步主要更新 B。
        self.scale = alpha / rank

    def forward(self, x):
        """x=[...,in] -> [...,out]；基座输出加低秩支路，不改写基座权重。

        x Aᵀ先变[...,r]，再乘Bᵀ到[...,out]；初始B=0所以输出与base相同。
        """
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


def add_lora(model, rank=8, alpha=16, targets=("q_proj", "v_proj")):
    """原地冻结model并按子模块名替换目标Linear，返回同一个model对象。

    targets为名称序列、rank为正秩、alpha决定支路缩放；只有新A/B可训练。
    rank非法或没有匹配时抛ValueError；无匹配时冻结操作已经发生，非事务式回滚。
    """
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
    """把TinyLM配置字典与state_dict写入path（覆盖同名文件），返回None。

    不保存优化器、RNG或KV缓存；此基础格式也不自动记录LoRA rank/targets。
    """
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)


def load_model(path, device="cpu"):
    """读取本项目检查点并返回device上的TinyLM，保持默认train模式。

    path文件须含config/model字段；可选lora_rank/lora_targets用于先重建适配器再装权重。
    torch.load仅加载weights_only允许的数据，错误格式/形状仍报错；不读取KV缓存。
    建模时会消耗RNG，加载后参数由检查点覆盖，不自动调用eval或禁用梯度。
    """
    # map_location 允许在 CPU/其他 GPU 上恢复；先建结构，再加载权重。
    value = torch.load(path, map_location=device, weights_only=True)
    model = TinyLM(ModelConfig(**value["config"])).to(device)
    if value.get("lora_rank"):
        add_lora(model, rank=value["lora_rank"], alpha=2 * value["lora_rank"],
                 targets=tuple(value.get("lora_targets", ["q_proj", "v_proj"])))
    model.load_state_dict(value["model"])
    return model
