"""V2 的内容潜缓存等价式、V3.2 的两阶段读取、Gemma 3 的窗口回收。

MLA 只隔离线性内容投影，不含解耦 RoPE/多头/训练；DSA 用手工索引分数，
不是 Lightning Indexer；Gemma 只复现一层滑窗读取及5:1教学缓存账。
"""

import argparse
import json
import math

import torch

from llm_lab.model import manual_attention
from llm_lab.moe import ToyMoE
from .resources import CacheTerm, cache_breakdown


def latent_attention(query, latent, up_key, up_value):
    """query=[Q,Dk], latent=[T,C], up_key=[C,Dk], up_value=[C,Dv]。

    通常先恢复 K=C@Uk, V=C@Uv；结合律允许把 Uk 吸收到查询侧、Uv 移到
    加权求和之后，从而历史只保存 C。缩放因子仍取原始键宽 sqrt(Dk)，
    不能误换成 sqrt(C)。此恒等式只覆盖内容路径，不是完整 MLA 前向。
    """
    if (query.ndim != 2 or latent.ndim != 2 or up_key.ndim != 2 or up_value.ndim != 2 or
            latent.shape[0] == 0 or latent.shape[1] != up_key.shape[0] or
            latent.shape[1] != up_value.shape[0] or query.shape[1] != up_key.shape[1]):
        raise ValueError("Q/K/V内容潜维或键维不匹配，历史不能为空")
    projected_query = query @ up_key.T  # [Q,C]；这里不是直接拿潜维查询代替原查询。
    weights = (projected_query @ latent.T / math.sqrt(query.shape[-1])).softmax(-1)
    return (weights @ latent) @ up_value


def indexed_attention(query, keys, values, index_scores, k, visible):
    """单查询两阶段读取；先因果过滤索引，再 gather KV 做精细注意力。

    index_scores=[T] 是外部输入的低成本分数。visible 是可见历史长度；
    必须在 top-k 前遮住未来，否则未来的高分会挤走合法候选。返回选中位置
    以便测证据召回，而不是只看候选数量。未实现索引器训练或GPU稀疏内核。
    """
    if (keys.ndim != 2 or values.ndim != 2 or query.ndim != 1 or
            keys.shape[0] != values.shape[0] or query.numel() != keys.shape[1] or
            index_scores.shape != (keys.shape[0],) or not 1 <= visible <= keys.shape[0] or
            not 1 <= k <= visible):
        raise ValueError("输入形状不符或候选数超过可见历史")
    # 稳定排序使平局按位置先后固定，不把隐藏的硬件topk平局规则当实验变量。
    selected = torch.argsort(index_scores[:visible], descending=True, stable=True)[:k]
    weights = (keys[selected] @ query / math.sqrt(query.numel())).softmax(0)
    return weights @ values[selected], selected


class WindowCache:
    """固定容量环形缓存，逐token写入；实际存储不随已读长度增长。

    只用于无梯度解码；必须与绝对位置一并保存。仅缩短attention mask却保留
    全长K/V没有此内存上界。覆盖最旧槽后，读取时恢复时间顺序，避免把存储
    槽位当成RoPE等位置编码的绝对下标。
    """

    def __init__(self, capacity, key_width, value_width, dtype=torch.float64):
        if any(not isinstance(x, int) or x <= 0 for x in (capacity, key_width, value_width)):
            raise ValueError("容量与键值宽度均为正整数")
        self.capacity = capacity
        self.keys = torch.empty(capacity, key_width, dtype=dtype)
        self.values = torch.empty(capacity, value_width, dtype=dtype)
        self.seen = 0

    def append(self, key, value):
        if key.shape != self.keys.shape[1:] or value.shape != self.values.shape[1:]:
            raise ValueError("每次写入一个key/value向量")
        if key.requires_grad or value.requires_grad:
            raise ValueError("WindowCache仅用于无梯度解码")
        slot = self.seen % self.capacity
        self.keys[slot].copy_(key)
        self.values[slot].copy_(value)
        self.seen += 1

    def read(self):
        if self.seen == 0:
            raise ValueError("空缓存不能做softmax")
        positions = torch.arange(max(0, self.seen - self.capacity), self.seen)
        slots = positions % self.capacity
        return self.keys[slots], self.values[slots], positions


def mla_case():
    generator = torch.Generator().manual_seed(17)
    q, c, uk, uv = [torch.randn(*shape, generator=generator, dtype=torch.float64)
                    for shape in [(2, 6), (7, 3), (3, 6), (3, 5)]]
    reference = manual_attention(q, c @ uk, c @ uv, torch.ones(2, 7, dtype=torch.bool))
    absorbed = latent_attention(q, c, uk, uv)
    torch.testing.assert_close(absorbed, reference, atol=1e-12, rtol=1e-12)
    # 复用旧MoE真实派发/聚合，不重新写同一份专家算法；这里只验证专家数和缓存账独立。
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        moe = ToyMoE(dim=4, experts=8, topk=2, capacity_factor=8)
    x = torch.randn(3, 4, generator=generator)
    y, _, stats = moe(x)
    assert y.shape == x.shape and sum(stats["accepted_routes"]) == 6
    bytes_per_token = (512 + 64) * 2
    assert bytes_per_token == 1152
    return {"content_absorption_max_error": (absorbed - reference).abs().max().item(),
            "selected_routes": sum(stats["assigned_routes"]), "expert_fraction": 2 / 8,
            "teaching_MLA_bytes_per_token_per_layer": bytes_per_token,
            "T4096_MiB_per_layer": bytes_per_token * 4096 / 2**20,
            "scope": "内容恒等式+旧MoE；不含MLA位置路径、共享专家或跨卡通信"}


def sparse_case():
    query = torch.tensor([1.0, 0.0], dtype=torch.float64)
    keys = torch.tensor([[0., 0.], [0., 0.], [12., 0.], [100., 0.]], dtype=torch.float64)
    values = torch.tensor([[0.], [0.], [1.], [-100.]], dtype=torch.float64)
    good = torch.tensor([0., 1., 3., 100.], dtype=torch.float64)
    bad = torch.tensor([3., 2., 0., 100.], dtype=torch.float64)
    answer, positions = indexed_attention(query, keys, values, good, 1, 3)
    missed, wrong_positions = indexed_attention(query, keys, values, bad, 1, 3)
    full, _ = indexed_attention(query, keys, values, good, 3, 3)
    dense = manual_attention(query[None], keys[:3], values[:3], torch.ones(1, 3, dtype=torch.bool))
    torch.testing.assert_close(full, dense.squeeze(0))
    assert answer.item() == 1 and missed.item() == 0
    assert positions.tolist() == [2] and wrong_positions.tolist() == [0]
    index_cost, heavy_cost = .05 * 32768, 2048
    return {"good_index_positions": positions.tolist(), "good_output": answer.tolist(),
            "bad_index_output": missed.tolist(), "dense_output": full.tolist(),
            "index_cost_units": index_cost, "heavy_cost_units": heavy_cost,
            "total_cost_units": index_cost + heavy_cost,
            "dense_over_two_stage": 32768 / (index_cost + heavy_cost),
            "scope": "手工索引分数隔离选择错误；抽象成本不是DSA实测加速"}


def window_case():
    generator = torch.Generator().manual_seed(17)
    q, k, v = [torch.randn(9, 4, generator=generator, dtype=torch.float64) for _ in range(3)]
    cache = WindowCache(3, 4, 4)
    pointer = cache.keys.data_ptr()
    errors = []
    for t in range(9):
        cache.append(k[t], v[t])
        retained_k, retained_v, positions = cache.read()
        actual = manual_attention(q[t:t+1], retained_k, retained_v,
                                  torch.ones(1, len(positions), dtype=torch.bool))
        valid = (torch.arange(9) <= t) & (torch.arange(9) >= t - 2)
        expected = manual_attention(q[t:t+1], k, v, valid[None])
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        assert positions.tolist() == list(range(max(0, t - 2), t + 1))
        errors.append((actual - expected).abs().max().item())
    assert cache.keys.data_ptr() == pointer and cache.keys.numel() == 12
    mixed = cache_breakdown(8192, 1, [CacheTerm("局部", 5, 1024, window=1024),
                                     CacheTerm("全局", 1, 1024)])
    assert mixed["MiB"] == 13
    return {"window": 3, "final_positions": cache.read()[2].tolist(),
            "max_error": max(errors), "physical_key_elements": cache.keys.numel(),
            "six_layer_teaching_MiB": mixed["MiB"], "all_global_MiB": 48,
            "scope": "单层滑窗真实回收；5:1字节账为教学值，不含Gemma视觉及完整网络"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["mla", "sparse", "window"], required=True)
    case = parser.parse_args().case
    # 仅在命令入口限制小矩阵线程数，不在导入时改全局设置。
    torch.set_num_threads(1)
    print(json.dumps({"case": case, **{"mla": mla_case, "sparse": sparse_case,
                      "window": window_case}[case]()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
