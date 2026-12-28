"""逻辑缓存分类与固定 token 预算账；不是显存实测或吞吐预测。"""

import argparse
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class CacheTerm:
    """一个缓存类别；数量均为整数，字节不与bit混用。

    token 覆盖范围先按 window 截断，再按 compression 向上取整。
    shared=True 表示跨这些层只存一份，不能再乘层数。fixed_bytes 是每个
    实际副本的固定状态，与 token 历史无关；metadata_bytes 为每个槽附加字节。
    调用者必须明确哪些张量在该项内，不能用一项代替整模型的所有状态。
    """

    name: str
    layers: int
    bytes_per_slot: int = 0
    compression: int = 1
    window: int | None = None
    fixed_bytes: int = 0
    shared: bool = False
    metadata_bytes: int = 0


def cache_breakdown(tokens, concurrency, terms):
    """按真实类别求和；并发请求不共享可变历史，层间共享仅作用于单请求内。"""
    if not isinstance(tokens, int) or not isinstance(concurrency, int) or tokens < 0 or concurrency < 1:
        raise ValueError("tokens 为非负整数，并发为正整数")
    if len({term.name for term in terms}) != len(terms):
        raise ValueError("缓存类别名称不得重复，防止误覆盖账目")
    result = {}
    for term in terms:
        values = (term.layers, term.bytes_per_slot, term.fixed_bytes, term.metadata_bytes)
        if (any(not isinstance(v, int) or v < 0 for v in values) or
                not isinstance(term.compression, int) or term.compression < 1 or
                (term.window is not None and (not isinstance(term.window, int) or term.window < 1))):
            raise ValueError("层数/字节数非负整数，压缩与窗口为正整数")
        visible = min(tokens, term.window) if term.window is not None else tokens
        # 整数ceil不经浮点；余下1个token仍需完整的最后一个槽。
        slots = (visible + term.compression - 1) // term.compression
        copies = int(term.layers > 0) if term.shared else term.layers
        result[term.name] = concurrency * copies * (
            term.fixed_bytes + slots * (term.bytes_per_slot + term.metadata_bytes))
    return {"bytes_by_type": result, "total_bytes": sum(result.values()),
            "MiB": sum(result.values()) / 2**20, "GiB": sum(result.values()) / 2**30}


def attention_budget(total_tokens, sequence_length, hidden_width):
    """固定 D 个 token 的单层两次完整注意力 matmul 前向成本 4DSH。

    乘加按2 FLOPs记；QKᵀ、PV各占2DSH。这里按完整方阵计费，未利用
    因果三角形跳算，不含投影、FFN、反向或通信。实际分段剩余的短序列
    应单列，所以返回精确完整序列数/尾部，而不是把分数序列当成可执行batch。
    """
    if any(not isinstance(x, int) or x <= 0 for x in
           (total_tokens, sequence_length, hidden_width)):
        raise ValueError("token预算、序列长度与宽度必须为正整数")
    full, tail = divmod(total_tokens, sequence_length)
    exact = 4 * hidden_width * (full * sequence_length**2 + tail**2)
    return {"full_sequences": full, "tail_tokens": tail, "forward_flops": exact,
            "approx_4DSH": 4 * total_tokens * sequence_length * hidden_width}


def resource_case(case):
    if case == "v4":
        # 4倍/16倍与1KiB槽来自讲义的教学假设，不是CSA/HCA压缩器实现或真实层配置。
        terms = [CacheTerm("教学4倍层", 16, 1024, compression=4),
                 CacheTerm("教学16倍层", 16, 1024, compression=16)]
        output = cache_breakdown(65536, 1, terms)
        assert output["MiB"] == 320
        boundary = cache_breakdown(17, 1, terms)
        assert boundary["total_bytes"] == 16 * (5 + 2) * 1024
        return {**output, "T17_bytes": boundary["total_bytes"],
                "scope": "仅混合层压缩槽账；未实现CSA/HCA、mHC或质量评测"}
    if case == "v41":
        # 报告限定口径是全局常驻HBM KV；890不是单层每token大小，不能再乘层数。
        terms = [CacheTerm("报告口径全局KV", 1, 890, shared=True)]
        output = cache_breakdown(1_000_000, 1, terms)
        assert output["total_bytes"] == 890_000_000
        assert cache_breakdown(1_000_000, 3, terms)["total_bytes"] == 3 * output["total_bytes"]
        # 局部状态、权重与工作区必须另加；本例没有这些真实配置，不能伪造总显存。
        return {**output, "scope": "全局KV单项；未实现CED/CSA2或FP4；完整峰值未估计"}
    if case == "qwen3-next":
        terms = [CacheTerm("24个状态层", 24, fixed_bytes=2**20),
                 CacheTerm("8个历史注意力层", 8, 4096)]
        output = cache_breakdown(4096, 1, terms)
        longer = cache_breakdown(8192, 1, terms)
        assert output["MiB"] == 152 and longer["MiB"] == 280
        assert longer["bytes_by_type"]["24个状态层"] == 24 * 2**20
        return {**output, "double_length_MiB": longer["MiB"],
                "scope": "3:1结构与教学字节数；未复现Gated DeltaNet或完整Qwen3-Next"}
    if case == "llama3":
        short = attention_budget(2**20, 1024, 4096)
        long = attention_budget(2**20, 8192, 4096)
        assert short["full_sequences"] == 1024 and long["full_sequences"] == 128
        assert long["forward_flops"] == 8 * short["forward_flops"]
        return {"S1024": short, "S8192": long, "ratio": 8,
                "scope": "单层完整注意力成本，不等于训练时间；未进行长上下文继续预训练"}
    raise ValueError(case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["v4", "v41", "qwen3-next", "llama3"], required=True)
    case = parser.parse_args().case
    print(json.dumps({"case": case, **resource_case(case)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
