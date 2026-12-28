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

    name作为结果字典键须在同批唯一，layers是使用此类缓存的层数；
    bytes_per_slot只计数据载荷，metadata_bytes另计每槽元数据。
    compression=1不压缩，window=None不截断。对象不可变，构造时只保存
    字段，数值合法性由cache_breakdown校验；这里并未分配真正的KV张量。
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
    """汇总逻辑缓存；并发请求不共享可变历史，层间共享仅作用于单请求内。

    tokens为每请求历史长度的非负整数，concurrency为等长并发请求正整数，
    terms是可重复遍历且支持len的CacheTerm序列。名称重复、负字节数、
    非正窗口/压缩因子等抛ValueError。返回dict：bytes_by_type映射类别名
    到整数字节数，total_bytes为总字节数，MiB/GiB分别除2**20/2**30得到float。
    例如2层、每槽10字节、压缩4、历史5需2×ceil(5/4)×10=40字节。
    只做计算，不分配缓存、不修改terms，也不是包含模型权重的实测显存。
    """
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
        # shared只消掉层数的重复；仍乘concurrency。fixed_bytes即使tokens=0
        # 也按每副本保留；layers=0则不凭shared凭空造出一份缓存。
        result[term.name] = concurrency * copies * (
            term.fixed_bytes + slots * (term.bytes_per_slot + term.metadata_bytes))
    return {"bytes_by_type": result, "total_bytes": sum(result.values()),
            "MiB": sum(result.values()) / 2**20, "GiB": sum(result.values()) / 2**30}


def attention_budget(total_tokens, sequence_length, hidden_width):
    """固定 D 个 token 的单层两次完整注意力 matmul 前向成本 4DSH。

    乘加按2 FLOPs记；QKᵀ、PV各占2DSH。这里按完整方阵计费，未利用
    因果三角形跳算，不含投影、FFN、反向或通信。实际分段剩余的短序列
    应单列，所以返回精确完整序列数/尾部，而不是把分数序列当成可执行batch。

    三个参数均为正整数：D=总token数，S=满序列长度，H=所有查询头合计宽度。
    返回dict[int]，full_sequences为D//S，tail_tokens为D%S，
    forward_flops对短尾块单独算4H*tail²；approx_4DSH按连续近似4DSH计。
    比如D=10,S=4,H=2产生2条满序列和2-token尾块，前者精算为288 FLOPs。
    不执行注意力matmul、不测时间、不产生文件。
    """
    if any(not isinstance(x, int) or x <= 0 for x in
           (total_tokens, sequence_length, hidden_width)):
        raise ValueError("token预算、序列长度与宽度必须为正整数")
    full, tail = divmod(total_tokens, sequence_length)
    exact = 4 * hidden_width * (full * sequence_length**2 + tail**2)
    return {"full_sequences": full, "tail_tokens": tail, "forward_flops": exact,
            "approx_4DSH": 4 * total_tokens * sequence_length * hidden_width}


def resource_case(case):
    """按case字符串选固定教学账，返回带scope的可JSON序列化字典，不打印。

    v4返回320MiB分类账及T17_bytes取整反例；v41仅计百万token全局KV项；
    qwen3-next另返回长度翻倍后的MiB。前三者沿用cache_breakdown字段。
    llama3返回S1024/S8192两个attention_budget子字典及ratio=8。
    未知case抛ValueError；无输入张量，不验证模型质量或真实内存布局。
    """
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
    """解析必填--case，打印对应资源账JSON；无写盘副作用，正常返回None。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["v4", "v41", "qwen3-next", "llama3"], required=True)
    case = parser.parse_args().case
    print(json.dumps({"case": case, **resource_case(case)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
