"""GPU 机制的 CPU 参考：验证数值和访问布局，不把 CPU 时间冒充 GPU 性能。"""
import argparse
import json
import math
from collections import defaultdict

import torch


def roofline(flops, traffic_bytes, peak_flops_s, bandwidth_bytes_s):
    """用四个有限正标量求理想吞吐边界，非法值抛 ValueError。

    flops 是一次工作总浮点操作数，FMA计2；traffic_bytes 是该工作在HBM的
    总读写B，不是权重文件大小；peak_flops_s 与 bandwidth_bytes_s 分别为
    对应精度峰值FLOP/s、HBM带宽B/s。返回字典：intensity_flop_per_byte
    为强度FLOP/B，lower_bound_s 为耗时下界秒，upper_bound_flops_s 为吞吐上界。
    比如1e12 FLOP、20e9 B在600e12 FLOP/s、3e12 B/s下最多150e12 FLOP/s。
    """
    if not all(math.isfinite(x) and x > 0 for x in
               (flops, traffic_bytes, peak_flops_s, bandwidth_bytes_s)):
        raise ValueError("工作量、流量、算力和带宽须为有限正数")
    compute = flops / peak_flops_s
    transfer = traffic_bytes / bandwidth_bytes_s
    return {"intensity_flop_per_byte": flops / traffic_bytes,
            "lower_bound_s": max(compute, transfer),
            "upper_bound_flops_s": flops / max(compute, transfer)}


def occupancy(threads, registers, shared_bytes, *, sm_registers=65536,
              sm_shared=65536, sm_threads=2048, sm_warps=64, sm_blocks=32):
    """简化资源装箱，非 CUDA occupancy API。忽略寄存器分配粒度、SM 分区。

    一个 block 的最后一个不满 warp 仍占一个 warp 槽位；不能只除线程数。
    registers 是每线程 32-bit 寄存器个数，shared_bytes 是每 block 字节数。
    threads 是正整数block线程数，shared_bytes 可为0；sm_* 指单SM资源上限：
    寄存器个数、共享B、线程数、warp数和block数。返回(block驻留数,占用率)，
    资源装不下一个block时返回(0,0)，而不是报OOM或预测实际执行速度。
    """
    if threads <= 0 or registers <= 0 or shared_bytes < 0:
        raise ValueError("线程/寄存器须正，shared 不得负")
    warps = math.ceil(threads / 32)
    limits = [sm_threads // threads, sm_warps // warps,
              sm_registers // (registers * threads), sm_blocks]
    if shared_bytes:
        limits.append(sm_shared // shared_bytes)
    blocks = min(limits)
    return blocks, blocks * warps / sm_warps


def access_layout(word_addresses):
    """一 warp 读取 32-bit word 的模型：32 B sector，32 个 4 B bank。

    shared 同地址广播只服务一次；同 bank 的不同 word 才冲突。
    sector 是全局内存模型，bank 是共享内存模型，二者不能混成一个指标。
    word_addresses 为非空非负整数列表，元素是word下标，不是字节地址；通常32项，
    函数不强制长度32。返回(覆盖sector个数,单bank不同word最大个数)两个整数。
    [0]*32只读同一word，可广播，因此bank重数是1而非32；空/负地址抛 ValueError。
    """
    if not word_addresses or any(a < 0 for a in word_addresses):
        raise ValueError("需要非负 word 地址")
    sectors = {a * 4 // 32 for a in word_addresses}
    banks = defaultdict(set)
    for a in word_addresses:
        banks[a % 32].add(a)
    return len(sectors), max(map(len, banks.values()))


def tiled_gemm(a, b, tile=3):
    """A[M,K] @ B[K,N]；每输出 tile 沿 K 累积，边缘块无需整除。

    返回模型化的 A/B 读入元素数：假设每个输出 tile 内的 A/B 小块只读一次。
    CPU 切片可能共享存储，实际 CPU/GPU 缓存流量均不能由这个计数推出。
    a/b 为同设备同浮点dtype的二维张量，M/N为输出行列，K为公共归约维；
    tile 为正整数，各维不必整除它。返回(out[M,N], reads整数)，out沿用a的
    dtype/device，reads只数A/B输入元素，不含C写出。示例[7,9]@[9,5]输出[7,5]。
    """
    if tile <= 0 or a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("tile 须正且矩阵归约维须匹配")
    m, k = a.shape
    n = b.shape[1]
    out = a.new_zeros((m, n))
    reads = 0
    for i in range(0, m, tile):
        for j in range(0, n, tile):
            for z in range(0, k, tile):
                aa, bb = a[i:i+tile, z:z+tile], b[z:z+tile, j:j+tile]
                # 尾块实际宽度记作 mt/nt/kt：[mt,kt]@[kt,nt] -> [mt,nt]。
                # 一个输出块必须累加所有K段；写成“=”会只留下最后一段贡献。
                out[i:i+tile, j:j+tile] += aa @ bb
                reads += aa.numel() + bb.numel()
    return out, reads


def fusion_reference(x):
    """三次逐元素 x+1、平方、ReLU 的真实计算和标量融合参考。

    PyTorch eager 表达式也会创建中间张量，不能称为已融合 kernel。
    标量循环仅说明局部中间量可不写入整张量；流量为无缓存/无 spill 模型。
    x 是一维CPU浮点张量[N]；返回(eager[N],流量字典)，张量保持dtype，
    separate_model_bytes/fused_model_bytes 是三次读写/一次读写的模型B数。
    标量路径用tolist构建CPU对照并断言一致，不是任意设备的融合算子接口。
    """
    first = x + 1
    second = first.square()
    eager = second.relu()
    fused_reference = torch.tensor([max((v + 1) ** 2, 0) for v in x.tolist()], dtype=x.dtype)
    torch.testing.assert_close(eager, fused_reference)
    nbytes = x.numel() * x.element_size()
    return eager, {"separate_model_bytes": 6 * nbytes, "fused_model_bytes": 2 * nbytes}


def online_attention(q, k, v, block=3, *, causal=False, q_start=0,
                     block_order=None, threshold_bits=0):
    """单头 Q[Tq,D]、K[Tk,D]、V[Tk,Dv] 的精确算法 CPU 参考。

    不物化整个 Tq×Tk 分数表，只保留每行基准 a、指数和 l、加权和 u。
    用 exp2，因此分数必须乘 log2(e)。threshold_bits>0 模拟 FA4 延迟
    重缩放这一项原理，不实现 Blackwell TMEM、软件指数近似或 GPU kernel。
    q_start 是本地 Q 在全局序列的起点，CP 因果 mask 必须用全局位置。
    三个入参是CPU同浮点dtype二维张量；Tq/Tk为query/key数，D>0为Q/K头宽，
    Dv为value宽，Tk非零。block为正整数KV块长；block_order可给所有块的
    起始下标排列，必须完整且不重复；causal=False不作位置屏蔽。
    threshold_bits限[0,32]，0表示每遇更大最大值都修正，8允许基准落后8bit。
    返回(output[Tq,Dv], corrections整数)，后者是各行非首次重缩放次数之和，
    不是块数；非法布局或某行最终无可见key抛 ValueError。
    """
    if (block <= 0 or threshold_bits < 0 or not math.isfinite(threshold_bits)
            or threshold_bits > 32 or q_start < 0):
        raise ValueError("block 须正，阈值限 [0,32] bit，q_start 非负")
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2 or q.shape[1] != k.shape[1] or k.shape[0] != v.shape[0] or not k.shape[0]:
        raise ValueError("Q/K/V 形状不匹配或 KV 为空")
    starts = list(range(0, len(k), block))
    order = starts if block_order is None else list(block_order)
    if sorted(order) != starts:
        raise ValueError("每个 KV 块必须且只能访问一次")
    a = q.new_full((len(q),), -torch.inf)
    denom = q.new_zeros(len(q))
    numer = q.new_zeros((len(q), v.shape[1]))
    # a/denom为[Tq]；numer为[Tq,Dv]。不存全局[Tq,Tk]分数矩阵。
    corrections = 0
    for start in order:
        end = min(start + block, len(k))
        scores = (q @ k[start:end].T) * (math.log2(math.e) / math.sqrt(q.shape[1]))
        # 当前实际块长B<=block：scores[Tq,B]。转置只交换K块的序列/通道两维。
        if causal:
            # [1,B]的key绝对位置 <= [Tq,1]的query绝对位置，广播成[Tq,B]。
            # True为可见，masked_fill取反填-inf，让不可见项的exp权重恰为0。
            visible = torch.arange(start, end)[None, :] <= (torch.arange(len(q)) + q_start)[:, None]
            scores = scores.masked_fill(~visible, -torch.inf)
        b = scores.max(dim=1).values
        # 判断相对实际保留的 a，而非上一个块的最大值；连续小涨幅也会累积。
        change = torch.isfinite(b) & (~torch.isfinite(a) | (b - a > threshold_bits))
        new_a = torch.where(change, b, a)
        corrections += int((change & torch.isfinite(a)).sum())
        # 某行当前块可能全被 mask。用临时安全基准避免 -inf-(-inf) 产生 NaN。
        safe = torch.where(torch.isfinite(new_a), new_a, torch.zeros_like(new_a))
        alpha = torch.where(torch.isfinite(a), torch.exp2(a - safe), torch.zeros_like(a))
        p = torch.exp2(scores - safe[:, None])
        # p[Tq,B]沿key轴求和得到[Tq]；p@V块[B,Dv]得到[Tq,Dv]。
        # alpha[Tq]须给分子加[:,None]才沿value通道广播；分子分母要同时换刻度。
        denom = denom * alpha + p.sum(dim=1)
        numer = numer * alpha[:, None] + p @ v[start:end]
        a = new_a
    if (denom == 0).any():
        raise ValueError("至少一个 query 无可见 key")
    return numer / denom[:, None], corrections


def dense_attention(q, k, v, causal=False, q_start=0):
    """小输入对照：CPU同dtype的q[Tq,D]、k[Tk,D]、v[Tk,Dv] -> [Tq,Dv]。

    参数位置语义同online_attention，但直接物化[Tq,Tk]分数；softmax沿最后的
    key轴归一化，每个query混合所有可见value。causal按q_start偏移屏蔽未来，
    不校验形状/全屏蔽行，调用者须保证匹配且每行至少有一个可见key。
    """
    scores = q @ k.T / math.sqrt(q.shape[1])
    if causal:
        mask = torch.arange(len(k))[None, :] > (torch.arange(len(q)) + q_start)[:, None]
        scores = scores.masked_fill(mask, -torch.inf)
    return scores.softmax(dim=-1) @ v


def run(case):
    """运行固定输入的CPU断言演示，返回可JSON化的结果字典，不打印。

    case由CLI限定：roofline/occupancy/coalescing给出标量或布局指标；
    tiling用FP64[7,9]@[9,5]返回shape、读取数和误差；fusion用16个元素；
    attention/fa4用seed2027的三份FP64[9,4]返回误差与重缩放次数。
    本函数把CPU线程设为1；任一对照不满足容差即AssertionError，不是性能测量。
    """
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(2027)
    if case == "roofline":
        out = roofline(1e12, 20e9, 600e12, 3e12)
        assert math.isclose(out["upper_bound_flops_s"], 150e12)
        assert math.isclose(out["lower_bound_s"], 1 / 150)
    elif case == "occupancy":
        high = occupancy(256, 128, 8192)
        low = occupancy(256, 64, 8192)
        assert high == (2, .25) and low == (4, .5)
        out = {"128_registers": high, "64_registers": low, "scope": "资源装箱模拟，不预测速度"}
    elif case == "coalescing":
        contiguous = access_layout(list(range(32)))
        strided = access_layout([32 * i for i in range(32)])
        padded = access_layout([33 * i for i in range(32)])
        assert contiguous == (4, 1) and strided == (32, 32) and padded[1] == 1
        out = {"sector_count_bank_multiplicity": {"contiguous": contiguous, "stride32": strided, "padded33": padded}}
    elif case == "tiling":
        a, b = torch.randn(7, 9, generator=g, dtype=torch.float64), torch.randn(9, 5, generator=g, dtype=torch.float64)
        result, reads = tiled_gemm(a, b)
        torch.testing.assert_close(result, a @ b, atol=1e-12, rtol=1e-12)
        assert reads == 261 and reads < 2 * 7 * 9 * 5
        out = {"shape": list(result.shape), "model_input_reads": reads, "naive_scalar_reads": 630,
               "max_error": float((result - a @ b).abs().max())}
    elif case == "fusion":
        _, out = fusion_reference(torch.linspace(-2, 2, 16, dtype=torch.float64))
        assert out == {"separate_model_bytes": 768, "fused_model_bytes": 256}
    else:
        q, k, v = [torch.randn(9, 4, generator=g, dtype=torch.float64) for _ in range(3)]
        threshold = 8 if case == "fa4" else 0
        out_tensor, changes = online_attention(q, k, v, causal=True, threshold_bits=threshold)
        ref = dense_attention(q, k, v, causal=True)
        torch.testing.assert_close(out_tensor, ref, atol=1e-12, rtol=1e-12)
        _, standard_changes = online_attention(q, k, v, causal=True)
        assert changes <= standard_changes
        out = {"max_error": float((out_tensor - ref).abs().max()), "rescale_rows": changes,
               "standard_rescale_rows": standard_changes, "threshold_bits": threshold,
               "largest_score_tile_elements": 27, "dense_score_elements": 81,
               "scope": "CPU 数值参考，不是 FlashAttention GPU 实现或实测"}
    return out


def main():
    """解析必填--case，调用run并打印其JSON，返回None；非法case由argparse退出2。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["roofline", "occupancy", "coalescing", "tiling", "fusion", "attention", "fa4"], required=True)
    print(json.dumps(run(parser.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
