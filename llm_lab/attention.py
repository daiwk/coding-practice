"""python -m llm_lab.attention：独立校验输出、梯度、RoPE 和缓存掩码。"""
import argparse
import time

import torch
from torch.nn import functional as F

from .common import device_for, report, seed_all, synchronize
from .model import ModelConfig, TinyLM, causal_mask, manual_attention, rope


def check(device):
    """在torch.device指定设备验证前向/梯度、RoPE、未来屏蔽与分块缓存。

    内部设种子，Q/K/V=[2,4,7,16]双精度，对同一个上游梯度比较三组导数；
    TinyLM测试用long[2,11]，先缓存6再读5个token。返回dict：device为str，
    三个检查状态为'passed'，cached_chunk_max_error为manual/sdpa两个float。
    失败抛断言；会重设全局随机种子与线程数4，但不打印、保存或更新参数。
    """
    # 小矩阵+double用于验证公式；与性能基准的低精度、大矩阵条件分开。
    seed_all()
    q, k, v = [torch.randn(2, 4, 7, 16, device=device, dtype=torch.float64,
                           requires_grad=True) for _ in range(3)]
    mask = causal_mask(7, 7, device)
    manual = manual_attention(q, k, v, mask)
    reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(manual, reference, atol=1e-10, rtol=1e-8)
    upstream = torch.randn_like(manual)
    # 使用同一个上游梯度比较Q/K/V导数，而不只比较前向输出。
    g1 = torch.autograd.grad((manual * upstream).sum(), (q, k, v), retain_graph=True)
    g2 = torch.autograd.grad((reference * upstream).sum(), (q, k, v))
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-8)
    changed = v.detach().clone()
    # 最后一个V改变后，所有更早的查询都应完全不受影响。
    changed[..., -1, :] += 100
    torch.testing.assert_close(manual[..., :-1, :],
                               manual_attention(q, k, changed, mask)[..., :-1, :])
    torch.testing.assert_close(rope(q, torch.arange(7, device=device)).norm(dim=-1),
                               q.norm(dim=-1))
    # <R_(m+s)q, R_(n+s)k> = <R_m q, R_n k>
    qr, kr = q[..., :1, :], k[..., :1, :]
    # m/n为标量位置；qr/kr=[2,4,1,16]，只沿通道sum(-1)得[2,4,1]，
    # 因此逐样本逐头验证相对位置，不把不同头的误差相互抵消。
    dot = lambda m, n: (rope(qr, torch.tensor([m], device=device)) *
                        rope(kr, torch.tensor([n], device=device))).sum(-1)
    torch.testing.assert_close(dot(3, 9), dot(13, 19))
    errors = {}
    for backend in ("manual", "sdpa"):
        model = TinyLM(ModelConfig(attention=backend)).to(device).eval()
        tokens = torch.randint(0, 256, (2, 11), device=device)
        with torch.no_grad():
            full, _ = model(tokens)
            # 先缓存6个token，再一次输入5个token，专门覆盖非方形掩码。
            _, cache = model(tokens[:, :6], use_cache=True)
            suffix, _ = model(tokens[:, 6:], cache=cache, use_cache=True)
        torch.testing.assert_close(full[:, 6:], suffix, atol=2e-5, rtol=2e-4)
        errors[backend] = (full[:, 6:] - suffix).abs().max().item()
    return {"device": str(device), "output_and_gradient": "passed",
            "future_leakage": "passed", "rope_relative_position": "passed",
            "cached_chunk_max_error": errors}


def benchmark(device, length, repeats):
    """无反向的耗时实验：device为设备，length为序列长，repeats为计时次数。

    CLI保证两个整数>0；内部随机Q/K/V=[2,4,length,32]，不固定本函数的种子。
    返回dict含length(int)、dtype(str)、forward_only两后端记录及note(str)；
    每后端ms为平均毫秒float，peak_allocated_mib为CUDA峰值MiB或CPU的None。
    会同步设备、重置CUDA峰值计数，但不打印、不保证选择FlashAttention。
    """
    # 旧GPU可能没有原生BF16；与训练一样回退FP32，避免硬件相关报错。
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    q, k, v = [torch.randn(2, 4, length, 32, device=device, dtype=dtype) for _ in range(3)]
    mask = causal_mask(length, length, device)
    results = {}
    with torch.inference_mode():
        # 两个零参数闭包共享同一Q/K/V；均返回[2,4,length,32]，
        # 区别仅是显式mask的手算路径与SDPA因果路径，避免把数据差异混入计时。
        for name, fn in {"manual": lambda: manual_attention(q, k, v, mask),
                         "sdpa": lambda: F.scaled_dot_product_attention(q, k, v,
                                                                       is_causal=True)}.items():
            for _ in range(5):
                fn()
            # CUDA异步执行，计时前后必须同步，否则测到的是CPU提交开销。
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            for _ in range(repeats):
                fn()
            synchronize(device)
            results[name] = {"ms": 1000 * (time.perf_counter() - start) / repeats,
                             "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
                             if device.type == "cuda" else None}
    return {"length": length, "dtype": str(dtype), "forward_only": results,
            "note": "SDPA 不保证选中 FlashAttention；峰值包含输入，长序列可再用 profiler 确认内核。"}


def main():
    """无形参CLI：解析device/benchmark/length/repeats/output，返回None。

    总会先check；--benchmark才额外计时，--output可写JSON，report也打印结果。
    非正长度/次数经argparse退出；模块导入不会运行本入口。
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--output")
    a = p.parse_args()
    if a.length <= 0 or a.repeats <= 0:
        p.error("length/repeats > 0")
    d = device_for(a.device)
    value = check(d)
    if a.benchmark:
        value["benchmark"] = benchmark(d, a.length, a.repeats)
    report(value, a.output)


if __name__ == "__main__":
    main()
