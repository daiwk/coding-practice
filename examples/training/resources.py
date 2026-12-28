"""显存账本、重算与低精度：CPU 张量实验 + 明确口径的预算模型。"""
import argparse
import json
import math

import torch
from torch.utils.checkpoint import checkpoint

# 复用旧实现的 ZeRO/TP/PP 状态估算，新增存活区间、真实 dtype 及反例验证。
from interview.systems.training.lab import Config, estimate


def live_peak(allocations):
    """allocations=(名字, start, end, bytes)，生存期 [start,end)。

    同时刻先释放再分配，独立峰值不能直接相加。只是手工指定的生命周期，
    不含 CUDA allocator reserved/碎片/NCCL，因此不能冒充运行时 peak。
    """
    events = []
    for name, start, end, size in allocations:
        if end <= start or start < 0 or size < 0:
            raise ValueError("存活区间或字节数非法")
        events.extend([(start, size), (end, -size)])
    live, peak = 0, 0
    for _, delta in sorted(events):
        live += delta
        peak = max(peak, live)
    return peak


def memory_ledger():
    """7B BF16 权重/梯度+FP32 master/m/v，用实际 dtype 的 element_size 列账。"""
    specs = [("weight", torch.bfloat16), ("gradient", torch.bfloat16),
             ("master", torch.float32), ("adam_m", torch.float32), ("adam_v", torch.float32)]
    per_parameter = {name: torch.empty(1, dtype=dtype).element_size() for name, dtype in specs}
    assert sum(per_parameter.values()) == 16
    config = Config(params=7_000_000_000, dp=8, tp=1, pp=1)
    states = [estimate(config, stage, gather_unit_params=1_000_000_000)["persistent_state_bytes_per_rank"] for stage in range(4)]
    assert states == [112e9, 38.5e9, 26.25e9, 14e9]
    # 即使 ZeRO3 状态14GB，小卡仍可能因激活与 all-gather 同时存活而 OOM。
    peak = live_peak([("state", 0, 10, states[3]), ("activation", 1, 6, 8e9),
                      ("full_parameter", 3, 5, 2e9), ("workspace", 6, 7, 5e9)])
    assert peak == 24e9  # 不是 14+8+2+5=29GB，workspace 与 activation 不重叠。
    return {"bytes_per_parameter": per_parameter, "zero_stage_state_GB": [s / 1e9 for s in states],
            "modeled_peak_GB": peak / 1e9, "fits_24_decimal_GB_with_1GB_headroom": peak + 1e9 <= 24e9,
            "scope": "GB=10**9 B；生命周期模型，不是 CUDA allocated/reserved 实测"}


def recompute_trial(enabled):
    """用 saved_tensors_hooks 观测前向为 backward 保存的张量字节。

    checkpoint(use_reentrant=False) 保存段输入，反向按需回放。
    这个计数可重复包含同一存储，也不是峰值；只比较相同图的保存负担。
    权重在闭包里长期驻留，不应把保存字节下降误解成权重消失。
    """
    g = torch.Generator().manual_seed(43)
    weights = [torch.randn(8, 8, generator=g, dtype=torch.float64, requires_grad=True) / 4 for _ in range(4)]
    # 除法生成非 leaf，显式恢复成叶子，以便比较参数梯度。
    weights = [w.detach().requires_grad_() for w in weights]
    x = torch.randn(4, 8, generator=g, dtype=torch.float64, requires_grad=True)
    calls, saved = 0, []

    def segment(z):
        nonlocal calls
        calls += 1
        for w in weights:
            z = torch.sin(z @ w)
        return z

    def pack(tensor):
        saved.append(tensor.numel() * tensor.element_size())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        y = checkpoint(segment, x, use_reentrant=False) if enabled else segment(x)
        loss = y.square().sum()
    # 离开 hook 再反传，只统计原始前向保存，避免把回放保存重复累计成峰值。
    loss.backward()
    return {"saved_tensor_bytes": sum(saved), "forward_invocations": calls,
            "loss": loss.detach(), "dx": x.grad, "dw": [w.grad for w in weights]}


def recompute_experiment():
    normal, recomputed = recompute_trial(False), recompute_trial(True)
    torch.testing.assert_close(normal["loss"], recomputed["loss"])
    torch.testing.assert_close(normal["dx"], recomputed["dx"])
    for a, b in zip(normal["dw"], recomputed["dw"]):
        torch.testing.assert_close(a, b)
    assert normal["forward_invocations"] == 1 and recomputed["forward_invocations"] == 2
    assert recomputed["saved_tensor_bytes"] < normal["saved_tensor_bytes"]
    # 段长取舍：长期断点下降，但回放临时状态上升，不是越大越好。
    segmented = {k: (12 // k + k - 1) * 256 + k * 512 for k in (1, 2, 3, 4, 6, 12)}
    assert segmented[12] > min(segmented.values())
    return {"normal_saved_tensor_bytes": normal["saved_tensor_bytes"],
            "checkpoint_saved_tensor_bytes": recomputed["saved_tensor_bytes"],
            "forward_invocations": [1, 2], "gradient_match": True,
            "segmented_model_bytes": segmented, "scope": "CPU 实际 autograd 保存量；不是峰值显存"}


def low_precision_step(weight, scaled_grad, scale, lr=.1, max_norm=1.):
    """先 FP32 unscale -> 非有限检查 -> 裁剪 -> 更新；异常时整步跳过。

    输入 scaled_grad 已经模拟低精度舍入。不是完整 GradScaler 实现，
    无动态增长追踪；这里只验证最容易写错的顺序及跳步行为。
    """
    if not math.isfinite(scale) or scale <= 0 or max_norm <= 0:
        raise ValueError("scale 和裁剪阈值须正")
    gradient = scaled_grad.float() / scale
    if not torch.isfinite(gradient).all():
        return weight.clone(), False
    norm = torch.linalg.vector_norm(gradient)
    gradient = gradient * min(1., max_norm / max(float(norm), 1e-30))
    return weight - lr * gradient, True


def mixed_precision_experiment():
    small = torch.tensor([1e-8], dtype=torch.float32)
    direct = small.half().float()
    scaled = (small * 1024).half().float() / 1024
    assert direct.item() == 0 and scaled.item() > 0
    assert abs(scaled.item() - 1e-8) < 1e-10
    # 用真实 autograd 再验一次：FP32 计算 loss，梯度写回 FP16 叶子时舍入。
    # 放大应作用于 loss，而不只是日志里的梯度数值；随后用 FP32 恢复尺度。
    def backward_with_scale(scale):
        parameter = torch.tensor([1.], dtype=torch.float16, requires_grad=True)
        loss = parameter.float().sum() * 1e-8
        (loss * scale).backward()
        return parameter.grad.float() / scale
    torch.testing.assert_close(backward_with_scale(1), direct, atol=0, rtol=0)
    torch.testing.assert_close(backward_with_scale(1024), scaled, atol=0, rtol=0)
    weight = torch.tensor([1.])
    result, updated = low_precision_step(weight, torch.tensor([2048.], dtype=torch.float16), 1024)
    torch.testing.assert_close(result, torch.tensor([.9]))
    assert updated
    overflow = (torch.tensor([100.]) * 1024).half()
    skipped, updated = low_precision_step(weight, overflow, 1024)
    assert not updated and torch.equal(skipped, weight)
    # 反例：先对放大梯度裁剪到1，再除1024，更新会被错误缩小1024倍。
    wrong = weight - .1 * torch.tensor([1.]) / 1024
    assert not torch.allclose(result, wrong)
    return {"fp16_direct": direct.item(), "fp16_scaled_unscaled": scaled.item(),
            "autograd_scaled_loss_matches_reference": True,
            "correct_clipped_weight": result.item(), "wrong_clip_first_weight": wrong.item(),
            "overflow_skipped": True, "bf16_max": torch.finfo(torch.bfloat16).max,
            "scope": "CPU 转换/更新参考，GPU FTZ 和低精度 GEMM 路径未实测"}


def training_budget(params, tokens, gpus, peak_flops_s, active_mfu, availability=1.):
    """6ND 只估 dense 主要权重矩阵；MFU 不含重算 FLOP，availability 单独扣一次。"""
    if min(params, tokens, gpus, peak_flops_s) <= 0 or not 0 < active_mfu <= 1 or not 0 < availability <= 1:
        raise ValueError("规模须正，MFU/可用率在 (0,1]")
    useful = 6 * params * tokens
    seconds = useful / (gpus * peak_flops_s * active_mfu * availability)
    return {"useful_flops": useful, "wall_days": seconds / 86400,
            "effective_tokens_per_wall_second": tokens / seconds}


def budget_experiment():
    active = training_budget(7e9, 100e9, 100, 300e12, .4)
    deadline = training_budget(14e9, 1e12, 256, 300e12, .35, .92)
    assert math.isclose(active["wall_days"], 4.050925925925926)
    assert 39 < deadline["wall_days"] < 40
    # 同一吞吐口径往返：先观测有效 token/s，再反推 MFU。
    inferred = 6 * 7e9 * active["effective_tokens_per_wall_second"] / (100 * 300e12)
    assert math.isclose(inferred, .4)
    return {"active_7B": active, "wall_14B": deadline, "inferred_active_mfu": inferred,
            "within_30_days": deadline["wall_days"] <= 30, "scope": "预算模型，非训练实测；需另核长序列 attention 与峰值容量"}


def input_pipeline(prepare_ms, compute_ms, prefetch):
    """单 CPU producer 和单 GPU consumer 的事件模型，prefetch 容量=1 个待消费批。

    不预取时准备与计算串行；预取时生产者可在上一批开始消费后准备下一批。
    时间参数均是假设值，不是实际 I/O 基准。
    """
    if not prepare_ms or min(prepare_ms) <= 0 or compute_ms <= 0:
        raise ValueError("至少一个批，耗时须正")
    producer, consumer, events, previous_start = 0, 0, [], 0
    for duration in prepare_ms:
        start = max(producer, previous_start) if prefetch else consumer
        ready = start + duration
        compute_start = max(consumer, ready)
        consumer = compute_start + compute_ms
        events.append({"prepare": [start, ready], "compute": [compute_start, consumer]})
        producer, previous_start = ready, compute_start
    return events, consumer


def input_experiment():
    lengths = [2, 4, 5]
    valid, processed = sum(lengths), len(lengths) * max(lengths)
    # 实际 mask 和归一化 loss，证明 padding 数量不应改变目标的权重。
    logits = torch.arange(15, dtype=torch.float64).reshape(3, 5) / 10
    mask = torch.arange(5)[None, :] < torch.tensor(lengths)[:, None]
    token_loss = torch.nn.functional.softplus(logits)
    correct = (token_loss * mask).sum() / mask.sum()
    ref = torch.cat([token_loss[i, :n] for i, n in enumerate(lengths)]).mean()
    torch.testing.assert_close(correct, ref)
    wrong = (token_loss * mask).mean()
    assert not torch.allclose(wrong, ref)
    serial, serial_end = input_pipeline([6, 6, 6, 6], 10, False)
    overlap, overlap_end = input_pipeline([6, 6, 6, 6], 10, True)
    assert serial_end == 64 and overlap_end == 46
    return {"valid_tokens": valid, "processed_positions": processed, "token_efficiency": valid/processed,
            "masked_mean_loss": float(correct), "wrong_padding_denominator_loss": float(wrong),
            "serial_ms": serial_end, "prefetch_ms": overlap_end, "prefetch_events": overlap,
            "scope": "真实 padding loss + 单生产者预取模拟；packing 边界参考 foundations 专题"}


CASES = {"memory": memory_ledger, "recompute": recompute_experiment,
         "precision": mixed_precision_experiment, "budget": budget_experiment,
         "input": input_experiment}


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    print(json.dumps(CASES[parser.parse_args().case](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
