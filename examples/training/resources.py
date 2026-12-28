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
    入参是四元组列表，名字只作标签，start/end共用任意一致时间单位、size为B；
    返回同时存活字节最大值(数值标量)，空列表返回0。区间逆序/负时间或负B报错。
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
    """无入参的7B/DP8账本示例；只用单元素张量查dtype字节，不分配7B模型。

    BF16权重/梯度各2B，FP32 master/Adam m/v各4B，共16B/参数；
    返回bytes_per_parameter字典、按ZeRO0～3排序的4项zero_stage_state_GB、
    生命周期峰值modeled_peak_GB=24及留1GB余量能否放下的bool和范围说明。
    断言区分常驻14GB、同时峰值24GB、错误的各阶段独立峰值之和29GB。
    """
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
    enabled为bool，决定是否对四层sin矩阵网络作checkpoint；seed43生成
    CPU FP64输入[4,8]、四份权重[8,8]，输出仍[4,8]，loss是平方和标量。
    返回字典：saved_tensor_bytes为原前向保存B数、forward_invocations为段调用
    次数，loss为无梯度0维张量、dx[4,8]、dw为长度4的[8,8]梯度列表。
    """
    g = torch.Generator().manual_seed(43)
    weights = [torch.randn(8, 8, generator=g, dtype=torch.float64, requires_grad=True) / 4 for _ in range(4)]
    # 除法生成非 leaf，显式恢复成叶子，以便比较参数梯度。
    weights = [w.detach().requires_grad_() for w in weights]
    x = torch.randn(4, 8, generator=g, dtype=torch.float64, requires_grad=True)
    calls, saved = 0, []

    def segment(z):
        """闭包中四次 [4,8]@[8,8] 后逐元素sin，返回[4,8]；递增calls供检测回放。"""
        nonlocal calls
        calls += 1
        for w in weights:
            z = torch.sin(z @ w)
        return z

    def pack(tensor):
        """hook接收任意形状保存张量，累计其逻辑B数并原样返回；不复制或去重存储。"""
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
    """无入参地比较同seed两条autograd路径，返回保存B数/调用数/梯度一致标记字典。

    loss、dx[4,8]和四个dw[8,8]逐项对拍；再对12层的6种段长计算标量预算
    segmented_model_bytes，说明最长段未必最省。这里不返回张量、不打印；不一致即断言失败。
    """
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
    weight与scaled_grad应同设备同形状[*S]，调用示例为CPU浮点向量[1]/[2]；
    前者是权重，后者是放大scale后的梯度。scale为有限正数，max_norm为正阈值，
    lr为学习率；梯度先转FP32，范数跨全部元素求L2。返回(new_weight[*S], updated bool)，
    正常更新的dtype遵循weight与FP32梯度的类型提升，不会将结果直接写回FP16。
    不原地改权重；梯度遇NaN/Inf返回副本和False；scale非有限/非正或max_norm<=0时报错。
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
    """无入参地用CPU FP16转换与真实反传检查下溢、裁剪顺序和溢出跳步。

    固定梯度[1e-8]、scale=1024，检查直接转FP16为0但放大再缩回非0；
    用weight=[1]、放大梯度[2048]核对先unscale再clip得到[.9]。
    返回字典含直接/恢复梯度float、正确/错误裁剪权重float、溢出跳步bool及
    bf16_max格式上界；不训练模型，不打印，不承诺GPU次正规数路径与CPU一致。
    """
    small = torch.tensor([1e-8], dtype=torch.float32)
    direct = small.half().float()
    scaled = (small * 1024).half().float() / 1024
    assert direct.item() == 0 and scaled.item() > 0
    assert abs(scaled.item() - 1e-8) < 1e-10
    # 用真实 autograd 再验一次：FP32 计算 loss，梯度写回 FP16 叶子时舍入。
    # 放大应作用于 loss，而不只是日志里的梯度数值；随后用 FP32 恢复尺度。
    def backward_with_scale(scale):
        """scale为正放大倍数；由FP16叶子[1]算FP32标量loss，返回unscale后的FP32梯度[1]。"""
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
    """用正标量参数个数N、有效训练token数D、GPU数和每卡峰值FLOP/s作6ND预算。

    active_mfu为活跃训练期有效模型算力占比，availability为作业可用率，均在(0,1]；
    MFU不含重算FLOP，可用率只扣一次。返回useful_flops、wall_days、
    effective_tokens_per_wall_second三个标量字段；显式检查规模非正/比例越界并报错。
    这是dense主要权重矩阵近似，非包含长上下文attention或故障测量的完整工期。
    """
    if min(params, tokens, gpus, peak_flops_s) <= 0 or not 0 < active_mfu <= 1 or not 0 < availability <= 1:
        raise ValueError("规模须正，MFU/可用率在 (0,1]")
    useful = 6 * params * tokens
    seconds = useful / (gpus * peak_flops_s * active_mfu * availability)
    return {"useful_flops": useful, "wall_days": seconds / 86400,
            "effective_tokens_per_wall_second": tokens / seconds}


def budget_experiment():
    """无入参核对7B/100B与14B/1T两套固定预算，返回嵌套字典而不执行训练。

    active_7B/wall_14B各含FLOP/天/token每秒；inferred_active_mfu反推应为.4，
    within_30_days应为False。断言4.050926天与39～40天，排查重复扣可用率/单位换算错误。
    """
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
    prepare_ms为非空正耗时列表(每批一项)，compute_ms是所有批共用正计算毫秒，
    prefetch为开关。返回(events,结束毫秒)：events与批数等长，每项有prepare和
    compute两个[start,end]区间。无张量传输；非法耗时ValueError。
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
    """无入参造长度[2,4,5]的三条样本，验证padding不改变有效token的均值权重。

    FP64 logits/逐token损失为[3,5]，mask也为[3,5]且仅11个True；
    正确标量loss除11，而非全部15位置。返回有效/处理位置数、两种loss、
    64/46ms串行/预取结束时刻和4项预取事件的字典；预取时间是事件假设非I/O实测。
    """
    lengths = [2, 4, 5]
    valid, processed = sum(lengths), len(lengths) * max(lengths)
    # 实际 mask 和归一化 loss，证明 padding 数量不应改变目标的权重。
    logits = torch.arange(15, dtype=torch.float64).reshape(3, 5) / 10
    mask = torch.arange(5)[None, :] < torch.tensor(lengths)[:, None]
    # [1,5]列号与[3,1]长度广播；softplus保持[3,5]，sum()/mask.sum()是有效token均值。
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
    """读--case选择账本/重算/精度/预算/输入案例，打印JSON并返回None；CPU线程设为1。"""
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    print(json.dumps(CASES[parser.parse_args().case](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
