"""RL 训练诊断的受控小实验；不把吞吐、数值误差或参数位移等同于能力提升。"""
import argparse
import json
import math

import torch


def probability_tables(logits, temperature=1., top_k=None):
    """返回原始模型概率和实际行为概率；温度/截断是采样规则，不是权重版本。"""
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature 须为有限正数")
    if top_k is not None and not 1 <= top_k <= logits.shape[-1]:
        raise ValueError("top_k 越界")
    raw = logits.softmax(-1)
    transformed = logits / temperature
    if top_k is not None:
        indices = transformed.topk(top_k, dim=-1).indices
        keep = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, indices, True)
        transformed = transformed.masked_fill(~keep, -torch.inf)
    return raw, transformed.softmax(-1)


def sampled_ratios(old_raw, behavior, current, actions):
    """同前缀、同已采动作，分别诊断：策略更新 current/old 与 old/behavior。

    只有行为支持集内已采动作才能求比；截断丢掉的支持集不能靠有限权重补回。
    若拿全词表的 current/behavior，零分母可能造成无穷大，不能简单 clamp 掩盖。
    """
    index = actions[:, None]
    p = behavior.gather(-1, index).squeeze(-1)
    q = old_raw.gather(-1, index).squeeze(-1)
    r = current.gather(-1, index).squeeze(-1)
    if (p <= 0).any() or (q <= 0).any():
        raise ValueError("动作不在行为/旧策略支持集中")
    return r / q, q / p, r / p


def pass_at_k(n, correct, k):
    """有限采样集合的无放回估计；应逐题算再平均，不把题目池混为一个总体。"""
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError("需要 0<=correct<=n 且 1<=k<=n")
    return 1. if n - correct < k else 1 - math.comb(n-correct, k) / math.comb(n, k)


def evaluation_experiment():
    logits = torch.tensor([[2., 1., 0.], [1., -.5, .2]], dtype=torch.float64)
    raw, behavior = probability_tables(logits, temperature=.7, top_k=2)
    # 完全相同的训练权重，尚未 optimizer.step，也可能与采样行为概率不一致。
    actions = torch.tensor([0, 2])
    update, engine_sampling, total = sampled_ratios(raw, behavior, raw, actions)
    torch.testing.assert_close(update, torch.ones(2, dtype=raw.dtype))
    torch.testing.assert_close(update * engine_sampling, total)
    assert not torch.allclose(total, torch.ones_like(total))
    assert int((behavior == 0).sum()) == 2
    # 同一批记录按完整条件逐条筛选，而不是把生成条数当成有效训练信号。
    def useful_records(count, stale):
        records = [{"valid": i % 5 != 0, "age": 3 if stale and i % 5 in (1, 2) else 0,
                    "informative": i % 2 == 0, "length": 256 if i % 5 in (1, 2) else 32}
                   for i in range(count)]
        accepted = [r for r in records if r["valid"] and r["age"] <= 1 and r["informative"]]
        rejected = [r for r in records if r["age"] > 1]
        return len(accepted), sum(r["length"] for r in rejected)
    sync_count, _ = useful_records(100, False)
    async_count, dropped_tokens = useful_records(150, True)
    assert sync_count == 40 and async_count == 30
    # 此逐条示例中 age 与 informative 相关，因此不能乘独立比例预测为36。
    flags = [[True, False, False, False], [True, True, False, False]]
    p1 = sum(pass_at_k(len(f), sum(f), 1) for f in flags) / len(flags)
    p2 = sum(pass_at_k(len(f), sum(f), 2) for f in flags) / len(flags)
    assert math.isclose(p1, .375) and math.isclose(p2, 2/3)
    # 覆盖成功不代表最终选对：最高打分的候选可以是错误答案。
    scores = [.2, .9, .4, .3]
    best_of_n_success = flags[0][max(range(4), key=lambda i: scores[i])]
    assert any(flags[0]) and not best_of_n_success
    return {"first_step_update_ratios": update.tolist(), "behavior_ratios": total.tolist(),
            "unsupported_actions": 2, "sync_useful_per_minute": sync_count,
            "async_useful_per_minute": async_count, "stale_discarded_tokens": dropped_tokens,
            "frozen_fixture_pass1": p1, "frozen_fixture_pass2": p2, "best_of_n_success": best_of_n_success,
            "scope": "固定前缀概率与记录筛选数值实验，不是 RL 收敛/能力结论"}


def update_diagnostics(master, gradients, increments):
    """四个不同计数：梯度、优化器步长、FP32 主权重变化、BF16 副本变化。

    increments 是已知优化器输出，不能从“梯度非零”推断最终参数一定变化。
    相同绝对步长在大权重附近可能小于半格，在小权重附近却能被表示。
    """
    updated = master + increments
    before, after = master.bfloat16(), updated.bfloat16()
    next_value = torch.nextafter(before, torch.full_like(before, torch.inf))
    ulp = next_value.float() - before.float()
    return {"nonzero_gradient": int(torch.count_nonzero(gradients)),
            "nonzero_optimizer_increment": int(torch.count_nonzero(increments)),
            "changed_master": int(torch.count_nonzero(updated - master)),
            "changed_bf16_copy": int(torch.count_nonzero(after - before)),
            "increment_in_local_bf16_ulps": (increments / ulp).tolist()}


def updates_experiment():
    master = torch.tensor([1., 2., .01, .02], dtype=torch.float32)
    grads = torch.tensor([1., 1., 1., 0.])
    increments = torch.tensor([0., -1e-4, -1e-4, 1e-4])
    # 第0坐标有梯度却被优化器冻结；第3坐标零梯度却可受动量/衰减影响。
    counts = update_diagnostics(master, grads, increments)
    assert [counts[k] for k in ("nonzero_gradient", "nonzero_optimizer_increment", "changed_master", "changed_bf16_copy")] == [3, 3, 3, 2]
    path = torch.tensor([4., -3., 2., -3.], dtype=torch.float64)
    distance, net = path.abs().sum().item(), path.sum().abs().item()
    assert distance == 12 and net == 0
    initial = torch.tensor([1.])
    fp32, bf16 = initial.clone(), initial.bfloat16()
    for _ in range(100):
        fp32 += 1e-4
        bf16 = (bf16.float() + 1e-4).bfloat16()
    assert fp32.bfloat16().item() != 1 and bf16.item() == 1
    return {"counts": counts, "absolute_path": distance, "net_displacement": net,
            "fp32_master_then_bf16": fp32.bfloat16().item(), "bf16_only_each_step": bf16.item(),
            "scope": "更新可见性和抵消的数值参考；非遗忘机制或优化器优劣证明"}


def batched_exchange(rounds, batch, *, interval_us=20, payload_bytes=131072,
                     latency_us=12, bandwidth_bytes_us=50000):
    """同一通信流的服务队列，最后不满批也会发送，不丢末尾消息。

    同一批等最后到达者，随后一次启动+总字节/有效带宽。每轮分摊服务时间
    和每轮从到达到返回的延迟不同；它们不能相加后再声称是库的实测延迟。
    只是 DeepEP 文中吞吐/低延迟取舍，不实现其 RDMA、NVSHMEM 或量化协议。
    """
    if min(rounds, batch, interval_us, payload_bytes, bandwidth_bytes_us) <= 0 or latency_us < 0:
        raise ValueError("队列参数非法")
    free, service_sum, latencies, groups = 0, 0, [], []
    for first in range(0, rounds, batch):
        ids = list(range(first, min(first + batch, rounds)))
        arrival = ids[-1] * interval_us
        start = max(free, arrival)
        service = latency_us + len(ids) * payload_bytes / bandwidth_bytes_us
        free = start + service
        service_sum += service
        latencies.extend(free - i * interval_us for i in ids)
        groups.append({"rounds": ids, "service": [start, free]})
    return {"amortized_service_us": service_sum / rounds,
            "mean_response_us": sum(latencies) / rounds, "max_response_us": max(latencies),
            "completed_rounds": len(latencies), "groups": groups}


def communication_experiment():
    immediate, grouped = batched_exchange(16, 1), batched_exchange(16, 4)
    assert grouped["amortized_service_us"] < immediate["amortized_service_us"]
    assert grouped["mean_response_us"] > immediate["mean_response_us"]
    assert math.isclose(immediate["amortized_service_us"], 14.62144)
    assert math.isclose(grouped["amortized_service_us"], 5.62144)
    return {"one_round": immediate, "four_rounds": grouped,
            "scope": "50GB/s=50000 B/us，128KiB/轮、12us启动均为假定，不是 DeepEP 测量"}


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["evaluation", "updates", "communication"], required=True)
    case = parser.parse_args().case
    fn = {"evaluation": evaluation_experiment, "updates": updates_experiment, "communication": communication_experiment}[case]
    print(json.dumps(fn(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
