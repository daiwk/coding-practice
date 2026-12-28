"""CPU 白板实验：混合并行成本与 GPipe flush 调度，无第三方依赖。"""
from dataclasses import asdict, dataclass
import argparse
import json
import math


def positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须为正整数")


@dataclass(frozen=True)
class Config:
    params: int = 7_000_000_000
    dp: int = 4
    tp: int = 2
    pp: int = 2
    layers: int = 32
    hidden: int = 4096
    sequence: int = 1024
    micro_batch: int = 1
    microbatches: int = 8

    def validate(self):
        for name, value in asdict(self).items():
            positive_int(name, value)
        if self.params % (self.tp * self.pp) or self.layers % self.pp:
            raise ValueError("教学模型要求参数可被 TP×PP 整除，层数可被 PP 整除")


def ring_sent(payload_bytes, ranks, operation="all_reduce"):
    """单 rank 发送字节数；不是 send+recv，不是所有 rank 的总和。"""
    positive_int("ranks", ranks)
    if not math.isfinite(payload_bytes) or payload_bytes < 0:
        raise ValueError("payload_bytes 必须有限且非负")
    if operation not in ("all_reduce", "all_gather", "reduce_scatter"):
        raise ValueError("未知集合通信")
    factor = 2 if operation == "all_reduce" else 1
    # AG 的 payload 指拼接后完整张量，RS 指分片前完整张量。
    return factor * (ranks - 1) / ranks * payload_bytes


def estimate(config, zero_stage=0, gather_unit_params=None, prefetch_units=1):
    """理想均匀分片。ZeRO-3 forward 后 reshard，backward 再 gather。"""
    config.validate()
    if isinstance(zero_stage, bool) or zero_stage not in (0, 1, 2, 3):
        raise ValueError("zero_stage 必须为 0/1/2/3")
    positive_int("prefetch_units", prefetch_units)
    c = config
    local = c.params // (c.tp * c.pp)
    unit = local if gather_unit_params is None else gather_unit_params
    positive_int("gather_unit_params", unit)
    if unit > local:
        raise ValueError("gather unit 不应超过本 TP/PP rank 参数总量")
    # BF16 weight/grad 2+2，FP32 master/m/v 4+4+4 B/param。
    weight = 2 * local / (c.dp if zero_stage == 3 else 1)
    gradient = 2 * local / (c.dp if zero_stage >= 2 else 1)
    optimizer = 12 * local / (c.dp if zero_stage >= 1 else 1)
    state = weight + gradient + optimizer
    if zero_stage == 0:
        dp_bytes = ring_sent(2 * local, c.dp)
    elif zero_stage == 1:
        # 本地累积 full gradient，step 时 RS 到 optimizer owner，再 AG 更新后的权重。
        dp_bytes = (ring_sent(2 * local, c.dp, "reduce_scatter")
                    + ring_sent(2 * local, c.dp, "all_gather"))
    else:
        # 分片梯度逐 microbatch RS 后累积；不是 no_sync 的 full-gradient 内存口径。
        dp_bytes = c.microbatches * ring_sent(2 * local, c.dp, "reduce_scatter")
        gathers = 1 if zero_stage == 2 else 2 * c.microbatches
        dp_bytes += gathers * ring_sent(2 * local, c.dp, "all_gather")
    activation = 2 * c.micro_batch * c.sequence * c.hidden
    # 标准 dense Transformer、无 sequence parallel：每层前向2次/反向2次 AR。
    tp_bytes = (4 * (c.layers // c.pp) * c.microbatches
                * ring_sent(activation, c.tp))
    # PP 指标单独报一个 DP replica 内、全部 PP 边界和 TP rank 的发送总量。
    pp_replica = 2 * (c.pp - 1) * c.tp * c.microbatches * activation
    return {
        "world_size": c.dp * c.tp * c.pp,
        "global_batch_sequences": c.dp * c.micro_batch * c.microbatches,
        "local_params_before_dp_shard": local,
        "persistent_state_bytes_per_rank": state,
        "state_breakdown_bytes": {"weight": weight, "gradient": gradient,
                                  "master_and_adam": optimizer},
        # 加完整 buffer 是保守预算，不扣除可能与 shard alias 的部分；不等于实际 peak。
        "state_plus_full_gather_buffers_bytes": state + (
            2 * unit * prefetch_units if zero_stage == 3 and c.dp > 1 else 0),
        "dp_sent_bytes_per_rank_per_step": dp_bytes,
        "tp_sent_bytes_per_rank_per_step": tp_bytes,
        "pp_sent_bytes_all_ranks_one_dp_replica_per_step": pp_replica,
        "activation_payload_bytes": activation,
        "ideal_gpipe_bubble_fraction": (c.pp - 1) / (c.microbatches + c.pp - 1),
    }


@dataclass(frozen=True)
class Event:
    stage: int
    microbatch: int
    kind: str
    start: int
    end: int


def gpipe(stages, microbatches):
    """每次 F/B 各 1 tick；全体 F 完成后开始 B，B 逆序，零通信延时。"""
    positive_int("stages", stages)
    positive_int("microbatches", microbatches)
    ready = [0] * stages
    forward = {}
    events = []
    for m in range(microbatches):
        for s in range(stages):
            start = max(ready[s], forward.get((s - 1, m), 0))
            forward[s, m] = ready[s] = start + 1
            events.append(Event(s, m, "F", start, start + 1))
    barrier = max(ready)
    ready = [barrier] * stages
    backward = {}
    for m in reversed(range(microbatches)):
        for s in reversed(range(stages)):
            start = max(ready[s], backward.get((s + 1, m), barrier), forward[s, m])
            backward[s, m] = ready[s] = start + 1
            events.append(Event(s, m, "B", start, start + 1))
    return events


def naive_ticks(stages, microbatches):
    """独立逐 tick reference：扫描 runnable 操作，不使用 gpipe 的时间递推。"""
    positive_int("stages", stages)
    positive_int("microbatches", microbatches)
    queues = [[("F", m) for m in range(microbatches)]
              + [("B", m) for m in reversed(range(microbatches))]
              for _ in range(stages)]
    done = set()
    events = []
    tick = 0
    while any(queues):
        selected = []
        for s, queue in enumerate(queues):
            if not queue:
                continue
            kind, m = queue[0]
            if kind == "F":
                runnable = s == 0 or (s - 1, "F", m) in done
            else:
                all_forward = all((i, "F", j) in done for i in range(stages)
                                  for j in range(microbatches))
                runnable = all_forward and (s == stages - 1 or (s + 1, "B", m) in done)
            if runnable:
                selected.append((s, kind, m))
        if not selected:
            raise RuntimeError("调度死锁")
        for s, kind, m in selected:
            queues[s].pop(0)
            done.add((s, kind, m))
            events.append(Event(s, m, kind, tick, tick + 1))
        tick += 1
    return events


def timeline(events, stages):
    end = max(e.end for e in events)
    rows = [[" . "] * end for _ in range(stages)]
    for e in events:
        rows[e.stage][e.start] = f"{e.kind}{e.microbatch:02}"
    return [" ".join(row) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero", type=int, default=3)
    parser.add_argument("--dp", type=int, default=4)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--pp", type=int, default=2)
    parser.add_argument("--microbatches", type=int, default=8)
    args = parser.parse_args()
    config = Config(dp=args.dp, tp=args.tp, pp=args.pp, microbatches=args.microbatches)
    try:
        result = estimate(config, args.zero, gather_unit_params=125_000_000)
        events = gpipe(config.pp, config.microbatches)
    except ValueError as exc:
        parser.error(str(exc))
    result["config"] = asdict(config)
    result["zero_stage"] = args.zero
    result["gather_unit_params"] = 125_000_000
    result["gpipe_ticks"] = max(e.end for e in events)
    result["timeline"] = timeline(events, config.pp)
    result["scope"] = "解析/调度模型，非硬件跑分；B=byte，GiB=2**30 B；详见 README"
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
