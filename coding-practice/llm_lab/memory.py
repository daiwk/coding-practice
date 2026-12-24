"""B5/B7：16 B/参数是声明配置后的状态估算，不是所有优化器的固定成本。"""
import argparse

from .common import report


def estimate(params, cards, layers, kv_heads, head_dim, sequence, batch):
    states = {"ddp": 16 * params, "zero1": (4 + 12 / cards) * params,
              "zero2": (2 + 14 / cards) * params, "zero3": 16 * params / cards}
    return {"assumptions": "BF16 权重2B/梯度2B + FP32主权重4B + Adam矩8B；理想分片",
            "per_gpu_state": {k: {"GB": v / 1e9, "GiB": v / 2**30} for k, v in states.items()},
            "kv_cache_gib": 2 * layers * kv_heads * head_dim * sequence * batch * 2 / 2**30,
            "kv_assumptions": "未量化、未分片、BF16、连续 KV；不含工作区",
            "excluded": "训练激活、all-gather 临时参数、通信桶、算子工作区和显存碎片"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in [("params-b", 7.0), ("cards", 8), ("layers", 32),
                          ("kv-heads", 8), ("head-dim", 128), ("sequence", 4096), ("batch", 1)]:
        p.add_argument("--" + name, type=float if name == "params-b" else int, default=default)
    p.add_argument("--output")
    a = p.parse_args()
    if min(a.params_b, a.cards, a.layers, a.kv_heads, a.head_dim, a.sequence, a.batch) <= 0:
        p.error("所有配置值必须 > 0")
    report(estimate(a.params_b * 1e9, a.cards, a.layers, a.kv_heads,
                    a.head_dim, a.sequence, a.batch), a.output)


if __name__ == "__main__":
    main()
