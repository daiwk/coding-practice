"""B5/B7：16 B/参数是声明配置后的状态估算，不是所有优化器的固定成本。"""
import argparse

from .common import report


def estimate(params, cards, layers, kv_heads, head_dim, sequence, batch):
    """根据标量配置返回容量账本，不创建模型、张量或进程组。

    params 是完整模型参数个数（不是十亿单位），cards 是理想 DP 分片卡数；
    其余为层数 L、KV头数 Hkv、每头宽度 D、缓存长度 S、批序列数 B。
    调用者应传正值；这里不校验，特别是 cards=0 会除零，CLI 会先拦截。
    返回字典含 per_gpu_state：ddp/zero1/zero2/zero3 各有 GB/GiB；
    kv_cache_gib 是独立的未分片推理 KV 容量，并非训练激活；excluded 列出漏项。
    """
    states = {"ddp": 16 * params, "zero1": (4 + 12 / cards) * params,
              "zero2": (2 + 14 / cards) * params, "zero3": 16 * params / cards}
    # KV账本元素数为2*L*B*Hkv*S*D：首个2表示K/V，末尾再乘2是BF16字节数。
    # 这里不构造六维张量；模型的真实缓存按层存成(K,V)，各为[B,Hkv,S,D]。
    # 这笔推理缓存不参与上面的ZeRO训练状态分片，不能把两者当同一时刻峰值。
    return {"assumptions": "BF16 权重2B/梯度2B + FP32主权重4B + Adam矩8B；理想分片",
            "per_gpu_state": {k: {"GB": v / 1e9, "GiB": v / 2**30} for k, v in states.items()},
            "kv_cache_gib": 2 * layers * kv_heads * head_dim * sequence * batch * 2 / 2**30,
            "kv_assumptions": "未量化、未分片、BF16、连续 KV；不含工作区",
            "excluded": "训练激活、all-gather 临时参数、通信桶、算子工作区和显存碎片"}


def main():
    """解析容量 CLI，--params-b 从十亿参数换成个数；打印/可选写 JSON，返回 None。

    默认7B、8卡，DDP状态112 GB、ZeRO3状态14 GB；它们都不是实际GPU峰值。
    任一配置非正退出2；--output 由公共 report 写入，不做硬件探测。
    """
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
