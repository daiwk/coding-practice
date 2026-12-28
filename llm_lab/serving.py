"""B7/A5/S1：对照完整前缀和 KV cache 的固定长度 greedy 推理。"""
import argparse
import time

import torch

from .common import device_for, report, seed_all, synchronize
from .model import TinyLM, load_model


@torch.inference_mode()
def generate(model, prompt, new_tokens, cached, device):
    """固定长度greedy解码；缓存模式第一次prefill，以后只输入新token。"""
    tokens, cache = prompt, None
    synchronize(device)
    start = time.perf_counter()
    times = []
    for step in range(new_tokens):
        tick = time.perf_counter()
        inp = tokens if not cached or step == 0 else tokens[:, -1:]
        # 未缓存会重复计算整个前缀；缓存模式由模型把旧KV和新KV拼接。
        logits, cache = model(inp, cache=cache if cached else None, use_cache=cached)
        token = logits[:, -1].argmax(-1, keepdim=True)
        tokens = torch.cat((tokens, token), dim=1)
        synchronize(device)
        # 逐token同步用于解释TTFT/TPOT，会给小模型引入额外计时开销。
        times.append(time.perf_counter() - tick)
    elapsed = time.perf_counter() - start
    return tokens, {"ttft_ms": times[0] * 1000,
                    "mean_decode_ms": sum(times[1:]) / max(1, len(times) - 1) * 1000,
                    "wall_seconds": elapsed, "output_tokens_per_second":
                    prompt.size(0) * new_tokens / elapsed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--checkpoint")
    p.add_argument("--prompt-length", type=int, default=256)
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--compile", action="store_true", help="可选；首次编译耗时不计入稳态基准")
    p.add_argument("--output")
    a = p.parse_args()
    if min(a.prompt_length, a.new_tokens, a.batch_size, a.repeats) <= 0:
        p.error("所有长度/批量/重复次数 > 0")
    seed_all()
    d = device_for(a.device)
    model = load_model(a.checkpoint, d) if a.checkpoint else TinyLM().to(d)
    model.eval()
    if a.compile:
        model = torch.compile(model)
    prompt = torch.randint(0, 256, (a.batch_size, a.prompt_length), device=d)
    # 完整生成预热，覆盖各个 KV 长度；若 compile，每种形状仍可能触发重编译。
    for mode in (False, True):
        generate(model, prompt, a.new_tokens, mode, d)
    results, outputs = {}, {}
    for mode in (False, True):
        if d.type == "cuda":
            torch.cuda.reset_peak_memory_stats(d)
        samples = []
        for _ in range(a.repeats):
            outputs[mode], stats = generate(model, prompt, a.new_tokens, mode, d)
            samples.append(stats)
        results["cache" if mode else "full_prefix"] = {
            k: sum(s[k] for s in samples) / len(samples) for k in samples[0]}
        results["cache" if mode else "full_prefix"]["peak_allocated_mib"] = \
            torch.cuda.max_memory_allocated(d) / 2**20 if d.type == "cuda" else None
    equivalent = torch.equal(outputs[False], outputs[True])
    if not equivalent:
        # 性能比较之前先保证缓存路径没有改变greedy输出语义。
        raise AssertionError("缓存/完整前缀生成不一致，请先检查 attention 输出与掩码")
    report({"greedy_tokens_equal": equivalent, "results": results,
            "batch_size": a.batch_size, "prompt_tokens": a.prompt_length,
            "output_tokens_per_request": a.new_tokens, "precision": "fp32",
            "measurement_scope": "本地模型循环，TTFT不含网络/排队；每token同步用于可解释测量，非生产引擎性能",
            "compile": a.compile}, a.output)


if __name__ == "__main__":
    main()
