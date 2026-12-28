"""B7/A5/S1：对照完整前缀和 KV cache 的固定长度 greedy 推理。"""
import argparse
import time

import torch

from .common import device_for, report, seed_all, synchronize
from .model import TinyLM, load_model


@torch.inference_mode()
def generate(model, prompt, new_tokens, cached, device):
    """在给定模型上生成固定数量 token，同时测本机逐步 wall clock。

    model 遵循 TinyLM.forward 契约，已放到 device 并由调用方设为 eval；
    prompt 是该设备上的 int32/int64 ID 张量 [B,P]，B/P>0，值域
    [0,vocab_size)；CLI 的 torch.randint 默认生成 int64 提示。
    new_tokens=N>0；cached 是布尔开关；device 为 torch.device，用于 CUDA
    同步计时。返回 (tokens,stats)：tokens 为同设备 int64 的 [B,P+N]；
    stats 含 ttft_ms（首步）、mean_decode_ms（后 N-1 步均值，N=1 时为 0）、
    wall_seconds（整个循环）与 output_tokens_per_second=B*N/总秒数。

    缓存模式先消费 [B,P] 提示（prefill），首个输出无需额外 decode forward；
    第 s>0 步只消费上一输出 [B,1]。第 s 步 forward 后，每层 K/V 为
    [B,Hkv,P+s,Dh]；Dh=模型宽度/H，Q 为 [B,H,本轮输入长度,Dh]，
    不存旧 Q；模型内部 Q 有 H 个头、K/V 仅 Hkv 个头，GQA 分组读同一 KV。
    无缓存模式每步消费 [B,P+s] 并重算前缀。两种模式都用最后位置 logits
    取 argmax，不采样、不遇 EOS 提前停，也不修改 prompt 本体。
    计时包括 Python 循环与逐 token 设备同步，不含网关、排队或网络发送。
    """
    tokens, cache = prompt, None
    synchronize(device)
    start = time.perf_counter()
    times = []
    for step in range(new_tokens):
        tick = time.perf_counter()
        inp = tokens if not cached or step == 0 else tokens[:, -1:]
        # 第0步无旧缓存；后续cache为逐层(K,V)列表。模型沿第2轴追加本轮KV，
        # 长度P+s-1→P+s；新输出尚未作为输入，其KV要等下一轮才写入。
        logits, cache = model(inp, cache=cache if cached else None, use_cache=cached)
        # logits:[B,本轮输入长度,V]。先选最后一个输入位置，再沿词表 V 取最大；
        # keepdim 保留 [B,1]，才能沿时间轴拼到 tokens:[B,P+step] 后面。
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
    """CLI：建/载入 TinyLM，用随机 [batch,prompt-length] 提示对照两种生成路径。

    无函数参数，选项由 argparse 读取；默认 FP32、2×256 提示、每条输出 32 项，
    seed_all(42) 重设全局 RNG 并设4个CPU线程；提示ID固定在0..255，
    checkpoint 也须支持这些ID。各模式先预热，再重复计时取字段均值。
    --compile 包装模型；总会打印 JSON，--output 还会建父目录并写文件，返回 None。
    长度/批量/重复数须为正，greedy 输出不同则抛 AssertionError，不能拿
    数值不等价路径比较性能；CUDA 的峰值 MiB 含权重/缓存，不只是 KV 字节。
    """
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
