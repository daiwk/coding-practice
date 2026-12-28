"""B3/B4/B5：单卡、DDP、FSDP 共用相同模型与训练循环。"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
import time
import warnings

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP, FullStateDictConfig, ShardingStrategy, StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from .common import report, save_json, seed_all, synchronize
from .distributed import initialize
from .model import Block, ModelConfig, TinyLM


class Batches:
    """保存本 rank 的采样器，不保存或切分模型权重。

    batch=B 是每 rank 的序列数，length=T 是每条输入的 token 数。
    generator 独立推进；tokens 为 None 时用循环合成数据，否则是设备上的
    一维 int64 字节流 [N]。next() 每次返回两个 [B,T]，而非全局 batch。
    """
    def __init__(self, batch, length, device, seed, text_file=None, split="train"):
        """配置正整数 B/T、torch.device 和本 rank 的整数 seed，返回 None。

        text_file 可为字节文本路径；只在初始化时读取，前90%供 train、
        后10%供其他 split（调用方用 val）。所选区间不足 T+1 字节时报错。
        不给文件时不读磁盘；device 决定采样器和数据张量所在设备。
        """
        self.batch, self.length, self.device = batch, length, device
        # 独立 Generator 避免数据采样改变模型初始化/其他实验的全局随机状态。
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.tokens = None
        if text_file:
            raw = Path(text_file).read_bytes()
            boundary = int(len(raw) * 0.9)
            # byte-level 教学数据按连续区间切分；真实语料应先按文档划分和去重。
            part = raw[:boundary] if split == "train" else raw[boundary:]
            if len(part) < length + 1:
                raise ValueError("文本的 train(90%)/val(10%) 各自都须长于 seq_len+1 字节")
            self.tokens = torch.tensor(list(part), dtype=torch.long, device=device)

    def next(self):
        """采样 (x,y)：均为设备上的 int64 [B,T]，y 比 x 向右错一位。

        合成路径 token 在32～95循环，例如长度3的一行可取 [32,33,34,35]，
        得 x=[32,33,34]、y=[33,34,35]；文本路径的值域为字节0～255。
        调用会推进独立 generator；切片可能不连续，后续 flatten 会处理布局。
        """
        if self.tokens is None:
            # 可快速学习的循环序列，只用来验证实现/吞吐，不代表语言能力。
            start = torch.randint(0, 64, (self.batch, 1), generator=self.generator,
                                  device=self.device)
            tokens = (start + torch.arange(self.length + 1, device=self.device)) % 64 + 32
        else:
            starts = torch.randint(len(self.tokens) - self.length, (self.batch, 1),
                                   generator=self.generator, device=self.device)
            # [B,1] 起点 + [T+1] 偏移广播为 [B,T+1]，每行是一段连续文本。
            tokens = self.tokens[starts + torch.arange(self.length + 1, device=self.device)]
        # 明确错开一位，防止把当前 token 当标签而让模型只学会抄写。
        return tokens[:, :-1], tokens[:, 1:]


def arguments():
    """读 CLI/可选 JSON，返回训练配置 Namespace；显式 CLI 覆盖 JSON 默认值。

    batch_size 是每 rank 每微批的序列数，seq_len 是 token 数，steps 是更新
    次数而非微批数。验证主要规模为正；配置键未知或非法时 argparse 退出2。
    此处只解析，不建模型、不初始化通信，也不写 output 目录。
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--strategy", choices=["single", "ddp", "fsdp"], default="single")
    p.add_argument("--device", default="auto")
    p.add_argument("--backend", choices=["auto", "nccl", "gloo"], default="auto",
                   help="DDP: CUDA自动NCCL，CPU自动Gloo")
    for key, value in [("dim", 128), ("layers", 2), ("heads", 4), ("kv-heads", 2),
                       ("hidden-dim", 352), ("seq-len", 64), ("batch-size", 4),
                       ("steps", 40), ("grad-accum", 1), ("warmup", 5), ("seed", 42)]:
        p.add_argument("--" + key, type=int, default=value)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--attention", choices=["manual", "sdpa"], default="sdpa")
    p.add_argument("--text-file")
    p.add_argument("--output", default="outputs/pretrain")
    p.add_argument("--no-save", action="store_true")
    preliminary, _ = p.parse_known_args()
    # 先读JSON作为默认值，再parse一次；显式CLI选项会覆盖JSON配置。
    if preliminary.config:
        config = json.loads(Path(preliminary.config).read_text())
        unknown = set(config) - {action.dest for action in p._actions}
        if unknown:
            p.error(f"未知配置键: {sorted(unknown)}")
        p.set_defaults(**config)
    a = p.parse_args()
    if min(a.seq_len, a.batch_size, a.steps, a.grad_accum, a.lr) <= 0 or a.warmup < 0:
        p.error("长度/批量/步数/累积/lr > 0，warmup >= 0")
    return a


def main():
    """无 Python 入参的训练 CLI；参数来自 arguments()，正常结束返回 None。

    TinyLM 接收 int64 [B,T]，返回(logits[B,T,256], None)，训练不保存推理KV缓存。
    single 本地训练；DDP 每 rank 复制模型并平均梯度；FSDP 按 Block 聚合与
    分片参数。所有 rank 必须执行相同次数的前反向、验证和 collective。
    rank0 写 config/metrics/summary，未指定 --no-save 时另存仅权重的 model.pt，
    不含 Adam/RNG，因此不是完整恢复点。打印 loss/有效 token/s，不能当能力分数；
    GPU 显存是 allocated GiB，CPU 报0；异常仍在 finally 销毁进程组。
    """
    a = arguments()
    seed_all(a.seed)
    # 初始化种子一致，保证所有副本从相同权重起步；数据seed随后按rank区分。
    runtime = initialize(a.strategy, a.device, a.backend)
    device, rank, local_rank = runtime.device, runtime.rank, runtime.local_rank
    world, distributed = runtime.world_size, runtime.distributed
    try:
        config = ModelConfig(dim=a.dim, layers=a.layers, heads=a.heads, kv_heads=a.kv_heads,
                             hidden_dim=a.hidden_dim, attention=a.attention)
        base = TinyLM(config).to(device)
        parameters = sum(p.numel() for p in base.parameters())
        if a.strategy == "ddp":
            # DDP 复制模型、平均梯度；CPU 模型不能传 CUDA device_ids。
            model = DDP(base, device_ids=[device.index] if device.type == "cuda" else None)
        elif a.strategy == "fsdp":
            # 每个 Block 是分片/聚合单元，较小单元省峰值但增加通信次数。
            policy = partial(transformer_auto_wrap_policy, transformer_layer_cls={Block})
            model = FSDP(base, auto_wrap_policy=policy, device_id=device,
                         sharding_strategy=ShardingStrategy.FULL_SHARD, use_orig_params=True)
        else:
            model = base
        # 必须在FSDP包装后创建优化器，确保它持有正确的分片参数对象。
        optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
        train = Batches(a.batch_size, a.seq_len, device, a.seed + 1000 + rank,
                        a.text_file, "train")
        output = Path(a.output)
        if rank == 0:
            # 只有rank0写共享文件，避免多进程同时覆盖配置/指标/checkpoint。
            output.mkdir(parents=True, exist_ok=True)
            save_json(output / "config.json", vars(a))
            (output / "metrics.jsonl").write_text("")
        bf16 = a.precision == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported()
        if a.precision == "bf16" and device.type == "cuda" and not bf16 and rank == 0:
            warnings.warn("当前GPU不支持BF16，本轮使用FP32；已记录实际精度")
        # 参数/Adam状态仍是FP32；autocast主要降低前向中部分算子的计算精度。
        # amp每次返回新上下文而非执行前向；本实现CPU总用nullcontext，不启用CPU BF16。
        amp = lambda: torch.autocast(device.type, dtype=torch.bfloat16) if bf16 else nullcontext()

        @torch.no_grad()
        def evaluate():
            """闭包读取模型与配置，在固定 seed 的4个本地批上返回 float 平均 CE。

            每批 [B,T,256] 展平为 [B*T,256]，标签 [B*T]，按有效 token 求均值。
            所有 rank 的 B/T 相同，故本地均值再跨 rank 求和除 world 才是全局均值。
            暂切 eval，结束恢复 train；不反传，独立验证采样器不会推进训练数据状态。
            """
            model.eval()
            # 每次验证重建相同seed的采样器，前后loss可在固定样本上比较。
            batches = Batches(a.batch_size, a.seq_len, device, a.seed + 9999, a.text_file, "val")
            losses = []
            for _ in range(4):
                x, y = batches.next()
                with amp():
                    logits, _ = model(x)
                    losses.append(F.cross_entropy(logits.float().flatten(0, 1), y.flatten()))
            value = torch.stack(losses).mean()
            if distributed:
                dist.all_reduce(value)
                value /= world
            model.train()
            return value.item()

        initial = evaluate()
        records = []
        for step in range(a.steps):
            optimizer.zero_grad(set_to_none=True)
            # 线性warmup后cosine衰减；末尾保留10%的基础学习率。
            warm = min(1.0, (step + 1) / max(1, a.warmup))
            progress = max(0, step - a.warmup) / max(1, a.steps - a.warmup)
            lr = a.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group["lr"] = lr
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            total = torch.zeros((), device=device)
            for micro in range(a.grad_accum):
                # 本实验每张卡的有效 token 数相同，local mean / accum 是全局正确均值。
                # FSDP 每个微批都同步，避免 no_sync 下完整梯度驻留的额外显存。
                context = model.no_sync() if a.strategy == "ddp" and micro < a.grad_accum - 1 else nullcontext()
                with context:
                    x, y = train.next()
                    with amp():
                        logits, _ = model(x)
                        # 合并 batch/token 两轴，每个位置对应一个256类的下一字节标签；
                        # 不能沿 vocab 轴求均值，也不能让未错位的 x 充当 y。
                        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
                    # loss/累积步数，使一次更新等价于对所有微批求均值。
                    # DDP只在最后一个微批同步，之前的梯度留在本地累积。
                    (loss / a.grad_accum).backward()
                    total += loss.detach() / a.grad_accum
            grad_norm = model.clip_grad_norm_(1.0) if a.strategy == "fsdp" else \
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # FSDP范数需要跨分片归约；普通clip_grad_norm无法得到全模型范数。
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("非有限梯度，检查学习率/输入/精度")
            optimizer.step()
            synchronize(device)
            seconds = torch.tensor(time.perf_counter() - start, device=device)
            peak = torch.tensor(torch.cuda.max_memory_allocated(device) / 2**30
                                if device.type == "cuda" else 0.0, device=device)
            if distributed:
                # loss按副本平均；步时/显存取最慢或最大副本，不能只看rank0。
                dist.all_reduce(total)
                total /= world
                dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            tokens = a.batch_size * a.seq_len * a.grad_accum * world
            record = {"step": step + 1, "loss": total.item(), "lr": lr,
                      "grad_norm_before_clip": grad_norm.item(),
                      "step_seconds_max": seconds.item(), "global_tokens": tokens,
                      "global_tokens_per_second": tokens / seconds.item(),
                      "max_gpu_peak_allocated_gib": peak.item()}
            records.append(record)
            if rank == 0:
                with (output / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
                if step == 0 or (step + 1) % 10 == 0 or step + 1 == a.steps:
                    print(json.dumps(record), flush=True)
        final = evaluate()
        if not a.no_save:
            if a.strategy == "fsdp":
                # 所有rank都参与收集，只有rank0持有完整CPU权重并写盘。
                with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                                         FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
                    weights = model.state_dict()
            else:
                weights = base.state_dict()
            if rank == 0:
                torch.save({"config": asdict(config), "model": weights,
                            "step": a.steps, "note": "weights only; no optimizer resume"},
                           output / "model.pt")
        if rank == 0:
            # 吞吐统计固定丢前3个计时step（不足4步则全保留），不是按--warmup切片；
            # --warmup只控制上面的学习率爬升。汇总用总token/总秒数，非逐步速率平均。
            measured = records[3:] or records
            throughput = sum(r["global_tokens"] for r in measured) / \
                sum(r["step_seconds_max"] for r in measured)
            summary = {"strategy": a.strategy, "world_size": world, "parameters": parameters,
                       "device": str(device), "backend": runtime.backend,
                       "global_batch_size": a.batch_size * a.grad_accum * world,
                       "initial_val_loss": initial, "final_val_loss": final,
                       "global_tokens_per_second_after_warmup": throughput,
                       "peak_allocated_gib": max(r["max_gpu_peak_allocated_gib"] for r in records),
                       "precision": "bf16 autocast, fp32 parameters" if bf16 else "fp32",
                       "data": str(a.text_file) if a.text_file else "synthetic cyclic tokens",
                       "evaluation_scope": "实现/数值/吞吐验证，不是语言能力评测"}
            report(summary, output / "summary.json")
    finally:
        # 即便训练报错也释放通信组，避免下一次作业残留进程间状态。
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
