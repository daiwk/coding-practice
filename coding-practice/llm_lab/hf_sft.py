"""P1：单卡 Hugging Face + PEFT LoRA；--tiny 使用随机 Qwen2，无需下载模型。"""
import argparse
import json
from pathlib import Path
import random

import torch

from .common import device_for, report, seed_all
from .posttrain import completion_batch


def read_records(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not records or any(not isinstance(r.get("prompt"), str) or
                          not isinstance(r.get("response"), str) or
                          not r["prompt"] or not r["response"] for r in records):
        raise ValueError("JSONL 每行需要非空字符串 prompt 和 response")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--data", default="data/sft_train.jsonl")
    p.add_argument("--validation-data", default="data/sft_val.jsonl")
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--output", default="outputs/hf-lora")
    a = p.parse_args()
    if min(a.steps, a.batch_size, a.rank, a.max_length, a.lr) <= 0:
        p.error("步数/批量/rank/长度/lr > 0")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        raise SystemExit("先运行 bash scripts/setup_hf.sh，再用 .venv/bin/python 执行") from e
    seed_all()
    device = device_for(a.device)
    if a.tiny:
        model = AutoModelForCausalLM.from_config(Qwen2Config(
            vocab_size=256, hidden_size=64, intermediate_size=176,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=512, pad_token_id=0, eos_token_id=10))
        tokenizer = None
    else:
        tokenizer = AutoTokenizer.from_pretrained(a.model)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.bfloat16 if device.type == "cuda" and
            torch.cuda.is_bf16_supported() else torch.float32,
            attn_implementation="sdpa")
    # 训练不使用生成KV缓存；LoRA只更新目标线性层的低秩适配参数。
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank,
                            target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                            bias="none", task_type="CAUSAL_LM")).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    train, validation = read_records(a.data), read_records(a.validation_data)
    if set(r["prompt"] for r in train) & set(r["prompt"] for r in validation):
        raise ValueError("训练/验证 prompt 重叠，请重新划分数据")
    rng = random.Random(42)

    def batch(records):
        if tokenizer is None:
            tokens, labels = completion_batch([r["prompt"] for r in records],
                                             [r["response"] for r in records], device)
            tokens, labels = tokens[:, :a.max_length], labels[:, :a.max_length]
            if not (labels[:, 1:] != -100).any(dim=1).all():
                raise ValueError("max-length 截断了全部有效回答标签")
            return {"input_ids": tokens, "attention_mask": tokens != 0, "labels": labels}
        rows, targets = [], []
        for r in records:
            if tokenizer.chat_template:
                user = [{"role": "user", "content": r["prompt"]}]
                prefix = tokenizer.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
                full = tokenizer.apply_chat_template(user + [
                    {"role": "assistant", "content": r["response"]}], tokenize=True)
                # 不能简单用字符串长度当token边界；必须验证模板的token前缀。
                if full[:len(prefix)] != prefix:
                    raise ValueError("chat template 的 assistant 前缀不一致；需按该模板实现标签掩码")
            else:
                prefix = tokenizer.encode(r["prompt"] + "\nAnswer:", add_special_tokens=False)
                # 明确在 token 边界拼接；此处是普通 completion 模板。
                full = prefix + tokenizer.encode(r["response"], add_special_tokens=False)
                if tokenizer.eos_token_id is not None:
                    full += [tokenizer.eos_token_id]
            full = full[:a.max_length]
            if len(full) <= len(prefix):
                raise ValueError("max-length 截断了所有回答 token，请增大长度或缩短 prompt")
            rows.append(full)
            targets.append([-100] * len(prefix) + full[len(prefix):])
        # attention_mask忽略padding输入，labels=-100忽略prompt/padding监督。
        length = max(map(len, rows))
        inputs = torch.full((len(rows), length), tokenizer.pad_token_id, device=device)
        labels, mask = torch.full_like(inputs, -100), torch.zeros_like(inputs)
        for i, row in enumerate(rows):
            inputs[i, :len(row)] = torch.tensor(row, device=device)
            labels[i, :len(row)] = torch.tensor(targets[i], device=device)
            mask[i, :len(row)] = 1
        return {"input_ids": inputs, "attention_mask": mask, "labels": labels}

    @torch.no_grad()
    def evaluate():
        model.eval()
        summed, count = 0.0, 0
        for start in range(0, len(validation), a.batch_size):
            b = batch(validation[start:start + a.batch_size])
            n = (b["labels"][:, 1:] != -100).sum().item()
            # HF返回有效token均值；按token数加权，避免把长短batch一视同仁。
            summed += model(**b).loss.item() * n
            count += n
        model.train()
        return summed / count

    before = evaluate()
    for _ in range(a.steps):
        b = batch([rng.choice(train) for _ in range(a.batch_size)])
        loss = model(**b).loss
        if not torch.isfinite(loss):
            raise FloatingPointError("非有限 SFT loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    after = evaluate()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    if tokenizer is not None:
        tokenizer.save_pretrained(out / "adapter")
    report({"base": "random tiny Qwen2" if a.tiny else a.model,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "validation_nll_before": before, "validation_nll_after": after,
            "last_train_loss": loss.item(), "adapter": str(out / "adapter"),
            "scope": "教学数据和短程训练，只验证模型接入/标签掩码/adapter保存"}, out / "summary.json")


if __name__ == "__main__":
    main()
