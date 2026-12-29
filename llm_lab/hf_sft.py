"""P1：单卡 Hugging Face + PEFT LoRA；--tiny 使用随机 Qwen2，无需下载模型。"""
import argparse
import json
from pathlib import Path
import random

import torch

from .common import device_for, report, seed_all
from .posttrain import completion_batch


def read_records(path):
    """读取JSONL文件path（字符串或Path），返回按文件顺序的记录dict列表。

    空行跳过，每条应为JSON对象且有非空字符串prompt/response，其他字段保留。
    空文件/对象字段非法抛ValueError；非对象记录可能在.get处抛AttributeError。
    JSON语法或读取错误原样抛出；只读取不改文件。
    这里只校验文本结构，不做token化、训练/验证去重或最大长度截断。
    """
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not records or any(not isinstance(r.get("prompt"), str) or
                          not isinstance(r.get("response"), str) or
                          not r["prompt"] or not r["response"] for r in records):
        raise ValueError("JSONL 每行需要非空字符串 prompt 和 response")
    return records


def main():
    """运行单设备HF+PEFT LoRA训练CLI，打印汇总且保存adapter，正常返回None。

    无函数参数，路径/步数/批量/设备等从CLI读取；需要transformers/peft等
    可选依赖，缺少时SystemExit提示。--tiny构造随机两层Qwen2（256词表、
    隐宽64、4查询头/2个KV头），按UTF-8字节建批且不下载模型；否则可能联网
    加载指定tokenizer/基模。只训练q_proj/v_proj的LoRA，不更新完整基模。
    重设全局RNG/线程，拒绝训练/验证prompt交集，比较前后回答token的NLL。
    会创建--output目录、写adapter及summary.json；有tokenizer时也保存它，
    检查同设备有限梯度和非零adapter更新，保存后另命名载入同一基座对拍logits。
    非真实任务能力验收，也不保证短程训练的验证loss必然下降。
    """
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
    model_device = next(model.parameters()).device
    assert all(p.device == model_device for p in model.parameters())
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    train, validation = read_records(a.data), read_records(a.validation_data)
    if set(r["prompt"] for r in train) & set(r["prompt"] for r in validation):
        raise ValueError("训练/验证 prompt 重叠，请重新划分数据")
    rng = random.Random(42)

    def batch(records):
        """将非空prompt/response记录列表变为模型可直接接收的三个[B,T]张量。

        B=len(records)，T为本批最长拼接长度（截断后<=max_length）；设备用外层
        device。返回字典含input_ids、labels、attention_mask三个同形状张量：
        前两者为int64，input_ids是词表ID，labels在prompt/padding处为-100；
        attention_mask在tiny路径是bool、tokenizer路径是0/1整数。
        HF模型内部做next-token移位，故这里labels仍与input_ids同位置，不再预移。
        tiny用字节ID和末尾换行；真实tokenizer使用聊天模板或Answer前缀。
        模板token前缀不一致/截断后无回答时抛ValueError，不修改原记录或打印。
        """
        if tokenizer is None:
            tokens, labels = completion_batch([r["prompt"] for r in records],
                                             [r["response"] for r in records], device)
            tokens, labels = tokens[:, :a.max_length], labels[:, :a.max_length]
            if not (labels[:, 1:] != -100).any(dim=1).all():
                raise ValueError("max-length 截断了全部有效回答标签")
            # tiny按ID=0判断padding；若文本真含NUL字节0，它也会被当成不可见，
            # 这是教学字节编码的边界。真实tokenizer分支另按有效长度建mask。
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
            # labels仍与输入逐位置同长，但屏蔽prefix；模型内部logits[:,t]
            # 对齐labels[:,t+1]，因此验证/计数也必须从labels[:,1:]开始。
            targets.append([-100] * len(prefix) + full[len(prefix):])
        # attention_mask忽略padding输入，labels=-100忽略prompt/padding监督。
        length = max(map(len, rows))
        inputs = torch.full((len(rows), length), tokenizer.pad_token_id, device=device)
        labels, mask = torch.full_like(inputs, -100), torch.zeros_like(inputs)
        # [B,T]右填充后逐行写有效前缀；不能仅用input_ids!=pad判断真实分支，
        # 因为pad可复用eos ID，真实结束token本身仍应保留attention和监督。
        for i, row in enumerate(rows):
            inputs[i, :len(row)] = torch.tensor(row, device=device)
            labels[i, :len(row)] = torch.tensor(targets[i], device=device)
            mask[i, :len(row)] = 1
        return {"input_ids": inputs, "attention_mask": mask, "labels": labels}

    @torch.no_grad()
    def evaluate():
        """在外层validation完整题集上返回有效回答token加权的NLL float。

        无参数；通过batch生成[B,T]输入，模型给零维mean loss，乘该批有效
        labels[:,1:]计数还原总和，再除全验证集token数。关闭梯度，临时设eval，
        完成后切回train（不是恢复任意原模式）；不更新参数、不打印或保存文件。
        """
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
    initial_adapter = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    max_gradient = 0.0
    for _ in range(a.steps):
        b = batch([rng.choice(train) for _ in range(a.batch_size)])
        loss = model(**b).loss
        if not torch.isfinite(loss):
            raise FloatingPointError("非有限 SFT loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
                assert param.grad.device == param.device == b["input_ids"].device
                max_gradient = max(max_gradient, param.grad.abs().max().item())
            else:
                assert param.grad is None, name
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    after = evaluate()
    update = max((p.detach()-initial_adapter[n]).abs().max().item()
                 for n, p in model.named_parameters() if n in initial_adapter)
    assert max_gradient > 0 and update > 0, "LoRA 梯度/参数更新必须非零"
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    # 用同一冻结基座加载磁盘adapter，避免重新随机初始化基座造成伪差异。
    model.eval()
    with torch.no_grad():
        saved_logits = model(**b).logits
        model.load_adapter(out / "adapter", adapter_name="roundtrip")
        model.set_adapter("roundtrip")
        loaded_logits = model(**b).logits
        torch.testing.assert_close(saved_logits, loaded_logits, atol=1e-6, rtol=1e-5)
        reload_error = (saved_logits-loaded_logits).abs().max().item()
    if tokenizer is not None:
        tokenizer.save_pretrained(out / "adapter")
    report({"base": "random tiny Qwen2" if a.tiny else a.model,
            "device": str(b["input_ids"].device), "input_shape": list(b["input_ids"].shape),
            "model_device": str(model_device),
            "logits_shape": list(loaded_logits.shape), "logits_device": str(loaded_logits.device),
            "max_abs_adapter_gradient": max_gradient, "max_abs_adapter_update": update,
            "adapter_reload_max_logit_error": reload_error,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "validation_nll_before": before, "validation_nll_after": after,
            "last_train_loss": loss.item(), "adapter": str(out / "adapter"),
            "scope": "教学数据和短程训练，只验证模型接入/标签掩码/adapter保存"}, out / "summary.json")


if __name__ == "__main__":
    main()
