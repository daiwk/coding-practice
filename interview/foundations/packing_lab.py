"""练习 B：整文档 packing、隔离 next-token 目标与 token 加权累积。"""
from dataclasses import dataclass
import json

import torch
from torch import nn
from torch.nn import functional as F

from .attention_lab import attention, rotate

IGNORE = -100


@dataclass
class Packed:
    tokens: torch.Tensor       # [B,L]，pad=0
    labels: torch.Tensor       # [B,L]，已对齐当前 logit；不可再次 shift
    segments: torch.Tensor     # [B,L]，文档编号；pad=-1
    positions: torch.Tensor    # [B,L]，每篇文档从0开始
    allowed: torch.Tensor      # [B,1,L,L]，True=可见


def pack_documents(documents, block_size=8):
    """顺序装箱，不切文档；输入自带 EOS=2；拒绝过长文档而非静默截断。"""
    if not documents or block_size <= 0:
        raise ValueError("nonempty documents and block_size > 0 required")
    rows, segs, pos, labels = [[]], [[]], [[]], [[]]
    for doc_id, document in enumerate(documents):
        document = list(document)
        if not document or document[-1] != 2 or any(type(x) is not int or x < 1 for x in document):
            raise ValueError("each document needs positive integer tokens ending with EOS=2")
        if len(document) > block_size:
            raise ValueError("document longer than block: split explicitly before packing")
        if len(rows[-1]) + len(document) > block_size:
            rows.append([]); segs.append([]); pos.append([]); labels.append([])
        rows[-1].extend(document)
        segs[-1].extend([doc_id] * len(document))
        pos[-1].extend(range(len(document)))
        # logits at token_i predicts token_(i+1) only inside the same document。
        labels[-1].extend(document[1:] + [IGNORE])

    def padded(values, fill):
        return torch.tensor([row + [fill] * (block_size - len(row)) for row in values], dtype=torch.long)

    tokens, segments = padded(rows, 0), padded(segs, -1)
    length = torch.arange(block_size)
    same_doc = segments[:, :, None] == segments[:, None, :]
    real = segments >= 0
    allowed = (same_doc & real[:, :, None] & real[:, None, :] &
               (length[None, :] <= length[:, None]))[:, None]
    return Packed(tokens, padded(labels, IGNORE), segments, padded(pos, 0), allowed)


class PackedLM(nn.Module):
    """只用于验证语义：单层单头残差注意力，无 dropout，无训练循环。"""
    def __init__(self, vocab=16, dim=8, backend="manual"):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.output = nn.Linear(dim, vocab, bias=False)
        self.backend = backend

    def forward(self, packed):
        x = self.embedding(packed.tokens)
        q, k, v = [part[:, None] for part in self.qkv(x).chunk(3, dim=-1)]
        # positions 是 [B,L]；本课逐行旋转以保持实现清晰。
        q = torch.cat([rotate(q[b:b+1], positions) for b, positions in enumerate(packed.positions)])
        k = torch.cat([rotate(k[b:b+1], positions) for b, positions in enumerate(packed.positions)])
        y = attention(q, k, v, packed.allowed, self.backend).squeeze(1)
        return self.output(x + y)


def loss_sum(logits, labels):
    """自然对数 NLL 总和（nat）和有效目标数；空目标返回连图的0，绝不 mean(empty)。"""
    if logits.shape[:-1] != labels.shape or labels.dtype != torch.long:
        raise ValueError("labels must be long with shape logits.shape[:-1]")
    valid = labels != IGNORE
    if ((labels[valid] < 0) | (labels[valid] >= logits.shape[-1])).any():
        raise ValueError("target outside vocabulary")
    if valid.any():
        selected = logits[valid]
        # 半精度的 logsumexp 用 FP32；double 对拍保留 double。
        if selected.dtype in (torch.float16, torch.bfloat16):
            selected = selected.float()
        total = F.cross_entropy(selected, labels[valid], reduction="sum")
    else:
        total = logits.sum() * 0
    return total, int(valid.sum())


def accumulated_gradients(model, microbatches, wrong_mean=False):
    """一次优化步前的梯度；正确分母是整窗口有效目标数，而非微批个数。"""
    total_count = sum(int((p.labels != IGNORE).sum()) for p in microbatches)
    model.zero_grad(set_to_none=True)
    if total_count == 0:
        return None  # 调用者应跳过 optimizer.step，包括 AdamW 的权重衰减。
    for packed in microbatches:
        total, count = loss_sum(model(packed), packed.labels)
        denominator = max(count, 1) * len(microbatches) if wrong_mean else total_count
        (total / denominator).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def demo():
    torch.manual_seed(23)
    torch.set_num_threads(1)
    documents = [[5, 6, 2], [7, 2]]
    packed = pack_documents(documents)
    model = PackedLM().double()
    total, count = loss_sum(model(packed), packed.labels)
    separate = [pack_documents([d]) for d in documents]
    reference = sum(loss_sum(model(p), p.labels)[0] for p in separate)
    torch.testing.assert_close(total, reference, atol=1e-10, rtol=1e-9)
    micros = [pack_documents([[5, 2]]), pack_documents([[7, 8, 9, 2]])]
    correct = accumulated_gradients(model, micros)
    biased = accumulated_gradients(model, micros, wrong_mean=True)
    return {"seed": 23, "tokens": packed.tokens.tolist(), "labels": packed.labels.tolist(),
            "positions": packed.positions.tolist(), "valid_targets": count,
            "loss_unit": "nat / valid target token", "mean_nll": (total / count).item(),
            "packed_vs_separate_loss_sum_abs_error": (total - reference).abs().item(),
            "micro_valid_targets": [1, 3],
            "wrong_mean_gradient_l2_error": (correct - biased).norm().item()}


if __name__ == "__main__":
    print(json.dumps(demo(), ensure_ascii=False, indent=2))
