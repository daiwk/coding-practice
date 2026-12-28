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
    """一次顺序装箱的五个CPU张量字段；B为箱数、L为固定block_size。

    四个整数表均torch.long，allowed为bool[B,1,L,L]且行=query列=key；
    labels已与当前logit对齐，-100不监督，和pad token=0是两种不同用途。
    不含模型状态；数据类不额外复制或验证传入张量。
    """
    tokens: torch.Tensor       # [B,L]，pad=0
    labels: torch.Tensor       # [B,L]，已对齐当前 logit；不可再次 shift
    segments: torch.Tensor     # [B,L]，文档编号；pad=-1
    positions: torch.Tensor    # [B,L]，每篇文档从0开始
    allowed: torch.Tensor      # [B,1,L,L]，True=可见


def pack_documents(documents, block_size=8):
    """documents为非空文档列表，每篇为正int token序列且以EOS=2结束。

    block_size=L须正整数；顺序整篇装箱、不切文档，过长或非法token报ValueError。
    返回Packed：tokens/labels/segments/positions为long[B,L]，allowed为
    bool[B,1,L,L]；B由装箱决定，pad用0、segment用-1，文档内位置重置为0。
    单EOS文档合法但无监督目标；不修改输入、不采样、不读取外部文本。
    """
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
        """闭包：把B行长度<=block_size的int列表右补fill，返回CPU long[B,L]。"""
        return torch.tensor([row + [fill] * (block_size - len(row)) for row in values], dtype=torch.long)

    tokens, segments = padded(rows, 0), padded(segs, -1)
    length = torch.arange(block_size)
    # [B,L,1]对[B,1,L]广播为[B,L,L]，比较的是query/key两处文档编号。
    # pad编号同为-1也会相等，故必须再结合real分别去掉无效query和key。
    same_doc = segments[:, :, None] == segments[:, None, :]
    real = segments >= 0
    allowed = (same_doc & real[:, :, None] & real[:, None, :] &
               (length[None, :] <= length[:, None]))[:, None]
    return Packed(tokens, padded(labels, IGNORE), segments, padded(pos, 0), allowed)


class PackedLM(nn.Module):
    """只用于验证语义：单层单头残差注意力，无 dropout，无训练循环。"""
    def __init__(self, vocab=16, dim=8, backend="manual"):
        """建立词表vocab、特征dim的查表/QKV/输出头；dim须偶数以支持RoPE。

        状态只有随机初始化的模型参数与backend字符串，不保留上次的Packed数据。
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.output = nn.Linear(dim, vocab, bias=False)
        self.backend = backend

    def forward(self, packed):
        """Packed中的long tokens=[B,L] -> 浮点logits=[B,L,vocab]，不计算loss。

        packed各字段须与模型同设备，token在词表内，positions=[B,L]。
        padding query全屏蔽时注意力输出为0，但残差/输出头仍可能给出非零logits，
        所以loss还必须用labels=-100排除pad，不能只看注意力mask。
        """
        x = self.embedding(packed.tokens)
        # x=[B,L,D]投影成[B,L,3D]，沿特征拆三份，再插入头轴H=1：
        # Q/K/V各[B,1,L,D]。不是在L轴拆成三段token。
        q, k, v = [part[:, None] for part in self.qkv(x).chunk(3, dim=-1)]
        # positions 是 [B,L]；本课逐行旋转以保持实现清晰。
        q = torch.cat([rotate(q[b:b+1], positions) for b, positions in enumerate(packed.positions)])
        k = torch.cat([rotate(k[b:b+1], positions) for b, positions in enumerate(packed.positions)])
        y = attention(q, k, v, packed.allowed, self.backend).squeeze(1)
        return self.output(x + y)


def loss_sum(logits, labels):
    """浮点logits=[...,V]与同前缀shape的long labels=[...] -> (总NLL,有效数)。

    labels必须为[0,V)或IGNORE=-100；返回总NLL为0维Tensor（单位nat），
    有效数为Python int。半精度选中logits升FP32，double保持double。
    空目标用logits.sum()*0保留计算图，反传得0而非mean(empty)的NaN。
    不再shift标签；布尔索引将所有有效位置合并为[Nvalid,V]再求sum。
    """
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
    """对同一model及可重复遍历的Packed列表累积一次窗口梯度，不执行step。

    正确分母是整窗口有效目标数；wrong_mean=True故意使用微批均值再平均作反例。
    会先清model.grad再逐微批backward；返回按parameters顺序拼接的一维梯度
    Tensor[P]，P为总参数元素数（假设每个参数参与计算），dtype/设备同模型。
    全窗口0目标时返回None，调用方必须连AdamW衰减一起跳过，不能照常step。
    """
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
    """无形参：种子23、线程1，装两篇[5,6,2]/[7,2]验证损失与累积梯度。

    返回dict：seed/valid_targets为int；tokens/labels/positions为1×8 int表；
    micro_valid_targets为2个int；mean_nll、packed_vs_separate_loss_sum_abs_error、
    wrong_mean_gradient_l2_error为float；loss_unit为str。不打印，入口才序列化。
    """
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
