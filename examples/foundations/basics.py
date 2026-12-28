"""能手算的向量、概率、监督信号与产品计量。没有调用语言模型服务。"""
import math
from decimal import Decimal

import torch
from torch.nn import functional as F

from interview.foundations.attention_lab import stable_masked_softmax
from llm_lab.model import ModelConfig, TinyLM
from ._runner import run


def vector_demo():
    """无形参：float64输入x形状[1,2]、W形状[2,2]，核对线性层与逐项乘加。

    x只有一行，数值[2,3]；输出形状[1,2]，数值[8,3]。返回dict中的
    input_B_Din/output均为1×2 float列表，weight_Dout_Din为2×2 float列表；
    只构造局部数据并断言，不打印。这里[1,2]的shape分别指批数1、特征数2。
    """
    # 讲义用列向量 y=Wx；PyTorch 的批输入 [B,Din] 则写 x @ W.T。
    x = torch.tensor([[2., 3.]], dtype=torch.float64)
    w = torch.tensor([[1., 2.], [0., 1.]], dtype=torch.float64)
    y = F.linear(x, w)
    itemwise = torch.tensor([[sum(w[i, j] * x[0, j] for j in range(2))
                             for i in range(2)]])
    torch.testing.assert_close(y, itemwise)
    assert y.tolist() == [[8., 3.]]
    return {"input_B_Din": x.tolist(), "weight_Dout_Din": w.tolist(), "output": y.tolist()}


def embedding_demo():
    """无形参：手写[3,2]双精度词表，long ID=[1,1,2]查出[3,2]。

    求和反传到局部table，重复ID=1的梯度累加为[2,2]；查询形状[2]与文档[2,2]
    余弦沿特征轴比较方向，不比较长度。返回dict：cosine_A_B为2个float，
    lookup_ids为3个int，table_gradient_repeated_id_adds为3×2 float表，
    scope为str；不训练全模型，不打印。
    """
    # 输入 embedding 是整数 ID 查表，不是把 ID 的数值大小当语义距离。
    table = torch.tensor([[1., 0.], [1., 1.], [0., 1.]], dtype=torch.float64,
                         requires_grad=True)
    ids = torch.tensor([1, 1, 2])
    F.embedding(ids, table).sum().backward()
    assert table.grad.tolist() == [[0., 0.], [2., 2.], [1., 1.]]
    q = table.detach()[0]
    docs = table.detach()[1:]
    # q[None]=[1,2]在文档轴广播到[2,2]；沿最后的2个特征求余弦得[2]。
    cosine = F.cosine_similarity(q[None], docs, dim=-1)
    torch.testing.assert_close(cosine, F.cosine_similarity(q[None], docs * 2, dim=-1))
    torch.testing.assert_close(cosine, torch.tensor([1/math.sqrt(2), 0.], dtype=torch.float64))
    return {"cosine_A_B": cosine.tolist(), "lookup_ids": ids.tolist(),
            "table_gradient_repeated_id_adds": table.grad.tolist(),
            "scope": "手设向量，只验证查表与余弦，未证明语义检索质量"}


def softmax_demo():
    """无形参：将float64的[1,3]分数[2,1,0]归一化，和框架及平移后对照。

    返回dict：logits/probabilities是1×3 float表，sum是概率和float，
    shift_by_10000_unchanged为bool；无外部输入、不打印。
    """
    logits = torch.tensor([[2., 1., 0.]], dtype=torch.float64)
    allowed = torch.ones_like(logits, dtype=torch.bool)
    p = stable_masked_softmax(logits, allowed)
    torch.testing.assert_close(p, torch.softmax(logits, dim=-1))
    torch.testing.assert_close(p, stable_masked_softmax(logits+10000, allowed))
    assert abs(p.sum().item()-1) < 1e-12
    return {"logits": logits.tolist(), "probabilities": p.tolist(), "sum": p.sum().item(),
            "shift_by_10000_unchanged": True}


def next_token_demo():
    """无形参：手设两步二叉概率树，验证局部贪心不等于最佳联合路径。

    first=[2]、second=[2,2]为float64；second每行是给定首token后的条件分布。
    返回dict：conditional_probabilities/joint均2×2 float表，greedy_path_probability/
    best_path_probability为float；inputs/labels各3个int，scope为str；不采样或打印。
    """
    # 显式枚举两步条件树。贪心先选 A，却不一定选到整条路径概率最大的序列。
    first = torch.tensor([0.6, 0.4], dtype=torch.float64)
    second = torch.tensor([[0.5, 0.5], [0.9, 0.1]], dtype=torch.float64)
    # [2,1]*[2,2]：第i行统一乘P(首步=i)，得到每条两步路径的联合概率。
    joint = first[:, None] * second
    torch.testing.assert_close(joint.sum(), torch.tensor(1., dtype=torch.float64))
    assert joint.argmax().item() == 2 and joint[0, 0] < joint[1, 0]
    # teacher forcing 的每个 logit 对齐下一个 token，不能把输入原样当标签。
    tokens = [0, 1, 2, 3]
    inputs, labels = tokens[:-1], tokens[1:]
    assert inputs == [0, 1, 2] and labels == [1, 2, 3]
    return {"conditional_probabilities": second.tolist(), "joint": joint.tolist(),
            "greedy_path_probability": joint[0, 0].item(),
            "best_path_probability": joint[1, 0].item(), "inputs": inputs, "labels": labels,
            "scope": "手设条件概率树，不是训练出的语言模型"}


def cross_entropy_demo():
    """无形参：用logits=[1,3]双精度、target=[1]长整型核对NLL与导数。

    返回dict中nll_nat/ppl/weighted_nll/weighted_ppl均为float，分别是单目标
    自然对数损失、其困惑度、10/90目标加权损失及其困惑度；logit_gradient
    为1×3 float列表。只对局部logits反传，不打印；PPL无单位，NLL单位nat。
    """
    # p=[1/2,1/4,1/4]，正确词为第二项。NLL=ln4 nat，PPL=4。
    logits = torch.tensor([[math.log(2), 0., 0.]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([1])
    manual = torch.logsumexp(logits, dim=-1).mean() - logits[0, 1]
    reference = F.cross_entropy(logits, target)
    torch.testing.assert_close(manual, reference)
    manual.backward()
    expected_grad = logits.detach().softmax(-1) - F.one_hot(target, 3)
    torch.testing.assert_close(logits.grad, expected_grad)
    assert abs(manual.exp().item()-4) < 1e-12
    # 10 个 token 的平均 loss=1，90 个的=2；不能把两个 batch 等权。
    weighted = (10*1 + 90*2)/100
    assert weighted == 1.9 and weighted != (1+2)/2
    return {"nll_nat": manual.item(), "ppl": manual.exp().item(),
            "logit_gradient": logits.grad.tolist(), "weighted_nll": weighted,
            "weighted_ppl": math.exp(weighted)}


def gradient_demo():
    """无形参：标量float64参数w=0拟合目标3，对比学习率.1和1.1的一步。

    返回dict的loss_before/gradient/w_after/loss_after/too_large_lr_loss均为
    Python float；在局部w.grad中写入导数但不原地优化w，不打印。
    """
    w = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    loss = (w-3).square()
    loss.backward()
    after = w.detach()-0.1*w.grad
    assert w.grad.item() == -6 and abs(after.item()-0.6) < 1e-12
    # eta=1.1 的步长越过最优点，二次误差放大；负梯度方向只保证足够小步有效。
    too_far = w.detach()-1.1*w.grad
    assert (too_far-3).square() > loss
    return {"loss_before": loss.item(), "gradient": w.grad.item(), "w_after": after.item(),
            "loss_after": (after-3).square().item(), "too_large_lr_loss": (too_far-3).square().item()}


def backprop_demo():
    """无形参：标量链h=w*x、y=v*h，用x=2,w=3,v=4、目标20核对链式法则。

    w/v为float64叶子；两次backward累加.grad。返回dict中的h/y/loss为float，
    dw_one_backward/dv_one_backward为首次导数float，dw_two_backwards_without_zero_grad
    为累积导数float；不打印或修改外部模型。
    """
    w = torch.tensor(3., dtype=torch.float64, requires_grad=True)
    v = torch.tensor(4., dtype=torch.float64, requires_grad=True)
    x, target = 2., 20.
    h = w*x
    y = v*h
    loss = 0.5*(y-target).square()
    loss.backward()
    assert (y.item(), loss.item(), w.grad.item(), v.grad.item()) == (24., 8., 32., 24.)
    # backward 会累加而非覆盖 .grad；第二个微批也贡献相同导数。
    (0.5*(v*w*x-target).square()).backward()
    assert w.grad.item() == 64 and v.grad.item() == 48
    return {"h": h.item(), "y": y.item(), "loss": loss.item(),
            "dw_one_backward": 32., "dv_one_backward": 24.,
            "dw_two_backwards_without_zero_grad": w.grad.item()}


def training_demo():
    """无形参：种子31建8维单层TinyLM，long tokens=[1,4]内容[0,3,4,2]。

    输入前三词产生logits=[1,3,8]，后三词为3个监督标签；比较inference_mode
    不变权重与真实SGD步。会设全局种子并更新局部模型，不打印。
    返回dict：inference_weight_change/valid_next_token_targets/dense_flops_ratio_6ND_over_2ND
    为int，training_weight_delta_l2为float，scope为str。
    """
    torch.manual_seed(31)
    model = TinyLM(ModelConfig(vocab_size=8, dim=8, heads=2, kv_heads=1,
                              hidden_dim=12, layers=1)).double()
    tokens = torch.tensor([[0, 3, 4, 2]])
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.eval()
    with torch.inference_mode():
        logits, _ = model(tokens[:, :-1])
    assert not logits.requires_grad
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters())
    # eval() 只影响 dropout 等模块，不会禁用梯度；训练还须 backward + step。
    model.train()
    logits, _ = model(tokens[:, :-1])
    # [B,T,V]=[1,3,8]合并批/位置为[3,8]；标签[1,3]同步展成[3]，
    # 词表轴保留，不能把logits所有轴一起flatten。
    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    delta = sum((p-before[n]).square().sum().item() for n, p in model.named_parameters())**0.5
    assert delta > 0
    return {"inference_weight_change": 0, "training_weight_delta_l2": delta,
            "valid_next_token_targets": 3, "dense_flops_ratio_6ND_over_2ND": 3,
            "scope": "FLOPs 比值是忽略注意力配对与重算的稠密矩阵近似"}


def context_budget(window, *, system, history, evidence, output):
    """返回整数剩余token数：window减系统/历史/证据/预留输出四部分。

    参数全为非负Python int（不接受bool），window须>0，否则ValueError。
    负余额保留给调用者决策，不偷偷截断资料，也不调用分词器实测文本长度。
    """
    values = (window, system, history, evidence, output)
    if any(type(x) is not int or x < 0 for x in values) or window == 0:
        raise ValueError("预算必须是非负整数，窗口为正")
    return window-system-history-evidence-output


def context_demo():
    """无形参：手设8192窗口对比历史4000/5000时的预算，不打印。

    返回dict的free_tokens=692与overflow_free_tokens=-308为int，scope为str；
    负数表示还需减去多少token，并不是负长度的有效上下文。
    """
    free = context_budget(8192, system=500, history=4000, evidence=2000, output=1000)
    assert free == 692
    overflow = context_budget(8192, system=500, history=5000, evidence=2000, output=1000)
    assert overflow == -308
    return {"free_tokens": free, "overflow_free_tokens": overflow,
            "scope": "只做上下文预算核算；没有修改参数，也没有实现持久记忆"}


def cost_demo():
    """无形参：教学单价下核算1000输入+500输出token及两模型每成功成本。

    局部用Decimal避免金额二进制舍入；返回call_cost_yuan/A_yuan_per_success/
    B_yuan_per_success三个十进制金额字符串与scope字符串，不打印或计费。
    """
    # 金额用 Decimal，单位：元/token。独立、同分布、无限重试时 E[cost]=c/p。
    c = 1000*Decimal("0.00001") + 500*Decimal("0.00002")
    a, b = c/Decimal("0.5"), Decimal("0.03")/Decimal("0.9")
    assert c == Decimal("0.02") and b < a
    return {"call_cost_yuan": str(c), "A_yuan_per_success": str(a),
            "B_yuan_per_success": str(b),
            "scope": "教学单价，非服务报价；c/p 不含人工、相关失败、工具成本或重试上限"}


def classification_metrics(truth, predicted):
    """等长非空的0/1标签列表 -> dict；不接受非二元值或长度不匹配。

    tp/fp/fn为Python int；precision、recall为float，分母0时为None。
    这两个指标不是总体accuracy；本函数不修改列表，不含阈值选择或打印。
    """
    if not truth or len(truth) != len(predicted) or any(x not in (0, 1) for x in truth+predicted):
        raise ValueError("需要等长非空二元标签")
    tp = sum(t == p == 1 for t, p in zip(truth, predicted))
    fp = sum(t == 0 and p == 1 for t, p in zip(truth, predicted))
    fn = sum(t == 1 and p == 0 for t, p in zip(truth, predicted))
    # 未预测正例时 precision 没有定义，不能包装成 100%。
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn) if tp+fn else None}


def evaluation_demo():
    """无形参：固定35条标签得precision=.75/recall=.5，再看90/10样本切片。

    返回classification_metrics五个键，另有overall_accuracy_A_B和
    critical_accuracy_A_B两组长度2的float列表；整体相同不表示关键切片相同。
    无随机数据或打印。
    """
    result = classification_metrics([1]*30+[0]*5, [1]*15+[0]*15+[1]*5)
    assert result["precision"] == 0.75 and result["recall"] == 0.5
    # 固定两个切片，整体都是90%，关键切片退化会被抵消。
    a, b = [86, 4], [89, 1]  # 90个普通样本，10个关键样本
    assert sum(a) == sum(b) == 90 and b[1]/10 < a[1]/10
    return {**result, "overall_accuracy_A_B": [0.9, 0.9],
            "critical_accuracy_A_B": [0.4, 0.1]}


def abstention_demo():
    """无形参：手写100题正确性，按回答100/80/50题回放拒答指标。

    返回dict：replay为3个记录，每项answered为int、coverage与accuracy_answered
    为float；scope为str。不计算模型置信度、不发请求、不打印。
    """
    # 固定标注回放，不拿模型自己的 token 概率当事实正确率。
    # 前50题48对，次30题24对，最后20题4对；模拟按证据信号筛选。
    correct = [1]*48+[0]*2+[1]*24+[0]*6+[1]*4+[0]*16
    records = [{"answered": n, "coverage": n/100, "accuracy_answered": sum(correct[:n])/n}
               for n in (100, 80, 50)]
    assert records[1]["accuracy_answered"] == 0.9 and records[2]["accuracy_answered"] == 0.96
    assert records[2]["coverage"] < records[1]["coverage"]
    return {"replay": records, "scope": "手设已标注数据，仅验证拒答的覆盖率/准确率权衡；没有消除幻觉"}


CASES = {"vectors": vector_demo, "embedding": embedding_demo, "softmax": softmax_demo,
         "next-token": next_token_demo, "cross-entropy": cross_entropy_demo,
         "gradient": gradient_demo, "backprop": backprop_demo, "training": training_demo,
         "context": context_demo, "cost": cost_demo, "evaluation": evaluation_demo,
         "abstention": abstention_demo}

if __name__ == "__main__":
    run(CASES)
