"""文档打包、有效监督加权、混合数据曝光与教学 scaling 曲线。"""
import math
import random
from collections import Counter
from dataclasses import replace

import torch

from interview.foundations.attention_lab import visible_mask
from interview.foundations.packing_lab import (
    IGNORE, PackedLM, accumulated_gradients, loss_sum, pack_documents,
)
from ._runner import run


def packing_demo():
    """无形参：种子59用两文档[5,6,2]/[7,2]装到长度6，验证隔离与独立前向。

    返回dict中tokens/labels_already_shifted/positions为1×6 int表，
    visible_key_count为6个int，input_utilization为float、supervised_targets为int，
    两个error字段为float；设置种子并构造局部模型，不打印、不更新权重。
    """
    torch.manual_seed(59)
    docs = [[5, 6, 2], [7, 2]]
    packed = pack_documents(docs, block_size=6)
    model = PackedLM().double()
    logits = model(packed)
    assert packed.labels.tolist() == [[6, 2, IGNORE, 2, IGNORE, IGNORE]]
    assert packed.allowed[0, 0].sum(-1).tolist() == [1, 2, 3, 1, 2, 0]
    # 每篇位置从0开始，且第二篇的首个 logit 不依赖第一篇，即使两篇共享一行。
    changed = pack_documents([[10, 11, 2], [7, 2]], block_size=6)
    torch.testing.assert_close(logits[:, 3:5], model(changed)[:, 3:5], atol=0, rtol=0)
    separate = [pack_documents([d], block_size=6) for d in docs]
    total, count = loss_sum(logits, packed.labels)
    reference = sum(loss_sum(model(p), p.labels)[0] for p in separate)
    torch.testing.assert_close(total, reference, atol=1e-11, rtol=1e-9)
    wrong_mask = visible_mask(6, 6)[None, None]
    leak = (model(replace(packed, allowed=wrong_mask))[:, 3:5]-
            model(replace(changed, allowed=wrong_mask))[:, 3:5]).abs().max().item()
    assert leak > 1e-4
    # 输入位置利用率不等于监督 token 利用率：每篇 EOS 的当前 logit 没有目标。
    return {"tokens": packed.tokens.tolist(), "labels_already_shifted": packed.labels.tolist(),
            "positions": packed.positions.tolist(), "visible_key_count": packed.allowed[0, 0].sum(-1).tolist(),
            "input_utilization": 5/6, "supervised_targets": count,
            "packed_separate_loss_error": (total-reference).abs().item(),
            "wrong_mask_cross_document_logit_error": leak}


def accumulation_demo():
    """无形参：种子61生成同一个PackedLM，对有效目标1/3的两个微批累积梯度。

    返回dict：valid_targets_per_microbatch为[1,3]两个int，window_denominator为int，
    correct_gradient_max_error/mean_of_micro_means_gradient_l2_error为float，
    all_ignored_skips_optimizer_step为bool；会重置局部model.grad但不step或打印。
    """
    torch.manual_seed(61)
    model = PackedLM().double()
    docs = [[5, 2], [7, 8, 9, 2]]
    micros = [pack_documents([d]) for d in docs]
    good = accumulated_gradients(model, micros).clone()
    # 整窗口4个有效目标；分别backward(sum_loss_i/4)，不除微批个数。
    batch = accumulated_gradients(model, [pack_documents(docs)]).clone()
    torch.testing.assert_close(good, batch, atol=1e-11, rtol=1e-9)
    wrong = accumulated_gradients(model, micros, wrong_mean=True)
    error = (good-wrong).norm().item()
    assert error > 1e-3
    empty = accumulated_gradients(model, [pack_documents([[2]])])
    assert empty is None
    return {"valid_targets_per_microbatch": [1, 3], "window_denominator": 4,
            "correct_gradient_max_error": (good-batch).abs().max().item(),
            "mean_of_micro_means_gradient_l2_error": error,
            "all_ignored_skips_optimizer_step": True}


def exposure(probabilities, budget, unique_tokens):
    """等长非空域配比/唯一token数列表 -> 每域(期望token量, 曝光轮数)元组列表。

    probabilities为有限非负数、和接近1，budget>0、每域unique_tokens>0。
    预算与唯一量使用同一token单位（可同时为Btoken）；epoch只是期望曝光，
    不保证均匀覆盖。参数非法抛ValueError，不抽样、不修改列表。
    """
    if len(probabilities) != len(unique_tokens) or not probabilities or budget <= 0:
        raise ValueError("同长非空配比与数据量，预算为正")
    if any(p < 0 or not math.isfinite(p) for p in probabilities) or not math.isclose(sum(probabilities), 1.):
        raise ValueError("配比非负且和为1")
    if any(u <= 0 for u in unique_tokens):
        raise ValueError("各域唯一 token 数为正")
    return [(p*budget, p*budget/u) for p, u in zip(probabilities, unique_tokens)]


def mixture_demo():
    """无形参：配比网页/代码=.7/.3，预算100B、唯一量90B/10B，做抽样反例。

    返回dict：domains为2个str；expected_Btokens_and_epochs为2个数值对，
    seed67_equal_length_draw_counts为域名到次数int的dict，exact_dedup_before_after
    为2个int，code_token_share_if_lengths_web2_code8为float，scope为str。
    用局部random.Random(67)抽10000次，不改全局种子、不读取真实语料或打印。
    """
    p = [0.7, 0.3]  # 网页、代码。以下以十亿 token 为单位。
    expected = exposure(p, budget=100, unique_tokens=[90, 10])
    assert expected[1] == (30., 3.)
    # 固定长度4的样本使按样本配比=按token配比；变长样本没有这个性质。
    rng = random.Random(67)
    draws = rng.choices(["web", "code"], weights=p, k=10000)
    counts = Counter(draws)
    assert abs(counts["code"]/10000-0.3) < 0.02
    # 精确去重不调用模糊语义模型；dict 保持首次出现的顺序。
    documents = ["code A", "web B", "code A", "code C"]
    unique = list(dict.fromkeys(documents))
    assert unique == ["code A", "web B", "code C"]
    # 只按文档数采样，各域平均长度不同，期望token权重就会偏移。
    token_code = (0.3*8)/(0.7*2+0.3*8)
    assert token_code > 0.6
    return {"domains": ["web", "code"], "expected_Btokens_and_epochs": expected,
            "seed67_equal_length_draw_counts": dict(counts), "exact_dedup_before_after": [4, len(unique)],
            "code_token_share_if_lengths_web2_code8": token_code,
            "scope": "固定样本长度的抽样与精确去重；不含近重复识别、授权/隐私过滤或真实域质量判断"}


def scaling_loss(n, d, *, e=1., a=3., b=12., alpha=0.5, beta=0.5):
    """标量教学损失e+a/n**alpha+b/d**beta -> 数值标量（常规输入返回float）。

    n为B参数、d为Btoken；a/b及幂指数alpha/beta均>0，e是常数底噪项。
    非正受限参数报ValueError；不拟合数据、不改变状态，不能作为真实质量预报。
    """
    if min(n, d, a, b, alpha, beta) <= 0:
        raise ValueError("参数、token、系数和幂指数为正")
    return e+a/n**alpha+b/d**beta


def scaling_demo():
    """无形参：固定ND=1000、合成系数3/12，核对最优点与预算×4的尺度变化。

    返回dict的budget_FLOPs/optimal_Bparameters/optimal_Btokens/teaching_loss均为
    float，单位分别FLOPs/B参数/Btoken/教学损失，scope为str；不训练或打印。
    """
    # ND=1000 (B参数×Btoken) => 6e21 FLOPs，注意两个十亿相乘是1e18。
    nd, a, b = 1000., 3., 12.
    optimum = math.sqrt(nd)*a/b  # alpha=beta=1/2 的解析驻点
    d = nd/optimum
    best = scaling_loss(optimum, d)
    assert best < scaling_loss(optimum*2, d/2)
    assert best < scaling_loss(optimum/2, d*2)
    # 检查导数的边际平衡，以及预算翻4倍时N、D各翻2倍。
    assert math.isclose(a/math.sqrt(optimum), b/math.sqrt(d))
    assert math.isclose(math.sqrt(4*nd)*a/b, 2*optimum)
    return {"budget_FLOPs": 6*nd*1e18, "optimal_Bparameters": optimum,
            "optimal_Btokens": d, "teaching_loss": best,
            "scope": "合成幂律系数的约束最优解；未拟合或外推真实模型"}


def data_scaling_demo():
    """无形参：相同100字节与总NLL比较两种分词口径、扩词分母和重复收益假设。

    返回dict：PPL_100tokens_50tokens为2个float；bits_per_byte_both、
    old_probability_mass_after_vocab_extension、old_target_extra_nll为float；
    loss_repeat_half_gain_single_no_gain按三种假设含3个float，scope为str。
    只用合成标量和长度9/10的双精度logits，不读取语料、训练或打印。
    """
    # 同一100字节文本、相同总NLL，分为100或50个token；PPL变而BPB不变。
    total_nll, byte_count = 100*math.log(2), 100
    ppls = [math.exp(total_nll/tokens) for tokens in (100, 50)]
    bpb = total_nll/math.log(2)/byte_count
    assert math.isclose(ppls[0], 2.) and math.isclose(ppls[1], 4.) and bpb == 1.
    # 旧logits都为0，共9个词；增加一个相同logit，旧概率质量变成9/10。
    old = torch.zeros(9, dtype=torch.float64).softmax(0)
    expanded = torch.zeros(10, dtype=torch.float64).softmax(0)[:9]
    torch.testing.assert_close(expanded/old, torch.full((9,), 0.9, dtype=torch.float64))
    # 重复数据的有效信息系数是人为假设，算力仍按实际训练量100计。
    effective_d = 50+0.5*50
    repeated = scaling_loss(10, effective_d)
    single_pass = scaling_loss(20, 50)
    no_repeat_gain = scaling_loss(10, 50)
    assert repeated < single_pass < no_repeat_gain
    return {"PPL_100tokens_50tokens": ppls, "bits_per_byte_both": bpb,
            "old_probability_mass_after_vocab_extension": expanded.sum().item(),
            "old_target_extra_nll": -math.log(0.9),
            "loss_repeat_half_gain_single_no_gain": [repeated, single_pass, no_repeat_gain],
            "scope": "计量与重复收益的手设对照；不是实测重复数据效率，不含全讲义的新研究复现"}


CASES = {"packing": packing_demo, "accumulation": accumulation_demo, "mixture": mixture_demo,
         "scaling": scaling_demo, "data-scaling": data_scaling_demo}

if __name__ == "__main__":
    run(CASES)
