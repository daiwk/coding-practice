"""LLaDA 讲义的掩码还原循环；使用显式玩具预测器，不加载LLaDA权重。"""

import argparse
import json
import math
import random


MASK = -1


def corrupt(tokens, mask_probability, seed=17):
    """离散掩码破坏，不是向token ID加高斯噪声。固定局部RNG不改变全局种子。"""
    if not 0 <= mask_probability <= 1 or any(t < 0 for t in tokens):
        raise ValueError("概率在[0,1]，干净token为非负ID")
    rng = random.Random(seed)
    return [MASK if rng.random() < mask_probability else t for t in tokens]


def unmask(initial, rounds, predictor):
    """每轮预测所有位置，仅确认一部分高置信掩码，其他位置保持掩码。

    predictor(tuple(tokens))返回每位置(token,confidence)，可读取左右两边
    已可见上下文，但绝不能偷看目标。确认日程累计floor((r+1)*M/R)，
    M为初始掩码数；非整除尾轮补齐。已知prompt/已确认token保持不可变。
    这里是确定性低置信度重掩码的教学版本，未实现时间加权训练损失、
    半自回归分块或随机采样；示例预测器只产生交替位序列，没有语言能力。
    """
    if not isinstance(rounds, int) or rounds < 1 or not initial or any(t < MASK for t in initial):
        raise ValueError("需要非空token序列与正整数轮数")
    tokens, trace = list(initial), []
    total_masks = tokens.count(MASK)
    confirmed, calls = 0, 0
    for round_id in range(rounds):
        if confirmed == total_masks:
            break
        predictions = predictor(tuple(tokens))
        calls += 1
        if len(predictions) != len(tokens):
            raise ValueError("预测器输出必须与输入逐位置对齐")
        candidates = []
        for position, token in enumerate(tokens):
            if token == MASK:
                predicted, confidence = predictions[position]
                if (not isinstance(predicted, int) or predicted < 0 or
                        not math.isfinite(confidence) or not 0 <= confidence <= 1):
                    raise ValueError("掩码预测必须是非负token及[0,1]置信度")
                candidates.append((position, predicted, confidence))
        quota = (round_id + 1) * total_masks // rounds - confirmed
        chosen = sorted(candidates, key=lambda item: (-item[2], item[0]))[:quota]
        for position, token, _ in chosen:
            tokens[position] = token
        confirmed += len(chosen)
        trace.append({"round": round_id + 1, "confirmed_positions": [item[0] for item in chosen],
                      "remaining_masks": tokens.count(MASK)})
    assert MASK not in tokens
    return {"tokens": tokens, "trace": trace, "predictor_calls": calls,
            "processed_positions": calls * len(tokens)}


def toy_predictor(tokens):
    """固定位置规则替身，非模型：奇数位置置信度较高，故不按左到右确认。"""
    return [(position % 2, .9 if position % 2 else .6) for position in range(len(tokens))]


def diffusion_case():
    output = unmask([MASK] * 12, 4, toy_predictor)
    assert [row["remaining_masks"] for row in output["trace"]] == [9, 6, 3, 0]
    assert output["processed_positions"] == 48
    assert output["trace"][0]["confirmed_positions"] == [1, 3, 5]
    # prompt位置为9，不可被预测器的0/1覆盖。
    with_prompt = unmask([9, MASK, MASK], 2, toy_predictor)
    assert with_prompt["tokens"][0] == 9
    return {**output, "prompt_preserved": with_prompt["tokens"][0],
            "scope": "真实掩码状态机+脚本预测器；不代表LLaDA输出质量、训练或速度"}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(diffusion_case(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
