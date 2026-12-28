"""LLaDA 讲义的掩码还原循环；使用显式玩具预测器，不加载LLaDA权重。"""

import argparse
import json
import math
import random


MASK = -1


def corrupt(tokens, mask_probability, seed=17):
    """独立把token替换成MASK=-1，不是给离散ID加高斯噪声。

    tokens为长度N的非负ID序列，mask_probability在[0,1]，seed供局部RNG使用。
    返回长度N的新list，未遮挡位置保留原ID；概率0全保留、1全掩码。
    不修改输入或全局随机状态，非法概率/负ID抛ValueError。
    """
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

    initial是非空、长度N的ID序列，已知ID>=0，未知位置为-1；rounds为正整数。
    predictor接收长度N的不可变tuple，返回长度N的(token int,置信度float)
    序列；仅对仍是掩码的输出检查ID>=0、置信度有限且在[0,1]。
    返回dict：tokens是长度N的新列表，trace为逐轮字典列表（轮号从1起、
    confirmed_positions按置信度降序/平局位置升序、remaining_masks为整数），
    predictor_calls计调用次数，processed_positions=次数×N。
    无初始掩码时不调用预测器；不改initial，但不隔离预测器自己的副作用。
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
        # quota是“本轮新增”确认数，不是累计数；如M=24,R=5，累计4/9/14/19/24。
        # R>M时允许本轮quota=0，仍会做一次预测，其成本也计入predictor_calls。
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
    """给长度N序列返回N个(i%2,置信度)元组，奇数位.9、偶数位.6。

    只读取tokens长度，不利用可见内容、无语言能力；列表按原位置顺序，
    不是按置信度排序。无输入修改或随机数副作用，供unmask检查确认次序。
    """
    return [(position % 2, .9 if position % 2 else .6) for position in range(len(tokens))]


def diffusion_case():
    """把12个掩码分4轮还原，并另测已知prompt=9不被改写；无参数、不打印。

    返回unmask的tokens/trace/调用次数/位置次数字段，再加prompt_preserved=9
    和scope；断言余掩码9/6/3/0及48位置次，不把脚本预测器当LLaDA模型。
    """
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
    """无自定义CLI参数，打印掩码还原实验JSON；正常返回None，不写文件。"""
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(diffusion_case(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
