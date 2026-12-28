"""字符级教学 BPE：训练按频次选相邻对，编码只重放既有 merge rank。"""
from collections import Counter

from ._runner import run


def merge_pair(tokens, pair):
    """tokens为字符串片段序列，pair为两个片段；返回合并后的字符串元组。

    从左往右非重叠合并；aaa的(a,a)只能合一次，返回('aa','a')，不能把中间a
    消费两次。空序列返回()，不修改原序列，不统计词频或赋token ID。
    """
    out, i = [], 0
    while i < len(tokens):
        if i+1 < len(tokens) and (tokens[i], tokens[i+1]) == pair:
            out.append(tokens[i]+tokens[i+1])
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return tuple(out)


def train_bpe(corpus, steps):
    """corpus={非空词str:正整数出现次数}，steps为非负整数合并轮数。

    每词先拆Unicode字符，不跨词合并；每轮重新统计当前相邻片段并乘词频。
    返回(merges,history)两列表，长度<=steps（没有相邻对时提前停止）；
    merges每项为2个str的元组；history每项是pair元组及weighted_adjacent_count
    整数频次的字典。非法语料/负轮数报ValueError，不修改corpus，不打印。
    """
    if steps < 0 or not corpus or any(not word or type(n) is not int or n <= 0
                                     for word, n in corpus.items()):
        raise ValueError("非空词和正整数频次；steps >= 0")
    words = {tuple(word): count for word, count in corpus.items()}
    merges, history = [], []
    for _ in range(steps):
        counts = Counter()
        for tokens, frequency in words.items():
            for pair in zip(tokens, tokens[1:]):
                counts[pair] += frequency
        if not counts:
            break
        # 排序键先负频次再pair字典序：让min选最高频，同时固定并列选择，
        # 否则字典遍历顺序的差异会改变后续所有merge rank。
        best = min(counts, key=lambda pair: (-counts[pair], pair))
        history.append({"pair": best, "weighted_adjacent_count": counts[best]})
        words = {merge_pair(tokens, best): count for tokens, count in words.items()}
        merges.append(best)
    return merges, history


def encode(text, merges):
    """text为str，merges为训练顺序的(str,str)片段对序列，返回片段str元组。

    依rank重放每次合并，不在待编码文本上重新数频次；拼回必须逐字等于text。
    空文本返回()；未学字符原样保留，无预切分、byte fallback、ID或规范化。
    """
    tokens = tuple(text)
    for pair in merges:
        tokens = merge_pair(tokens, pair)
    assert "".join(tokens) == text
    return tokens


def bpe_demo():
    """无形参：语料low×5、lower×2训练两次合并，核对加权token数25→11。

    返回dict：merges是2项历史记录（pair二元str元组、频次int），lower_tokens
    是('low','e','r')三片段元组，weighted_token_count_before_after为2个int，
    scope为str；还验证未知中文/emoji可逆，不打印或写词表文件。
    """
    corpus = {"low": 5, "lower": 2}
    merges, history = train_bpe(corpus, 2)
    assert merges == [("l", "o"), ("lo", "w")]
    assert [h["weighted_adjacent_count"] for h in history] == [7, 7]
    before = sum(len(w)*n for w, n in corpus.items())
    after = sum(len(encode(w, merges))*n for w, n in corpus.items())
    assert (before, after) == (25, 11)
    assert encode("lower", merges) == ("low", "e", "r")
    assert encode("🦙中文", merges) == tuple("🦙中文")
    return {"merges": history, "lower_tokens": encode("lower", merges),
            "weighted_token_count_before_after": [before, after],
            "scope": "字符级简化 BPE，不兼容任何现成模型的词表；未知字符直接保留"}


if __name__ == "__main__":
    run({"bpe": bpe_demo})
