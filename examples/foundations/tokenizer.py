"""字符级教学 BPE：训练按频次选相邻对，编码只重放既有 merge rank。"""
from collections import Counter

from ._runner import run


def merge_pair(tokens, pair):
    """从左往右非重叠合并；aaa 的 (a,a) 只能合一次，不能重叠消费字符。"""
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
    """corpus={词:出现次数}；不跨词合并。并列频次按 pair 字典序打破。"""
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
        best = min(counts, key=lambda pair: (-counts[pair], pair))
        history.append({"pair": best, "weighted_adjacent_count": counts[best]})
        words = {merge_pair(tokens, best): count for tokens, count in words.items()}
        merges.append(best)
    return merges, history


def encode(text, merges):
    """此教学版保留 Unicode 字符，无预切分、byte fallback 或规范化。"""
    tokens = tuple(text)
    for pair in merges:
        tokens = merge_pair(tokens, pair)
    assert "".join(tokens) == text
    return tokens


def bpe_demo():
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
