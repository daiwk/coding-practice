"""A1-A4/A7：离线检索、逐文档证据展示、有限步搜索 Agent 和检索评测。"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from .common import report


def read_jsonl(path):
    rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    if not rows:
        raise ValueError(f"数据为空: {path}")
    return rows


def terms(text):
    chinese = re.findall(r"[\u4e00-\u9fff]+", text)
    return re.findall(r"[a-z0-9_]+", text.lower()) + \
        [word[i:i + 2] for word in chinese for i in range(len(word) - 1)] + \
        [word for word in chinese if len(word) == 1]


class Index:
    def __init__(self, docs, encoder=None, device="auto"):
        if any(not isinstance(d.get("text"), str) or not d.get("id") for d in docs):
            raise ValueError("每篇文档需要 id 和 text")
        if len({d["id"] for d in docs}) != len(docs):
            raise ValueError("文档 id 重复")
        self.docs, self.encoder_name = docs, encoder
        counts = [Counter(terms(d.get("title", "") + " " + d["text"])) for d in docs]
        df = Counter(term for row in counts for term in row)
        # 平滑IDF降低高频词权重；L2归一化后，稀疏点积就是余弦相似度。
        self.idf = {t: math.log((len(docs) + 1) / (f + 1)) + 1 for t, f in df.items()}
        self.vectors = [self.vector(row) for row in counts]
        if encoder:
            import torch
            from transformers import AutoModel, AutoTokenizer
            from .common import device_for
            self.device = device_for(device)
            self.tokenizer = AutoTokenizer.from_pretrained(encoder)
            self.encoder = AutoModel.from_pretrained(encoder).to(self.device).eval()
            self.embeddings = self.encode([d["text"] for d in docs])

    def vector(self, counter):
        values = {t: count * self.idf.get(t, 0) for t, count in counter.items()}
        norm = math.sqrt(sum(v * v for v in values.values())) or 1
        return {t: v / norm for t, v in values.items()}

    def encode(self, texts):
        import torch
        with torch.inference_mode():
            tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=512,
                                    return_tensors="pt").to(self.device)
            hidden = self.encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            # mean pooling只统计真实token，padding不能进入平均向量。
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            return torch.nn.functional.normalize(pooled.float(), dim=-1)

    def search(self, query, k=3):
        if self.encoder_name:
            scores = (self.embeddings @ self.encode([query])[0]).tolist()
        else:
            vector = self.vector(Counter(terms(query)))
            scores = [sum(v * row.get(t, 0) for t, v in vector.items()) for row in self.vectors]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**self.docs[i], "score": scores[i]} for i in order]


def evidence(index, query, k):
    hits = [h for h in index.search(query, k) if h["score"] > 0]
    return {"query": query, "evidence": [
        {"citation": f"[{h['id']}]", "text": h["text"], "score": h["score"]} for h in hits],
        "answer_mode": "逐篇展示检索证据，未调用生成模型或判断蕴含",
        "answer": "\n".join(f"{h['text']} [{h['id']}]" for h in hits) if hits else "未找到证据，拒绝补造答案"}


def bounded_agent(index, query, k, budget=3):
    seen, trace = set(), []
    queries = [query, query + " 原理", query + " 公式"]
    evidence_ids = set()
    for current in queries[:budget]:
        if current in seen:
            break
        seen.add(current)
        hits = index.search(current, k)
        new = {h["id"] for h in hits if h["score"] > 0} - evidence_ids
        # 每次工具调用都检查证据是否增加；没有增量就停止，避免重复搜索活锁。
        trace.append({"tool": "search", "query": current, "new_evidence_ids": sorted(new)})
        if not new:
            break
        evidence_ids.update(new)
    return {"trace": trace, "tool_calls": len(trace), "unique_evidence": sorted(evidence_ids),
            "stop_reason": "证据没有增加或达到工具预算",
            "scope": "确定性搜索控制器；包含去重/预算/停止条件，未实现学习型 Agent 或任务合成"}


def evaluate(index, rows, k):
    records = []
    ids = {d["id"] for d in index.docs}
    for row in rows:
        relevant = set(row.get("relevant", []))
        if not relevant or not relevant <= ids or not isinstance(row.get("query"), str):
            raise ValueError("评测需要 query 和非空且存在的 relevant 文档 id")
        ranked = [d["id"] for d in index.search(row["query"], k)]
        ranks = [i + 1 for i, doc in enumerate(ranked) if doc in relevant]
        records.append({"query": row["query"], "ranked": ranked,
                        "recall": len(relevant & set(ranked)) / len(relevant),
                        "reciprocal_rank": 1 / min(ranks) if ranks else 0})
    return {"recall_at_k": sum(r["recall"] for r in records) / len(records),
            "mrr_at_k": sum(r["reciprocal_rank"] for r in records) / len(records),
            "k": k, "records": records, "scope": "8条教学查询，仅检索评测，无通用 RAG 质量结论"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["retrieve", "rag", "agent", "evaluate"], default="evaluate")
    p.add_argument("--documents", default="data/documents.jsonl")
    p.add_argument("--eval-data", default="data/retrieval_eval.jsonl")
    p.add_argument("--query", default="GRPO 奖励零方差时优势是多少？")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--encoder", help="可选 HF 编码器/本地路径，需先setup_hf；采用教学用 mean pooling")
    p.add_argument("--device", default="auto")
    p.add_argument("--output")
    a = p.parse_args()
    if a.k < 1:
        p.error("k > 0")
    index = Index(read_jsonl(a.documents), a.encoder, a.device)
    if a.task == "evaluate":
        result = evaluate(index, read_jsonl(a.eval_data), a.k)
    elif a.task == "agent":
        result = bounded_agent(index, a.query, a.k)
    elif a.task == "rag":
        result = evidence(index, a.query, a.k)
    else:
        result = {"hits": index.search(a.query, a.k)}
    result["encoder"] = a.encoder or "TF-IDF字符bigram（无模型下载，无语义向量或学习型重排）"
    report(result, a.output)


if __name__ == "__main__":
    main()
