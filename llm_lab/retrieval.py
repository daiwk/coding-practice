"""A1-A4/A7：离线检索、逐文档证据展示、有限步搜索 Agent 和检索评测。"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

from .common import report


def read_jsonl(path):
    """读取路径中的非空 JSON 行，按文件顺序返回对象列表，不改写文件。

    文档行例如 {"id": "a", "text": "causal mask"}；评测行则含 query 和
    relevant 字符串列表。这里只解析 JSON，不验证这些业务字段；全空抛 ValueError，
    坏 JSON 保留解析异常，交由 Index/evaluate 检查记录内容。
    """
    rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    if not rows:
        raise ValueError(f"数据为空: {path}")
    return rows


def terms(text):
    """把字符串拆成有重复项的词项列表，重复次数后续充当词频。

    英文先转小写匹配字母/数字/下划线，随后追加各中文连续片段的相邻双字，
    最后补单字片段。例如 "GPU 因果罩 好" 得到 ['gpu','因果','果罩','好']。
    不跨标点拼中文；空字符串返回 []。这是词法分词，不是模型 tokenizer。
    """
    chinese = re.findall(r"[\u4e00-\u9fff]+", text)
    return re.findall(r"[a-z0-9_]+", text.lower()) + \
        [word[i:i + 2] for word in chinese for i in range(len(word) - 1)] + \
        [word for word in chinese if len(word) == 1]


class Index:
    """保存原始文档顺序的只读检索索引；每篇文档须有唯一 id 和字符串 text。

    默认 vectors 是与 docs 等长的稀疏字典列表，每个字典为 词项→归一化权重。
    指定 encoder 后，另存 embeddings 张量 [D,H]：D 篇正文、H 个隐藏通道，
    并保留 tokenizer、编码模型及设备。两条路径都只检索，不生成自然语言答案。
    """

    def __init__(self, docs, encoder=None, device="auto"):
        """接收文档字典列表，建立 TF-IDF；encoder 为模型名/本地目录或 None。

        title 可缺省为空，词法索引拼 title+text；编码器仅编码 text，不能据此
        假设两种检索排名相同。可选模型加载可能访问模型仓库，离线示例不指定它。
        id 缺失/重复或 text 非字符串抛 ValueError；本初始化方法返回 None，
        调用 Index(...) 才由 Python 构造流程得到新的 Index 实例。
        """
        if any(not isinstance(d.get("text"), str) or not d.get("id") for d in docs):
            raise ValueError("每篇文档需要 id 和 text")
        if len({d["id"] for d in docs}) != len(docs):
            raise ValueError("文档 id 重复")
        self.docs, self.encoder_name = docs, encoder
        counts = [Counter(terms(d.get("title", "") + " " + d["text"])) for d in docs]
        # counts[d] 留词频；df 只遍历每篇 Counter 的键，所以同词出现十次也只
        # 贡献一次“包含该词的文档”。若累计词频代替 df，会错误惩罚长文中的重复词。
        # 例如两篇正文分别是 "mask mask" / "mask cache"：df(mask)=2、df(cache)=1，
        # idf(mask)=1、idf(cache)=log(3/2)+1≈1.405；常见mask不该比cache更稀缺。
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
        """将 词项→出现次数 的 Counter 转为 词项→float 的单位长度字典。

        乘本索引 idf 后除 L2 范数；未见词 idf=0，因此全未知查询得到零权重，
        空 Counter 得 {}。范数为零时以 1 作除数，避免 NaN；不删除零权重键。
        上例第一篇 mask 权重2、范数2，归一化后为1；第二篇权重(1,1.405)除以
        sqrt(1+1.405²)，得到约(.580,.815)，单独查询cache便与第二篇得分约.815。
        """
        values = {t: count * self.idf.get(t, 0) for t, count in counter.items()}
        norm = math.sqrt(sum(v * v for v in values.values())) or 1
        return {t: v / norm for t, v in values.items()}

    def encode(self, texts):
        """将 B 条字符串编码成 float32 张量 [B,H]，设备为 self.device。

        仅适用于构造时加载了 encoder 的实例。批内 padding/truncation 后长度为
        L≤512，hidden 为 [B,L,H]；每条正文取真实 token 的均值，再沿 H 做 L2
        归一化。B=2、L=3 时某条 mask=[1,1,0]，第三个位置不应污染语义向量。
        这只是通用 mean pooling 教学写法，不保证符合所选模型的推荐检索方式。
        texts 应是非空字符串列表，B≥1；空批次/非字符串错误由 tokenizer 报出。
        """
        import torch
        with torch.inference_mode():
            tokens = self.tokenizer(texts, padding=True, truncation=True, max_length=512,
                                    return_tensors="pt").to(self.device)
            hidden = self.encoder(**tokens).last_hidden_state
            # input_ids/attention_mask 为整数 [B,L]；新增末轴得到 [B,L,1]，
            # 乘 hidden 时广播到 H 个通道，而不是把不同样本的 token 混在一起。
            mask = tokens["attention_mask"].unsqueeze(-1)
            # mean pooling只统计真实token，padding不能进入平均向量。
            # sum(1) 消去序列轴：[B,L,H]→[B,H]；分母 [B,1] 广播到 H。
            # clamp_min(1) 防全 padding 除零，不能改成对 H 求和；最后 dim=-1
            # 只归一化每条文本的通道向量，不在 B 个不同文本间归一化。
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            return torch.nn.functional.normalize(pooled.float(), dim=-1)

    def search(self, query, k=3):
        """以字符串 query 检索，返回至多 k 篇按 score 降序的文档字典列表。

        返回项复制原字段并新增数值 score（通常float，空词查询可为整数0）；
        同分保持 docs 原顺序，零分也保留。
        词法路径用稀疏余弦；模型路径文档 [D,H] 乘单条查询 [H]，得到 [D]。
        空索引返回 []。CLI 保证 k≥1；直接调用沿用 Python [:k] 的切片语义。
        """
        if self.encoder_name:
            # encode([query]) 为 [1,H]；取 [0] 只去掉批轴，不是取第一个通道。
            scores = (self.embeddings @ self.encode([query])[0]).tolist()
        else:
            vector = self.vector(Counter(terms(query)))
            scores = [sum(v * row.get(t, 0) for t, v in vector.items()) for row in self.vectors]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**self.docs[i], "score": scores[i]} for i in order]


def evidence(index, query, k):
    """调用 Index.search 后过滤 score≤0，返回逐篇原文证据，不作答案蕴含判断。

    返回字典的 evidence 按排名存 citation/text/score，answer 是拼接的证据文本，
    并带 query 和 answer_mode。未知词查询得到 evidence=[] 与明确拒答字符串；
    即使检索函数为凑满 k 返回零分文档，也不会被当作支持证据。
    """
    hits = [h for h in index.search(query, k) if h["score"] > 0]
    return {"query": query, "evidence": [
        {"citation": f"[{h['id']}]", "text": h["text"], "score": h["score"]} for h in hits],
        "answer_mode": "逐篇展示检索证据，未调用生成模型或判断蕴含",
        "answer": "\n".join(f"{h['text']} [{h['id']}]" for h in hits) if hits else "未找到证据，拒绝补造答案"}


def bounded_agent(index, query, k, budget=3):
    """依次尝试原 query、追加“原理”、追加“公式”，不是模型自主生成查询。

    k 为每次最多命中文档数，budget 为最多取多少个预设查询；默认最多三次。
    直接调用者应传非负整数 budget；本实现仅按 [:budget] 切片，不另做范围校验。
    trace 按调用顺序记录 tool/query/new_evidence_ids，最后者排序且只含正分新证据。
    例如首轮拿到 a、次轮仍仅 a，仍计两次调用，但在第二轮立刻停止。
    返回 trace、整数 tool_calls、排序去重的 unique_evidence 和范围/停止说明；
    stop_reason 是合并描述，不区分具体哪条停止条件，且没有真实工具写入。
    """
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
    """对非空评测列表逐查询算 Recall@k/MRR@k，再按查询数宏平均。

    每行含字符串 query 与非空 relevant 文档 ID 列表；未知 ID 抛 ValueError。
    例如 gold={a,c}、排名 [b,c,a] 且 k=2 时召回为 1/2、倒数排名为 1/2。
    records 按 rows 原顺序留 ranked/recall/reciprocal_rank；总字典另含 k 和说明。
    直接给空 rows 会除零，CLI 的 read_jsonl 已禁止空输入；不把零分检索另行过滤。
    """
    records = []
    ids = {d["id"] for d in index.docs}
    for row in rows:
        relevant = set(row.get("relevant", []))
        if not relevant or not relevant <= ids or not isinstance(row.get("query"), str):
            raise ValueError("评测需要 query 和非空且存在的 relevant 文档 id")
        ranked = [d["id"] for d in index.search(row["query"], k)]
        # enumerate 从 0 起，但文献排名从 1 起；MRR 取首个相关项的 1/rank，
        # 不是把所有相关文档的倒数相加。Recall 的分母是 gold 数，不是 k。
        ranks = [i + 1 for i, doc in enumerate(ranked) if doc in relevant]
        records.append({"query": row["query"], "ranked": ranked,
                        "recall": len(relevant & set(ranked)) / len(relevant),
                        "reciprocal_rank": 1 / min(ranks) if ranks else 0})
    return {"recall_at_k": sum(r["recall"] for r in records) / len(records),
            "mrr_at_k": sum(r["reciprocal_rank"] for r in records) / len(records),
            "k": k, "records": records, "scope": "8条教学查询，仅检索评测，无通用 RAG 质量结论"}


def main():
    """解析检索/证据/有限搜索/评测四类 CLI，打印字典并可写 --output JSON。

    默认读仓库 data/ 下两份 JSONL，k=3、无编码模型下载；--k<1 由 argparse
    报错退出。添加 encoder 字段说明真实检索路径；函数本身返回 None。
    """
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
