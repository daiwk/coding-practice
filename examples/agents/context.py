"""可核验的上下文装箱、时效记忆、引用和真正的 O(1) LRU。

token 成本是手工指定的教学单位，不冒充任何模型的 tokenizer。
"""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Chunk:
    """不可变候选片段：name 为唯一字符串名，tokens 为正整数成本，value 为非负整数效用。"""
    name: str
    tokens: int
    value: int


def pack_context(chunks, window, fixed, output):
    """0/1 背包：dp[b] 是容量 b 时的最高证据价值及选中名称。

    从大容量向小容量更新，保证一块不能在同一轮反复入选。若改成升序，
    会变成可无限重复取同一段落的完全背包。固定约束和输出预留不参与淘汰。
    时间 O(片段数×剩余 token)，这里小输入可以用精确解而非按价值贪心。
    chunks 为 Chunk 列表；window/fixed/output 是非负整数 token 预算。
    例如 14-3-3=8 可选两块各 4 token；返回 chosen 字符串列表（按原片段顺序）、
    整数 value/input_tokens/reserved_output/free。重复名称或固定开销超窗抛 ValueError。
    """
    if any(type(n) is not int or n < 0 for n in (window, fixed, output)):
        raise ValueError("nonnegative_budget")
    capacity = window - fixed - output
    if capacity < 0:
        raise ValueError("mandatory_overflow")
    if len({c.name for c in chunks}) != len(chunks):
        raise ValueError("duplicate_chunk")
    dp = [(0, ()) for _ in range(capacity + 1)]
    for chunk in chunks:
        if (type(chunk.tokens) is not int or chunk.tokens <= 0 or
                type(chunk.value) is not int or chunk.value < 0):
            raise ValueError("chunk_cost_value")
        for b in range(capacity, chunk.tokens - 1, -1):
            score, names = dp[b - chunk.tokens]
            if score + chunk.value > dp[b][0]:
                dp[b] = (score + chunk.value, names + (chunk.name,))
    value, chosen = dp[capacity]
    used = sum(c.tokens for c in chunks if c.name in chosen)
    return {"chosen": list(chosen), "value": value, "input_tokens": fixed + used,
            "reserved_output": output, "free": capacity - used}


@dataclass(frozen=True)
class Memory:
    """不可变事实记录：user/subject 隔离归属和事实键，value/source 为内容与来源字符串。

    at 是生效的模拟天数，ttl 是有效天数；例如 at=9、ttl=1 仅在 [9,10) 可用。
    此数据类只存字段，时效和来源筛选由 recall 执行，不代表一次动作的授权。
    """
    user: str
    subject: str
    value: str
    source: str
    at: int
    ttl: int


def recall(memories, user, subject, now):
    """先隔离用户与事实对象，再按生效时间和 TTL 筛；TTL 单位为模拟天。

    半开有效期 [at, at+ttl)，恰好到期必须重查。未来写入不能泄漏给过去的回放。
    源记录不删除，但新版本覆盖旧值；偏好不能替代一次提交授权。
    memories 为 Memory 列表，user/subject 为字符串，now 为同单位时刻；
    返回最新仍有效的原 Memory 对象或 None，不改列表；生效时间同分保留先出现者。
    """
    valid = [m for m in memories if m.user == user and m.subject == subject and
             m.at <= now < m.at + m.ttl]
    return max(valid, key=lambda m: m.at) if valid else None


def utility_score(prior, weight, feedback):
    """用 prior∈[0,1]、正 weight 和 0/1 整数反馈列表计算精确 Fraction 分数。

    初始预测视为 weight 次观察，分母为 weight+反馈数；例如 .8、2、[1,0,0]
    得 (1.6+1)/5=13/25。用字符串转 Fraction 避免 .6 阈值的二进制误差。
    非法范围抛 ValueError；反馈是代理信号，不是单条记忆的因果贡献。
    """
    prior, weight = Fraction(str(prior)), Fraction(str(weight))
    if not 0 <= prior <= 1 or weight <= 0 or any(type(x) is not int or x not in (0, 1) for x in feedback):
        raise ValueError("utility_inputs")
    return (weight * prior + sum(feedback)) / (weight + len(feedback))


def paired_utility(without, with_memory):
    """比较两个非空等长 0/1 整数列表，同一位置必须代表同一冻结任务。

    返回 helped/hurt 两个整数及 float net；[0,1]→[1,0] 为挽回1、误导1、
    净差0。分母是所有任务数，含两路结果相同的任务；长度/值不合抛 ValueError。
    """
    if not without or len(without) != len(with_memory):
        raise ValueError("paired_nonempty")
    if any(type(x) is not int or x not in (0, 1) for x in [*without, *with_memory]):
        raise ValueError("binary_outcomes")
    helped = sum(a == 0 and b == 1 for a, b in zip(without, with_memory))
    hurt = sum(a == 1 and b == 0 for a, b in zip(without, with_memory))
    return {"helped": helped, "hurt": hurt, "net": float(Fraction(helped - hurt, len(without)))}


def check_claim(claim, citations, observed, documents):
    """结构化事实的精确归因，不是自然语言蕴含模型。

    每个证据有 doc_id、段落号、年份及字段；仅“拿到了相关文档”不算支持主张。
    这里要求至少一个已读段落在所有主张字段上相同，未知引用不参与证明。
    claim 是字段→目标值字典；citations 是引用 ID 列表，observed 是已读 ID 集合，
    documents 是 ID→事实字典。返回 bool，不修改输入；如 year=2026 不能由
    仅含 year=2025 的已读段落证明，未读但实际存在的引用同样不能证明。
    调用者应给非空 claim；此简化器不另做 schema 校验，空字典的 all() 会恒真。
    """
    return any(ref in observed and ref in documents and
               all(documents[ref].get(k) == v for k, v in claim.items()) for ref in citations)


class _Node:
    """链表节点保存可哈希 key、任意 value 及 prev/next 节点引用；哨兵不放入哈希表。"""

    def __init__(self, key=None, value=None):
        """建一个前后都指向自身的孤立节点；默认 None/None 用来构造环形哨兵。"""
        self.key, self.value = key, value
        self.prev = self.next = self


class LRU:
    """哈希表持有节点引用，双向环形链表 root.next 最旧、root.prev 最新。

    命中和更新都摘链再移尾；不能只在新建时刷新，否则退化成 FIFO。
    容量 0 的缓存永不保留条目；缺失抛 KeyError，使存 None 与 miss 可区分。
    """

    def __init__(self, capacity):
        """以非负整数容量建空缓存；nodes 为 key→节点字典，root 哨兵构成空环。"""
        if type(capacity) is not int or capacity < 0:
            raise ValueError("capacity")
        self.capacity, self.nodes, self.root = capacity, {}, _Node()

    def _unlink(self, node):
        """把环内非哨兵节点的两侧接起来，不改其值/索引；调用者随后移尾或删除。"""
        node.prev.next = node.next
        node.next.prev = node.prev

    def _append(self, node):
        """将已摘链或新建节点插到 root 前即 MRU 端；同时更新四个方向的连接。"""
        tail = self.root.prev
        tail.next, node.prev = node, tail
        node.next, self.root.prev = self.root, node

    def get(self, key):
        """命中则将该 key 移到最新端并返回原 value；缺失抛 KeyError，不以 None 当缺失。"""
        node = self.nodes[key]
        self._unlink(node)
        self._append(node)
        return node.value

    def put(self, key, value):
        """插入/更新并移尾，超容量只淘汰头节点，返回 None；容量0时新项立即淘汰。"""
        if key in self.nodes:
            node = self.nodes[key]
            node.value = value
            self._unlink(node)
        else:
            node = _Node(key, value)
            self.nodes[key] = node
        self._append(node)
        if len(self.nodes) > self.capacity:
            oldest = self.root.next
            self._unlink(oldest)
            del self.nodes[oldest.key]

    def keys(self):
        """返回由最旧到最新的 key 列表，空缓存为 []；调试遍历 O(n)，不改变新近顺序。"""
        out, node = [], self.root.next
        while node is not self.root:
            out.append(node.key)
            node = node.next
        return out


def load_skill(catalog, name, grants):
    """按字符串 name 选择目录项，返回 {body:str,tokens:int}，不实际执行技能。

    catalog 为名称→元数据字典，含 meta_tokens/body_tokens/body/requires；
    grants 为宿主能力名集合。tokens=全目录元数据成本+所选正文成本，如 4+20=24。
    未知技能抛 ValueError，所需权限非 grants 子集抛 PermissionError；加载不授予能力。
    """
    if name not in catalog:
        raise ValueError("unknown_skill")
    skill = catalog[name]
    if not set(skill["requires"]) <= set(grants):
        raise PermissionError("skill_cannot_grant_permission")
    return {"body": skill["body"], "tokens": sum(s["meta_tokens"] for s in catalog.values()) +
            skill["body_tokens"]}
