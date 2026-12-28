"""可核验的上下文装箱、时效记忆、引用和真正的 O(1) LRU。

token 成本是手工指定的教学单位，不冒充任何模型的 tokenizer。
"""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Chunk:
    name: str
    tokens: int
    value: int


def pack_context(chunks, window, fixed, output):
    """0/1 背包：dp[b] 是容量 b 时的最高证据价值及选中名称。

    从大容量向小容量更新，保证一块不能在同一轮反复入选。若改成升序，
    会变成可无限重复取同一段落的完全背包。固定约束和输出预留不参与淘汰。
    时间 O(片段数×剩余 token)，这里小输入可以用精确解而非按价值贪心。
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
    """
    valid = [m for m in memories if m.user == user and m.subject == subject and
             m.at <= now < m.at + m.ttl]
    return max(valid, key=lambda m: m.at) if valid else None


def utility_score(prior, weight, feedback):
    """Leto 页的平滑反馈均值；反馈是代理信号，不是单条记忆的因果贡献。"""
    prior, weight = Fraction(str(prior)), Fraction(str(weight))
    if not 0 <= prior <= 1 or weight <= 0 or any(type(x) is not int or x not in (0, 1) for x in feedback):
        raise ValueError("utility_inputs")
    return (weight * prior + sum(feedback)) / (weight + len(feedback))


def paired_utility(without, with_memory):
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
    """
    return any(ref in observed and ref in documents and
               all(documents[ref].get(k) == v for k, v in claim.items()) for ref in citations)


class _Node:
    def __init__(self, key=None, value=None):
        self.key, self.value = key, value
        self.prev = self.next = self


class LRU:
    """哈希表持有节点引用，双向环形链表 root.next 最旧、root.prev 最新。

    命中和更新都摘链再移尾；不能只在新建时刷新，否则退化成 FIFO。
    容量 0 的缓存永不保留条目；缺失抛 KeyError，使存 None 与 miss 可区分。
    """

    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 0:
            raise ValueError("capacity")
        self.capacity, self.nodes, self.root = capacity, {}, _Node()

    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _append(self, node):
        tail = self.root.prev
        tail.next, node.prev = node, tail
        node.next, self.root.prev = self.root, node

    def get(self, key):
        node = self.nodes[key]
        self._unlink(node)
        self._append(node)
        return node.value

    def put(self, key, value):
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
        """调试遍历 O(n)，不把遍历放进 get/put 的 O(1) 路径。"""
        out, node = [], self.root.next
        while node is not self.root:
            out.append(node.key)
            node = node.next
        return out


def load_skill(catalog, name, grants):
    """以本地字典模拟先元数据后正文；选择技能不会授予新的执行能力。"""
    if name not in catalog:
        raise ValueError("unknown_skill")
    skill = catalog[name]
    if not set(skill["requires"]) <= set(grants):
        raise PermissionError("skill_cannot_grant_permission")
    return {"body": skill["body"], "tokens": sum(s["meta_tokens"] for s in catalog.values()) +
            skill["body_tokens"]}
