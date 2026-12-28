"""无害的安全/交互演示；不创建浏览器，不运行工具文本，不接凭据。

VirtualSandbox 是能力检查模型，不是能隔离任意 Python 的操作系统沙箱。
"""

from pathlib import PurePosixPath
from .toolbox import canonical


class VirtualSandbox:
    """虚拟文件系统中只读 inputs/，只写 outputs/；任何真实 IO 都不在接口中。"""

    def __init__(self):
        self.files = {"inputs/report.txt": "units=3"}
        self.denied = []

    def perform(self, operation, path, content=""):
        parsed = PurePosixPath(path)
        # 不做字符串 startswith：inputs-evil/ 与 inputs/ 不是同一个目录。
        if parsed.is_absolute() or ".." in parsed.parts or not parsed.parts:
            self.denied.append((operation, path))
            raise PermissionError("path_boundary")
        prefix = {"read": "inputs", "write": "outputs"}.get(operation)
        if prefix is None or len(parsed.parts) < 2 or parsed.parts[0] != prefix:
            self.denied.append((operation, path))
            raise PermissionError("capability_boundary")
        key = str(parsed)
        if operation == "read":
            return self.files[key]
        self.files[key] = content
        return "written"


class ReviewGate:
    """确认绑定完整参数快照和到期时间；字符串不是授权口令，宿主才可批准。

    本地 canonical 比较避免可变字典在批准后被悄悄修改。真实部署要使用独立的
    审核身份、访问控制和审计存储；本例不实现认证或任何密码机制。
    """

    def __init__(self):
        self.approved = None
        self.expires = -1
        self.audit = []

    def approve(self, snapshot, now, ttl):
        if type(ttl) is not int or ttl <= 0:
            raise ValueError("review_ttl")
        self.approved, self.expires = canonical(snapshot), now + ttl
        self.audit.append({"decision": "approved", "snapshot": self.approved, "at": now})

    def permits(self, snapshot, now):
        return now < self.expires and self.approved == canonical(snapshot)


class LocalPage:
    """按钮和弹窗的内存状态机，不是浏览器 API；不进行任何真实点击或付款。"""

    def __init__(self):
        self.version, self.dialog, self.submissions = 1, False, 0

    def observe(self):
        return {"version": self.version, "button": "confirm" if self.dialog else "submit",
                "receipt": "local-r1" if self.submissions else None}

    def layout_changed(self):
        self.version += 1

    def click(self, observation, name):
        if observation["version"] != self.version or name != self.observe()["button"]:
            raise ValueError("stale_observation")
        if self.submissions:
            return "already_completed"
        if name == "submit":
            self.dialog = True
        else:
            self.submissions += 1
        self.version += 1
        return "click_ack"  # 工具 ACK 不是成功证明，必须重新 observe 看 receipt。


def buggy_unique(xs):
    """初版真实缺陷：读取首元素导致空输入崩溃。"""
    return list(dict.fromkeys([xs[0], *xs[1:]]))


def shortcut_unique(xs):
    """反例补丁：修了空输入，却破坏首次出现顺序。"""
    return sorted(set(xs))


def stable_unique(xs):
    """验证后的补丁：dict 保持首次插入顺序，空输入自然得到空输出。"""
    return list(dict.fromkeys(xs))


def verify_unique(candidate, cases):
    """验收器固定输入与期望，不让“反思”自行修改通过标准。"""
    results = []
    for xs, expected in cases:
        try:
            actual = candidate(list(xs))
            results.append({"input": xs, "actual": actual, "expected": expected,
                            "pass": actual == expected})
        except IndexError:
            results.append({"input": xs, "error": "IndexError", "pass": False})
    return results
