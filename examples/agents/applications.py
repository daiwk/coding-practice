"""无害的安全/交互演示；不创建浏览器，不运行工具文本，不接凭据。

VirtualSandbox 是能力检查模型，不是能隔离任意 Python 的操作系统沙箱。
"""

from pathlib import PurePosixPath
from .toolbox import canonical


class VirtualSandbox:
    """虚拟文件系统中只读 inputs/，只写 outputs/；任何真实 IO 都不在接口中。

    files 为相对路径→文本字典，denied 按发生顺序存 (操作名,路径) 元组，
    只描述能力边界；没有符号链接、真实进程或网络，更不是任意代码隔离器。
    """

    def __init__(self):
        """无参数创建唯一输入 inputs/report.txt='units=3' 和空拒绝日志。"""
        self.files = {"inputs/report.txt": "units=3"}
        self.denied = []

    def perform(self, operation, path, content=""):
        """read 返回输入文本，write 保存输出文本并返回 'written'。

        path 为相对 POSIX 路径，operation 只允许 read/write；绝对路径、..、
        越目录/不支持能力都会先记 denied 再抛 PermissionError。合法但不存在的
        输入抛 KeyError。所有写入只修改 files 字典，不触碰同名磁盘路径。
        """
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
        """以 approved=None、expires=-1、audit=[] 表示尚无批准的内存审核门。"""
        self.approved = None
        self.expires = -1
        self.audit = []

    def approve(self, snapshot, now, ttl):
        """宿主批准可 JSON 化快照，保存字符串副本和 now+ttl，到期单位与 now 相同。

        ttl 必须为正整数。追加 decision/snapshot/at 审计字典，返回 None；
        后续原字典变动不会反向改掉已批准内容，但本方法没有实现审核员认证。
        """
        if type(ttl) is not int or ttl <= 0:
            raise ValueError("review_ttl")
        self.approved, self.expires = canonical(snapshot), now + ttl
        self.audit.append({"decision": "approved", "snapshot": self.approved, "at": now})

    def permits(self, snapshot, now):
        """返回当前快照与批准副本完全相等且 now<expires 的 bool；恰好到期不放行。"""
        return now < self.expires and self.approved == canonical(snapshot)


class LocalPage:
    """按钮和弹窗的内存状态机，不是浏览器 API；不进行任何真实点击或付款。

    version 为每次变化递增的整数，dialog 指示是否已打开确认弹窗，
    submissions 记录已确认提交次数。观察快照只有版本/按钮/回执，不含真实 DOM。
    """

    def __init__(self):
        """初始化 version=1、无弹窗、零次提交；输入场景由调用者依次点击推进。"""
        self.version, self.dialog, self.submissions = 1, False, 0

    def observe(self):
        """返回新字典 {version:int,button:'submit'|'confirm',receipt:str|None}，不改状态。"""
        return {"version": self.version, "button": "confirm" if self.dialog else "submit",
                "receipt": "local-r1" if self.submissions else None}

    def layout_changed(self):
        """模拟异步布局变化，仅将 version 加一，使此前观察过期；返回 None。"""
        self.version += 1

    def click(self, observation, name):
        """按 observe 快照点击当前按钮；旧版本/名称不符抛 ValueError，不提交。

        submit 仅打开弹窗；随后 confirm 才加 submissions，均令 version+1 并
        返回 click_ack。已提交的当前按钮再点击返回 already_completed，不重复写。
        因此 ACK 只能证明动作被接收，业务完成还要重新 observe 验证 receipt。
        """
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
    """对可哈希元素列表保序去重，如 [3,1,3]→[3,1]；初版读取首项使 [] 抛 IndexError。"""
    return list(dict.fromkeys([xs[0], *xs[1:]]))


def shortcut_unique(xs):
    """返回去重后排序的列表，[] 可通过但 [3,1,3]→[1,3] 破坏保序契约，是反例补丁。"""
    return sorted(set(xs))


def stable_unique(xs):
    """对可哈希元素列表按首次出现顺序去重，返回新列表；[3,1,3]→[3,1]，[]→[]。"""
    return list(dict.fromkeys(xs))


def verify_unique(candidate, cases):
    """以可调用 candidate 检验 (输入列表,期望列表) 用例序列，不修改原输入。

    返回与 cases 等长且同序的记录列表：正常项有 input/actual/expected/pass，
    仅 IndexError 转为 input/error/pass=false，其他异常仍传播。固定标准可区分
    “空输入修好”与“顺序被改坏”，不能由候选自行修改通过标准。
    """
    results = []
    for xs, expected in cases:
        try:
            actual = candidate(list(xs))
            results.append({"input": xs, "actual": actual, "expected": expected,
                            "pass": actual == expected})
        except IndexError:
            results.append({"input": xs, "error": "IndexError", "pass": False})
    return results
