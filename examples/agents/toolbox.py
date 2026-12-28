"""无模型的执行层：结构校验、宿主授权、原子幂等日志和有界恢复。

所有商品、故障和毫秒均为教学模拟；SQLite 是真实的本地事务，不接账号。
一次业务意图用一个 operation_id，网络尝试次数不能充当业务身份。
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sqlite3


ACTION = {"tool": "reserve", "args": {"sku": "blue", "qty": 1}}


class TemporaryFailure(Exception):
    """没收到结果，不意味着没有生效。"""


class ProcessCrash(Exception):
    """模拟提交后进程死亡；不能被当作普通传输错误在原栈内重试。"""


def canonical(value):
    """仅用于稳定比较 JSON，不是签名，也不提供真实性保证。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_action(action):
    """拒绝未知字段、错误工具、bool 冒充整数；结构正确仍须校验业务语义。"""
    if type(action) is not dict or set(action) != {"tool", "args"}:
        raise ValueError("action_fields")
    if action["tool"] != "reserve":
        raise ValueError("unknown_tool")
    args = action["args"]
    if type(args) is not dict or set(args) != {"sku", "qty"}:
        raise ValueError("argument_fields")
    if type(args["sku"]) is not str or args["sku"] not in {"red", "blue"}:
        raise ValueError("sku_enum")
    if type(args["qty"]) is not int or not 1 <= args["qty"] <= 3:
        raise ValueError("quantity_units")


class LocalStore:
    """独立于执行器生命周期的服务端；唯一键、库存和回执在同一事务。

    BEGIN IMMEDIATE 在读 ledger 前拿写锁，防止两个连接都读空再分别减库存。
    本地 SQLite 能说明提交边界，不代表跨多个远端系统的 exactly-once。
    """

    def __init__(self, path=":memory:", faults=()):
        self.db = sqlite3.connect(str(path), isolation_level=None)
        self.faults = list(faults)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS stock(sku TEXT PRIMARY KEY, qty INTEGER NOT NULL);
            INSERT OR IGNORE INTO stock VALUES ('red', 0), ('blue', 3);
            CREATE TABLE IF NOT EXISTS ledger(
                operation_id TEXT PRIMARY KEY, payload TEXT NOT NULL, result TEXT NOT NULL);
        """)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def stock(self, sku):
        row = self.db.execute("SELECT qty FROM stock WHERE sku=?", (sku,)).fetchone()
        if row is None:
            raise ValueError("unknown_sku")
        return row[0]

    @property
    def effects(self):
        return self.db.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]

    def receipt(self, operation_id):
        row = self.db.execute("SELECT result FROM ledger WHERE operation_id=?",
                              (operation_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def reserve(self, operation_id, action):
        validate_action(action)
        if type(operation_id) is not str or not operation_id:
            raise ValueError("operation_id")
        fault = self.faults.pop(0) if self.faults else "ok"
        if fault not in {"ok", "before", "after", "crash"}:
            raise ValueError("unknown_fault")
        if fault == "before":
            raise TemporaryFailure("before_commit")
        payload = canonical(action)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT payload,result FROM ledger WHERE operation_id=?",
                                  (operation_id,)).fetchone()
            if row:
                if row[0] != payload:
                    raise ValueError("idempotency_conflict")
                result = json.loads(row[1])
            else:
                sku, qty = action["args"]["sku"], action["args"]["qty"]
                changed = self.db.execute("UPDATE stock SET qty=qty-? WHERE sku=? AND qty>=?",
                                          (qty, sku, qty)).rowcount
                if changed != 1:
                    raise ValueError("out_of_stock")
                result = {"reservation": f"r{self.effects + 1}", "sku": sku, "qty": qty}
                self.db.execute("INSERT INTO ledger VALUES (?,?,?)",
                                (operation_id, payload, canonical(result)))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        # 故障必须放在 COMMIT 外；否则异常回滚就无法复现“已生效但没回执”。
        if fault == "after":
            raise TemporaryFailure("after_commit")
        if fault == "crash":
            raise ProcessCrash("after_commit")
        return result


class Executor:
    """宿主控制器；状态可序列化，权限/预算上限不能从工具文本获得。

    计时使用整数虚拟 ms：调用前预扣 5ms，退避 1、2、4ms。故障后不退费，
    因为无法从超时推断对端工作量；这个保守账本跨恢复仍然有效。
    """

    TERMINAL = {"DONE", "INVALID", "DENIED", "FAILED", "STOPPED"}

    def __init__(self, store, operation_id="op-1", *, grants=("reserve",),
                 max_attempts=3, max_ms=30, checkpoint_path=None):
        if (type(max_attempts) is not int or max_attempts < 1 or
                type(max_ms) is not int or max_ms < 0):
            raise ValueError("budget")
        if type(operation_id) is not str or not operation_id:
            raise ValueError("operation_id")
        self.store = store
        self.grants = frozenset(grants)
        self.max_attempts, self.max_ms = max_attempts, max_ms
        self.checkpoint_path = checkpoint_path  # 路径来自宿主，不是模型或恢复文件。
        self.state = {"version": 1, "operation_id": operation_id, "action": None,
                      "attempts": 0, "elapsed_ms": 0, "status": "READY",
                      "result": None, "events": []}

    def emit(self, status, **fields):
        self.state["status"] = status
        self.state["events"].append({"seq": len(self.state["events"]), "state": status,
                                     "ms": self.state["elapsed_ms"], **fields})
        if self.checkpoint_path is not None:
            self.checkpoint(self.checkpoint_path)

    def checkpoint(self, path):
        """只存到宿主创建的私有临时目录；不接受用户给出的恢复文件。

        先写完整 JSON、flush+fsync，再原子替换，避免恢复半份文件。此处不声称
        覆盖机器掉电的目录持久性保证，也不把普通 JSON 当作安全认证。
        """
        path = Path(path)
        temporary = path.with_suffix(".pending")
        with temporary.open("w", encoding="utf-8") as out:
            out.write(canonical(self.state))
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)

    @classmethod
    def restore(cls, store, path, **host_config):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        host_config.setdefault("checkpoint_path", path)
        obj = cls(store, operation_id=data["operation_id"], **host_config)
        if set(data) != set(obj.state) or data["version"] != 1:
            raise ValueError("checkpoint_version")
        for key in ("attempts", "elapsed_ms"):
            if type(data[key]) is not int or data[key] < 0:
                raise ValueError("checkpoint_counter")
        if data["status"] not in cls.TERMINAL | {"READY", "VALIDATED", "DISPATCH", "UNKNOWN", "RETRY"}:
            raise ValueError("checkpoint_status")
        if data["action"] is not None:
            validate_action(data["action"])
        if type(data["events"]) is not list:
            raise ValueError("checkpoint_events")
        obj.state = data
        return obj

    def run(self, action):
        # 即使已经结束，同一业务身份也不能悄悄接受另一个参数快照。
        if self.state["action"] is not None:
            validate_action(action)
            if canonical(self.state["action"]) != canonical(action):
                raise ValueError("request_payload_changed")
        if self.state["status"] in self.TERMINAL:
            return copy.deepcopy(self.state["result"])
        try:
            validate_action(action)
        except ValueError as exc:
            self.emit("INVALID", error=str(exc))
            return None
        if action["tool"] not in self.grants:
            self.emit("DENIED", error="host_permission")
            return None
        self.state["action"] = copy.deepcopy(action)
        self.emit("VALIDATED")
        while self.state["attempts"] < self.max_attempts:
            if self.state["elapsed_ms"] + 5 > self.max_ms:
                self.emit("STOPPED", error="time_budget")
                return None
            self.state["attempts"] += 1
            self.state["elapsed_ms"] += 5
            # 若启用 checkpoint，emit 在真正调用前发布带操作身份和预扣预算的
            # DISPATCH。不能等异常返回后才保存，否则真进程死亡会丢掉这个边界。
            self.emit("DISPATCH", operation_id=self.state["operation_id"])
            try:
                result = self.store.reserve(self.state["operation_id"], action)
            except TemporaryFailure:
                self.emit("UNKNOWN", effects_unknown=True)
                if self.state["attempts"] == self.max_attempts:
                    break
                backoff = 2 ** (self.state["attempts"] - 1)
                if self.state["elapsed_ms"] + backoff > self.max_ms:
                    self.emit("STOPPED", error="backoff_budget")
                    return None
                self.state["elapsed_ms"] += backoff
                self.emit("RETRY", backoff_ms=backoff)
                continue
            except ValueError as exc:
                self.emit("FAILED", error=str(exc))
                return None
            expected = {"reservation", "sku", "qty"}
            if (type(result) is not dict or set(result) != expected or
                    type(result["reservation"]) is not str or not result["reservation"] or
                    type(result["qty"]) is not int or result["qty"] != action["args"]["qty"] or
                    result["sku"] != action["args"]["sku"]):
                self.emit("FAILED", error="output_schema")
                return None
            self.state["result"] = copy.deepcopy(result)
            self.emit("DONE", receipt=result)
            return copy.deepcopy(result)
        self.emit("STOPPED", error="attempt_budget")
        return None
