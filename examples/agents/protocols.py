"""MCP 2025-06-18 / A2A v1.0.0 的离线机制切片。

不是协议 SDK 或合规测试：无网络、认证、流式传输、发现服务。只验证握手、
能力边界、持续任务状态和产物验收；不能把本地状态机当成完整协议实现。
"""


class LocalMCP:
    """JSON-RPC 消息形状的本地服务；初始化不等于被宿主授予调用权限。"""

    def __init__(self, store, grants=()):
        self.store, self.grants = store, frozenset(grants)
        self.phase = "NEW"

    def receive(self, message):
        if type(message) is not dict or message.get("jsonrpc") != "2.0":
            raise ValueError("jsonrpc_version")
        method, ident = message.get("method"), message.get("id")
        if type(message.get("params", {})) is not dict:
            raise ValueError("invalid_params")
        if method == "notifications/initialized":
            if "id" in message or self.phase != "NEGOTIATED":
                raise ValueError("initialization_order")
            self.phase = "READY"
            return None
        if type(ident) not in (int, str):
            raise ValueError("request_id")
        if method == "initialize":
            if self.phase != "NEW":
                raise ValueError("already_initialized")
            if message.get("params", {}).get("protocolVersion") != "2025-06-18":
                return {"jsonrpc": "2.0", "id": ident,
                        "error": {"code": -32602, "message": "unsupported_version"}}
            self.phase = "NEGOTIATED"
            result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                      "serverInfo": {"name": "offline-inventory", "version": "1"}}
        elif self.phase != "READY":
            raise ValueError("not_initialized")
        elif method == "tools/list":
            result = {"tools": [{"name": "inventory", "description": "只读库存，单位为件",
                                  "inputSchema": {"type": "object", "properties": {
                                      "sku": {"type": "string", "enum": ["red", "blue"]}},
                                      "required": ["sku"], "additionalProperties": False}}]}
        elif method == "tools/call":
            params = message.get("params", {})
            args = params.get("arguments")
            if "inventory" not in self.grants:
                result = {"isError": True, "content": [{"type": "text", "text": "host_denied"}]}
            elif (params.get("name") != "inventory" or type(args) is not dict or
                  set(args) != {"sku"} or type(args["sku"]) is not str or args["sku"] not in {"red", "blue"}):
                result = {"isError": True, "content": [{"type": "text", "text": "invalid_arguments"}]}
            else:
                result = {"isError": False, "content": [{"type": "text", "text": str(self.store.stock(args["sku"]))}]}
        else:
            return {"jsonrpc": "2.0", "id": ident,
                    "error": {"code": -32601, "message": "method_not_found"}}
        return {"jsonrpc": "2.0", "id": ident, "result": result}


class DelegatedTask:
    """A2A 概念演示，非完整 wire schema；传输成功和 Task 完成分开。

    状态名沿用任务状态概念；产物在 completed 前不可验收。重复更新按序号去重，
    防止重连后的旧 working 消息覆盖 completed。任务身份不能随重连更换。
    """

    ALLOWED = {"submitted": {"working", "canceled", "failed"},
               "working": {"input-required", "completed", "failed", "canceled"},
               "input-required": {"working", "canceled", "failed"}}

    def __init__(self, task_id):
        if type(task_id) is not str or not task_id:
            raise ValueError("task_identity")
        self.task_id, self.status, self.sequence = task_id, "submitted", 0
        self.artifacts, self.history = [], ["submitted"]

    def update(self, task_id, sequence, status, artifacts=()):
        if task_id != self.task_id:
            raise ValueError("task_identity")
        if type(sequence) is not int or sequence <= 0:
            raise ValueError("sequence")
        if sequence <= self.sequence:
            return False
        if sequence != self.sequence + 1:
            raise ValueError("missing_update_resync_required")
        if status not in self.ALLOWED.get(self.status, set()):
            raise ValueError("illegal_transition")
        if status == "completed" and not artifacts:
            raise ValueError("missing_artifact")
        if artifacts and status != "completed":
            raise ValueError("premature_artifact")
        if any(type(a) is not dict or set(a) != {"id", "value", "source"} or
               any(type(a[k]) is not str or not a[k] for k in a) for a in artifacts):
            raise ValueError("artifact_schema")
        self.status, self.sequence = status, sequence
        self.artifacts = [dict(a) for a in artifacts]
        self.history.append(status)
        return True
