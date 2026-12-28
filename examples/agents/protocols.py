"""MCP 2025-06-18 / A2A v1.0.0 的离线机制切片。

不是协议 SDK 或合规测试：无网络、认证、流式传输、发现服务。只验证握手、
能力边界、持续任务状态和产物验收；不能把本地状态机当成完整协议实现。
"""


class LocalMCP:
    """JSON-RPC 消息形状的本地服务；初始化不等于被宿主授予调用权限。

    store 为 LocalStore，grants 为宿主工具名集合；phase 只能按 NEW→NEGOTIATED
    →READY 推进。仅实现 inventory 只读工具，不包含传输/远端认证或完整 MCP。
    """

    def __init__(self, store, grants=()):
        """绑定库存对象和权限名序列，初始 NEW；不执行握手或库存查询。"""
        self.store, self.grants = store, frozenset(grants)
        self.phase = "NEW"

    def receive(self, message):
        """处理一个消息字典，返回 JSON-RPC 响应字典或通知确认 None。

        请求须 jsonrpc='2.0'、id 为整数/字符串，params 为字典。initialize 协商
        2025-06-18 后还须收到无 id 的 notifications/initialized 才能调 tools。
        tools/list 给一项 schema；tools/call 的 arguments={sku:'blue'} 返回文本 '3'。
        协议顺序/结构错抛 ValueError；未知方法/版本用 error 响应；工具拒绝用
        result.isError=true。请求 id 原样回传，用于关联，不是业务幂等身份。
        """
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
    task_id 是非空字符串；sequence 为已接收更新的整数序号；artifacts 是
    id/value/source 字符串字典列表，history 按接受顺序保存状态名。
    """

    ALLOWED = {"submitted": {"working", "canceled", "failed"},
               "working": {"input-required", "completed", "failed", "canceled"},
               "input-required": {"working", "canceled", "failed"}}

    def __init__(self, task_id):
        """建 submitted、序号0、无产物的任务；空/非字符串身份抛 ValueError。"""
        if type(task_id) is not str or not task_id:
            raise ValueError("task_identity")
        self.task_id, self.status, self.sequence = task_id, "submitted", 0
        self.artifacts, self.history = [], ["submitted"]

    def update(self, task_id, sequence, status, artifacts=()):
        """接收同任务的连续更新，成功返回 True；已见旧序号返回 False 且不回退。

        正整数序号必须恰加1，跳号须重同步；状态只能走 ALLOWED 边。working 可
        暂停为 input-required 再继续；completed 必须带非空 id/value/source 产物，
        其他状态不得带产物。任何结构/状态错误抛 ValueError 且不改已有任务。
        completed/failed/canceled 没有后继，传输成功不能绕过终态与产物检查。
        """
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
