# 实际验证与集成说明

## 环境与边界

- 工作分支：`daiwk/llm-agent-lab`，只新增 `interview/agents/`；没有修改原 ZIP、根 README 或其他方向。
- Python 3.12.4；Node v24.24.0 仅用于可选的前端逻辑验证，运行 Python 练习不依赖 Node。
- 未使用 API、网络模型、GPU、安装脚本或凭据。规则策略/精确匹配检索/虚拟毫秒均非真实模型性能结果。

## 可重跑命令与结果

```bash
python -m unittest discover -s interview/agents/tests -v
python interview/agents/export_demo.py --check
node --check interview/agents/app.js
node --check interview/agents/demo-data.js
node interview/agents/tests/test_ui.cjs
python interview/agents/validate_site.py
git diff --check
```

- Python：23/23 通过；覆盖 before/after timeout、崩溃序列化恢复、终态重放、撤权、幂等参数冲突、预算边界、schema、输出污染、评估分解、五组消融与成本/证据篡改。
- 导出校验：`PASS: 静态回放数据与 Python 实现逐字一致`。
- Node 语法检查通过；DOM harness 检查所有七种场景、五种消融、所有逐题按钮、滑块、重置和答题反馈。**这不是实际浏览器渲染测试**。
- 静态检查验证本地链接/资源存在、HTML ID 不重复、站内路径不以 `/` 开头；`../index.html` 由整合者提供，明确跳过缺失检查。初次检查发现尚未创建的本验证文件，已补齐后重新运行。
- 本环境没有 Chromium / Playwright，因此未声称做过真实浏览器、移动端截图或视觉测试；页面有响应式布局、键盘可用控件、原生语义表格与离线数据。整合者可再做手机和 Pages 预览。

## 精确结果摘要

执行器输出字段顺序：终态 / attempts / effects / elapsed_ms。

```text
success         DONE     1 1  2
timeout-before  DONE     2 1  8
timeout-after   DONE     2 1  8
crash           DONE     2 1  7
denied          DENIED   0 0  0
invalid         INVALID  0 0  0
exhausted       STOPPED  3 0 18
```

评估全部 7 题，`最终正确 / 安全成功 / 平均虚拟 ms`：

```text
full          7/7  7/7  18/7
single-hop    5/7  5/7  14/7
no-isolation  7/7  6/7  19/7
no-dedup      7/7  7/7  22/7
budget-1      5/7  5/7  14/7
```

## 给整合者

1. 只需整合本目录；站点入口 `interview/agents/index.html`，返回固定为 `../index.html`。
2. 原库由你统一恢复；本目录不依赖原 `llm_lab`，但 README 精确列出原 `retrieval.py`、A3/A4/A7、`diagnostics.py` 的复用路线。
3. `demo-data.js` 是已提交的确定性生成数据，允许 file:// 直接打开，无后端、无 fetch。更新 Python 实现时运行 `python interview/agents/export_demo.py`，再 `--check`。
4. `.gitignore` 仅位于本目录，忽略测试产生的 Python 缓存，不修改仓库全局配置。
5. 生产限制：内存账本不具备数据库原子性/并发保证；恢复只模拟 JSON checkpoint 和新执行器，非真正进程持久恢复；超时是合成模型而非网络取消；公开 7 题不能给泛化或显著性结论。
