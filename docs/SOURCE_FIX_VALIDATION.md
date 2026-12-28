# 源码高亮与运行引导：验证记录

本次修复针对 main 合并提交 `a5edba4` 后的反馈；不部署、不改仓库设置。

## 根因与改动

- 真实 Chromium 访问用户提供的线上 `llm_lab/attention.py.html`：只有一个 `pre code`，内部 token span 为 0，运行指引为 0，整块代码同色。
- 原 `scripts/build_site.py` 只做 `html.escape`，Markdown 只启用 fenced_code 而没有高亮器；不是 CDN 加载失败。根 README 假定已有 PyTorch，代码页没有真实入口、环境或工作目录信息。
- 统一生成器使用固定版本 Pygments 在构建期按语言分词，本地 CSS 着色；Markdown 保留已有 heading / code 属性与锚点，未知语言纯文本退化，不执行示例内容。
- 源码页提供行号锚点、纯文本复制和下载；行号为 CSS 伪元素，不进入复制的 textContent。原始文件仍逐字下载。
- 根 README、站点 GUIDE、完整 RUNNING 和源码页共用 `scripts/example_catalog.py`；命令本身均为已有 main CLI / 测试，本轮没有新增训练入口。

## 实测记录

### 已完成

- 在本地无未提交文件的临时克隆中，使用 Python 3.12.4 / 已有 PyTorch 2.9.1（强制 CPU）执行 32 条文档命令并核对注意力 JSON 与测试计数，全部退出 0；其后将 shell 语法检查细分为四条，最终命令集待下述全新环境复验。
- 11 项构建单测通过：多语言 token、空白/转义往返、未知语言、已有锚点、源码行号、按文件命令映射和全部高亮前景色对比度 ≥4.5:1。
- 构建为 134 HTML / 262 总文件（逐文件白名单，不含 ZIP），所有本地链接、锚点、动态题目目标及源码 textContent 与原始下载内容一致。
- 实际 Chromium 156.0.8078.149 + Playwright 1.56.1：105 项源码/Markdown 断言及 138 项原站回归通过；覆盖 1440/390/320 源码视口、原站 320/768/1024 扫描、实际剪贴板、下载、#L34、跳转、关闭 JS、未知语言脚本字符串不执行。真实查看手机与桌面截图，并修正空白行号高度；剪贴板拒绝时提供原文文本框，原生选择不混入布局换行或行号（浏览器可能省略最后一个 LF，复制按钮则逐字保留）。

### 尚待完成（PR 就绪前补齐）

全新、无 system-site-packages 的 venv 已完成官方 CPU wheel 安装，实际输出 `3.12.4 2.5.1+cpu False`。官方索引选中的 download-r2 端点过慢，取消未完成的那次下载，改用 RUNNING 中列出的同一官方 wheel canonical 地址成功安装，再执行原索引命令显示 requirement satisfied；不把首次取消的下载说成成功。当前在该环境执行最终 35 条命令，完成后补齐结果。

最小环境未安装 NumPy，torch 2.5.1 导入会在 stderr 提示 `Failed to initialize NumPy`；不是退出失败或缺少本例必需依赖，保留警告日志，运行器分别捕获 stdout JSON 和 stderr。未验证可选 NumPy 安装。

### 已验证的注意力输出（PyTorch 2.9.1 / CPU）

```json
{
  "device": "cpu",
  "output_and_gradient": "passed",
  "future_leakage": "passed",
  "rope_relative_position": "passed",
  "cached_chunk_max_error": {"manual": 0.0, "sdpa": 0.0}
}
```

完整日志与截图保留在项目外私有证据目录，不在发布白名单；本页仅列脱敏结果。未测试 CUDA、多卡、HF 依赖安装或训练、模型下载、Windows/macOS、实体手机、Safari/Firefox 或辅助技术。HF/NCCL 只运行 `--help`，不能视为训练/通信通过。未上传 ZIP、修改 main、部署或修改仓库设置。
