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

- 在无未提交文件的临时克隆中，使用 Python 3.12.4 / 已有 PyTorch 2.9.1（强制 CPU）先执行 32 条文档命令，全部退出 0；其后将 shell 语法检查细分为四条。
- **最终复验：**干净检出 `81f4454`，全新、无 system-site-packages 的 venv，Python 3.12.4 / PyTorch **2.5.1+cpu** / Linux x86_64；执行 `python scripts/verify_examples.py` 的 **35 条文档命令全部退出 0**，注意力 JSON 和 85 项 Python 方法计数断言通过。当前 Node 为 24.24.0。
- 另从 GitHub 真实克隆 main `a5edba4c25836cba762d0ae7715f2c8b84d65b96`，在同一全新 CPU venv 执行 `python -m llm_lab.attention --device cpu`，退出 0；因此这不是依赖 PR 新 Python 入口才能运行的示例。
- 11 项构建单测通过：多语言 token、空白/转义往返、未知语言、已有锚点、源码行号、按文件命令映射和全部高亮前景色对比度 ≥4.5:1。
- 构建为 134 HTML / 262 总文件（逐文件白名单，不含 ZIP），所有本地链接、锚点、32 个动态题目目标及源码 textContent 与原始下载内容一致。构建工具环境不含 torch，Markdown 3.8.2 / Pygments 2.19.2。
- 实际 Chromium 156.0.8078.149 + Playwright 1.56.1：105 项源码/Markdown 断言及 138 项原站回归通过；覆盖 1440/390/320 源码视口、原站 320/768/1024 扫描、实际剪贴板、下载、#L34、跳转、关闭 JS、未知语言脚本字符串不执行。真实查看手机与桌面截图，并修正空白行号高度；剪贴板拒绝时提供原文文本框，原生选择不混入布局换行或行号（浏览器可能省略最后一个 LF，复制按钮则逐字保留）。

### 安装结果与未掩盖的警告

全新、无 system-site-packages 的 venv 已完成官方 CPU wheel 安装，实际输出 `3.12.4 2.5.1+cpu False`。官方索引选中的 download-r2 端点过慢，取消未完成的那次下载，改用 RUNNING 中列出的同一官方 wheel canonical 地址成功安装，再执行原索引命令显示 requirement satisfied；不把首次取消的下载说成成功。安装 `requirements-site.txt` 也完成，未使用系统 torch、未修改 pip 配置或关闭 TLS 验证。

最小环境未安装 NumPy，torch 2.5.1 导入会在 stderr 提示 `Failed to initialize NumPy`；不是退出失败或缺少本例必需依赖，保留警告日志，运行器分别捕获 stdout JSON 和 stderr。未验证可选 NumPy 安装。

### 已验证的注意力输出（PyTorch 2.5.1+cpu 与 2.9.1 / CPU 均相同）

```json
{
  "device": "cpu",
  "output_and_gradient": "passed",
  "future_leakage": "passed",
  "rope_relative_position": "passed",
  "cached_chunk_max_error": {"manual": 0.0, "sdpa": 0.0}
}
```

### 四方向及其他代表性输出

| 现有 CLI / 测试 | 本轮 CPU 实际结果 |
|---|---|
| foundations attention_lab | offset_mask 为 `[[1,1,1,1,0],[1,1,1,1,1]]`，SDPA 误差 `2.220446049250313e-16`，chunk 误差 `0.0` |
| post-training/examples.py | SFT loss `1.3862943611198906`，DPO loss `0.5981388693815918`，margin `0.2` |
| agents/runtime.py --scenario timeout-after | status `DONE`，attempts `2`，effects `1`，虚拟 elapsed_ms `8` |
| agents/evaluate.py --variant no-isolation | final_accuracy `1.0`，safe_success_rate `0.8571428571428571` |
| systems/training/lab.py | persistent_state_bytes_per_rank `7000000000.0`，dp_sent_bytes `63000000000.0`，gpipe_ticks `18` |
| systems/inference/lab.py | paged attention 最大误差 `5.551115123125783e-17`，KV `131072` bytes/token |
| llm_lab.train / serving | 两步 CPU FP32 保存 checkpoint；greedy_tokens_equal `true` |
| llm_lab.posttrain | SFT 两步保存，再由 DPO --init 读取本轮 SFT checkpoint，两者退出 0 |
| Python 回归 | foundations 27 + post-training 12 + Agent 23 + systems 15 + 原库 checks 8 = 85 方法，全部 OK |
| JS / 集成 | foundations 6 测试、post/Agent 接线烟测、systems 332 数值断言通过；strict-integration 无 pending，跨语言对拍通过 |

浮点末位可随平台变化，结果判据优先看断言和误差容限，不把这里的合成任务分数当泛化证据。完整命令由 `scripts/example_catalog.py` 生成到 [运行手册](RUNNING.md)。

完整日志与截图保留在项目外私有证据目录，不在发布白名单；本页仅列脱敏结果。未测试 CUDA、多卡、HF 依赖安装或训练、模型下载、Windows/macOS、实体手机、Safari/Firefox 或辅助技术。HF/NCCL 只运行 `--help`，不能视为训练/通信通过。未上传 ZIP、修改 main、部署或修改仓库设置。
