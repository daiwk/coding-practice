# 源码高亮与运行引导：验证记录

本次修复针对 main 合并提交 `a5edba4` 后的反馈；不部署、不改仓库设置。

## 根因与改动

- 真实 Chromium 访问用户提供的线上 `llm_lab/attention.py.html`：只有一个 `pre code`，内部 token span 为 0，运行指引为 0，整块代码同色。
- 原 `scripts/build_site.py` 只做 `html.escape`，Markdown 只启用 fenced_code 而没有高亮器；不是 CDN 加载失败。根 README 假定已有 PyTorch，代码页没有真实入口、环境或工作目录信息。
- 统一生成器使用固定版本 Pygments 在构建期按语言分词，本地 CSS 着色；Markdown 保留已有 heading / code 属性与锚点，未知语言纯文本退化，不执行示例内容。
- 源码页提供行号锚点、纯文本复制和下载；行号为 CSS 伪元素，不进入复制的 textContent。原始文件仍逐字下载。
- 根 README、站点 GUIDE、完整 RUNNING 和源码页共用 `scripts/example_catalog.py`；命令本身均为已有 main CLI / 测试，本轮没有新增训练入口。

## 实测记录

验证进行中；最终提交前补齐准确环境、输出与边界，不把计划写成通过。
