# 查代码与运行

[代码目录](../index.html) · [知识主站](https://daiwk.github.io/collections/learning/llm-interview/index.html) · [旧实验运行手册](../docs/RUNNING.md)

## 找到文章对应的函数

网页目录可以搜标题、路径、函数和运行参数。分类对应代码维护目录，不重新安排原站学习路线。进入专题后先看命令和结果判据，再点击函数行号；源码在页面内完整展示，也可以下载原始 `.py`。同一实现服务多篇文章时标成“共用实现”，不同入口参数和阅读位置仍分别给出。

终端只查目录时不需要第三方依赖。在仓库根目录执行：

```bash
python scripts/topics.py list
python scripts/topics.py list softmax
python scripts/topics.py list --group serving
python scripts/topics.py check
```

`list` 返回的首列是完整 `id`。使用 `python scripts/topics.py show <id>` 看源码位置、原文、命令和预期；使用 `python scripts/topics.py run <id>` 执行相同的参数数组。不要把尖括号占位符原样复制，也不要把整段命令放进 Python 提示符。

执行器固定使用当前 Python、仓库根目录和记录中的参数，不启动 shell、不修改参数、不安装依赖。它不是安全沙箱；运行前仍应阅读仓库代码。退出非零会原样返回；退出 0 后还需核对具体 `expect`。`reading` 记录没有运行入口，网页和终端都如实显示原因。

## 环境与依赖

```bash
git clone https://github.com/daiwk/coding-practice.git
cd coding-practice
python3 -m venv .venv
source .venv/bin/activate
python scripts/topics.py list
```

以上激活命令用于 Linux/macOS bash/zsh。Windows PowerShell 可用 `py -3 -m venv .venv`，随后运行 `.venv\Scripts\Activate.ps1`。构建和命令框的 shell 复制格式按 POSIX 展示；当前示例的普通 `python -m ... --case ...` 参数也可直接在 PowerShell 输入，不含 shell 拼接。

专题页“静态依赖”来自入口和源码的本地 Python import 闭包，**不是已实测安装清单**，可选 import 也可能列出；动态导入、外部数据和额外运行条件还需看源码中文注释。标准库例子无需 pip；需要 torch 时，可在独立 CPU 环境安装：

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

Linux x86_64 / Python 3.12 若官方索引转向 `download-r2` 后长时间无进展，可使用同一官方 CPU wheel 的主域名（不是换版本）：

```bash
python -m pip install 'https://download.pytorch.org/whl/cpu/torch-2.5.1%2Bcpu-cp312-cp312-linux_x86_64.whl' --index-url https://download.pytorch.org/whl/cpu
```

其他 Python / 平台不能照抄 cp312 Linux wheel。最小环境未安装 numpy 时，部分 torch 路径会提示 NumPy 不可用；本轮 CPU 实例不调用 NumPy 桥接，不把这个警告当作安装完成 numpy，也不隐藏其他异常。

旧代码已有的 CPU 安装、参数、预期输出、checkpoint 前置步骤和常见错误统一在[从克隆到可验证结果](../docs/RUNNING.md)维护。需要 numpy 等其他依赖时只安装专题实际使用的包，不为浏览目录安装整套训练框架。真实 CUDA、多卡、HF 模型实验另需相应资源；教学模拟不能作为硬件吞吐证据。

## 浏览与复制

- `/` 聚焦目录搜索，`Escape` 清空关键词；分类和类型筛选可叠加，URL 保留查询状态。
- Tab / Shift+Tab 导航；首个链接跳到正文，可见焦点不依赖鼠标悬停。
- 所有知识点链接静态生成，不启用 JavaScript 也能查分类、读代码和下载；筛选与复制按钮需要 JavaScript。
- 源码高亮在构建期完成；行号为 `#L123` 锚点，不进入复制内容。剪贴板被拒绝时会选中纯文本备用框，使用 Ctrl+C / ⌘C。
- 移动端列表优先显示知识点与源码位置；进入专题即可复制完整短命令。长代码只在局部滚动。
- 新目录不保存进度或评分、不上传任何输入。旧复盘页仍使用本机 `coding-practice:learning:v1`，不会迁移或删除已有记录；浏览器存储不可用时退化为当前会话。

## 目录尚未接入或记录有误

`topics.py check --require-all` 会检查六份 catalog 是否齐全；普通 `check` 允许独立分支先开发，缺失目录会明确输出。网页不填假数据。记录的文件、函数、标题、原文路径、重复 ID 和不合法入口都会使构建失败，修复 catalog 或实际代码后重新验证。

来源映射见构建站点的 `topic-map.json`，或在终端执行 `python scripts/topics.py export`。原文章迁移时先核对 `lecture-index.json` 的固定上游版本，不手工改生成的专题页。
