# coding-practice

按[原站知识点](https://daiwk.github.io/collections/learning/llm-interview/index.html)查实现、读中文注释、在终端运行并核对结果。原理、学习路线和社招题单在知识主站维护，这里只维护代码和验证。

- **[打开代码目录](https://daiwk.github.io/coding-practice/)**：按知识点标题、函数名或文件路径搜索；每条记录链接准确原文。
- 代码与索引在 `examples/{foundations,alignment,agents,training,serving,models}/`；各目录的 `catalog.json` 是专题信息的唯一来源。未接入的目录会明确提示，不用样例充数。
- 原有 `llm_lab/`、`interview/` 代码和交互实验继续保留：[已有实验索引](docs/chapter-map.md)、[原工程说明](README.portable.md)。旧源码页和 `interview/practice.html?id=...` 仍可用。
- [逐篇实现与边界](docs/COVERAGE.md)区分 151 篇常规专题、24 篇深入讲义、共用命令与纯阅读；[25 道社招题映射](docs/SOCIAL_INTERVIEW.md)列出可验证部分与未实现部分，不把参数变化当作独立实现。
- [本轮整合验收](docs/INTEGRATION_VALIDATION.md)记录干净 CPU 安装、197 项编排实跑、浏览器链路和未测能力；历史验证与本轮结果分开保存。

当前为未推送、未发布的 `daiwk/lab-codebook` 审阅分支；公开 main / Pages 不会自动出现这里的新命令或页面。下述公开克隆路径用于改动获准进入主干后；本次审阅请从交付的本地分支或 bundle 克隆，不要误把公开旧站当作新版本。

## 在终端找代码

Python ≥3.10，以下命令在仓库根目录执行。查目录无需安装 torch、联网或下载模型。

```bash
git clone https://github.com/daiwk/coding-practice.git
cd coding-practice
python scripts/topics.py list
python scripts/topics.py list attention
python scripts/topics.py list --group training
```

复制列表中的完整 `id`，再执行 `python scripts/topics.py show <id>` 查看函数行号、实际命令、原文和预期结果；`python scripts/topics.py run <id>` 使用当前解释器执行同一份 `argv`，保留退出码，不经 shell、不自动安装软件。`reading` 会说明为什么不提供代码，不能当作已实现。

依赖按专题源码的真实 import 静态列出；安装和平台说明见[运行指南](interview/GUIDE.md)。比较输出时不仅看退出 0，还要核对 `expect` 指定的数值、容差或不变量。机制模拟、解析成本和 CPU 对拍不等于真实大模型训练效果或 GPU 性能。

## 构建与校验

```bash
python -m pip install -r requirements-site.txt
python scripts/topics.py check
python scripts/coverage_report.py --check
python scripts/social_report.py --check
python scripts/generate_catalog.py --check
python scripts/generate_run_docs.py --check
python scripts/test_topic_catalog.py
python scripts/test_site_build.py
python scripts/build_site.py
python scripts/check_site.py
python scripts/preview_site.py --port 8000
# 浏览 http://127.0.0.1:8000/coding-practice/
```

站点由 catalog 生成，未构建的根 HTML 仅给操作提示。`_site/` 已存在时构建会拒绝覆盖；先确认它仅含旧产物，再自行清理，或在干净检出中构建。构建不需要 torch、CDN、在线模型或外部字体。[构建与浏览器回归](docs/PAGES.md)包含完整检查方式。

安装 CPU torch 后，统一运行 `python scripts/verify_all.py --legacy --group-verifiers`：逐文章执行所有非空 argv，运行六组单测、七道社招手写题与旧实现回归，完整输出写到站点以外的私有临时目录。它不是仅检查目录或退出码的源码扫描；具体数值断言在各例子与测试中执行。

专题永久入口为 `https://daiwk.github.io/coding-practice/topics/<id>/`。站点的 `topic-map.json`（本地可用 `python scripts/topics.py export`）给出原文章相对路径、永久入口、实际文件和 AST 行号，便于两站校验；更新来源目录用只读工具 `scripts/sync_lecture_index.py`，不在构建时联网。

## 发布边界

基线 `b6990c7` 已删除原 ZIP；不恢复、不打包或发布它。站点只发布显式白名单及 catalog 指向的 Python 源码 / 本地 Python 依赖，不复制仓库、模型、输出、凭据或本机材料。PR 只检查和构建；发布仍需维护者人工审核并在 main 手动授权，本次重构不推送或部署。
