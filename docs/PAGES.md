# 构建、来源映射与审核

[代码目录](../index.html) · [运行指南](../interview/GUIDE.md)

## 数据流

- `examples/{foundations,alignment,agents,training,serving,models}/catalog.json`：JSON 数组，是新知识点的唯一运行记录。不在首页再维护一份题单，不按旧章节凑题数。
- `scripts/topic_catalog.py`：共用校验、AST 函数行号定位、Python 本地 import 闭包、命令显示和映射导出。它不 import 或执行示例。
- `scripts/topics.py`：标准库 CLI，`list` 搜索、`show` 查看、`run` 使用当前解释器执行记录的 argv，`check` 静态校验，`export` 输出映射。
- `scripts/topic_site.py` / `build_site.py`：生成根目录、旧 `interview/index.html` 兼容目录、`topics/<id>/index.html` 和 `topic-map.json`。源码页仍沿用 Pygments 构建期高亮、原文下载、复制和 `#L123` 行号。
- `lecture-index.json`：固定上游提交的短标题、文章路径与专题关系，仅用于核对出处；不是运行清单。构建不访问原站。
- 旧代码仍使用 `scripts/example_catalog.py` 的已验证命令，旧交互实验数据仍由 `scripts/generate_catalog.py` 生成；`generate_run_docs.py` 只生成旧运行手册，不再向 README / GUIDE 复制整段安装说明。

新目录与旧实验不强行一一配对。允许多个专题共用实现，但每条记录仍需自己的真实函数名、参数和有意义的预期结果。没有代码的条目用 `reading` 并说明原因，不把它计为可运行。

## catalog 契约与定位

必需字段为 `id`、`source`、`title`、`kind`、`file`、`argv`、`focus`、`expect`、`note`。`source` 相对 `learning/llm-interview/`（兼容带此目录前缀的输入，导出时统一去掉）；`id` 必须是文章末级文件名去掉 `.html`。标题与固定上游快照一致，不另写广告标题。

`file` 是相对仓库根目录的真实 `.py`；`focus` 是函数、类或 `Class.method`。AST 定位不靠文本猜行号，简单名字有歧义时必须给完整限定名。`argv` 是字符串数组，入口只接受本地 `python path.py` / `python -m package.module`，不接受 shell、`python -c` 或解释器开关。显示时按 POSIX 安全引用，执行时传参数数组、固定 cwd、`shell=False`，返回子进程退出码。这不是代码沙箱，catalog 和源码仍需人工审核。

`reading` 的 `file`、`focus`、`expect` 必须为空字符串，`argv` 必须为空数组。重复 ID / 原文路径、未知出处、标题漂移、找不到的函数、目录越界、符号链接或不可执行入口都会使构建失败。

静态依赖从入口与实现的 Python import 闭包获得，可能包含可选 import，不能替代源码中动态依赖、输入数据和资源条件的说明。只有 `.py` 闭包获准发布；数据、配置、其他资产仍必须显式列入 `site-manifest.json`。不要把 `outputs/`、checkpoint 或下载目录加入 catalog。

## 本地构建

Python ≥3.10，站点依赖与 ML 环境可分开安装。以下命令从仓库根目录运行：

```bash
python -m pip install -r requirements-site.txt
python scripts/topics.py check
# 集成六个分支后必须执行严格模式，缺任何一份都失败
python scripts/topics.py check --require-all
python scripts/coverage_report.py --check
python scripts/social_report.py --check
python scripts/generate_catalog.py --check
python scripts/generate_run_docs.py --check
python scripts/test_topic_catalog.py
python scripts/test_site_build.py
python scripts/build_site.py
python scripts/check_site.py
python scripts/preview_site.py --port 8000
```

打开 `http://127.0.0.1:8000/coding-practice/`。只监听回环地址、只服务 `_site/`，不要直接启动仓库根目录的 HTTP server。构建拒绝覆盖现有 `_site/`；先确认旧产物路径和内容，再自行清理，或在干净检出构建。缺失 catalog 在独立开发时会明确提示，绝不补假记录；最终集成用严格模式，不能以空目录通过验收。

`check_site.py` 检查生成产物的真实本地路径 / 锚点、旧实验动态目标、专题集合、原文回链、完整源码原文往返、AST 起止行、映射新鲜度、CSS 资源与资产哈希。原有源码复制 / 高亮断言保留；不会为了新界面删掉关键检查。

## 浏览器回归

工具安装在仓库以外，不进入发布目录。示例使用 bash 环境变量 `TOOLS` 指向你选定的工具目录：

```bash
TOOLS="$(mktemp -d)"
npm install --prefix "$TOOLS" playwright@1.56.1
"$TOOLS/node_modules/.bin/playwright" install chromium
PLAYWRIGHT_MODULE="$TOOLS/node_modules/playwright" node tests/site_browser.cjs
PLAYWRIGHT_MODULE="$TOOLS/node_modules/playwright" node tests/source_browser.cjs
```

先保持上一节预览服务运行。可设置 `SITE_URL`、`SITE_PYTHON`、`CHROMIUM_EXECUTABLE`、`SCREENSHOT_DIR`。新回归默认要求实际非空专题：逐记录检查原文、命令、预期、源码精确复制和行锚点；还检查桌面 / 手机、搜索组合与 URL 恢复、清空、键盘、无 JS、旧 URL、复盘存储、原有四方向交互和 320/768/1024 宽度。`source_browser.cjs` 继续检查颜色、原文剪贴板 / 下载、拒绝剪贴板的回退和源码空行。

只有尚无六个外部分支的共用层开发，可临时用 `ALLOW_EMPTY_TOPICS=1` 测试旧实现与空目录，并会明确报告专题覆盖待接入。它不是最终验收；使用临时目录中少量真实来源与已有实现做专题接线验证，不把测试目录或占位 catalog 提交进仓库。

## 全部 CPU 实例与旧模块的统一验收

在干净克隆和独立 CPU venv 中，按[运行指南](../interview/GUIDE.md)安装固定版本 torch，随后执行：

```bash
python scripts/verify_all.py --legacy --group-verifiers
```

逐条执行 173 个非空文章 argv（不跳过共用项）、七道社招手写命题、六组单测，再执行各组 README 验证器、补充的累积梯度/真实 CPU 计时、旧实现 35 条文档命令与扩展回归。每项 stdout/stderr、退出码、环境与提交记录在站点以外的私有临时目录；报告位置会打印。目录检查不等于数值验收，入口中的断言和单测必须同时通过。CI 的 `cpu-examples` 复用同一命令，部署还必须等待它通过。

`examples/__init__.py` 只声明包，不加载 torch。统一测试指定 `unittest discover -t .`，保证测试按包导入；否则使用相对 import 的测试会被误当成顶层文件。本次保留旧 `llm_lab` 和 `interview` 函数路径，作为新实验的共用计算库与回归基线，而不是复制一份包装。旧章节、原交互与复盘 URL 保留，新首页不再把旧章节题单作为知识主线。

## 两站本地串联（不发布）

先取得独立的 collections master 副本，审核交付的仅 `learning/` 补丁。该副本里运行 `python learning/link_code.py --check`；它只检查本地快照与共享 loader，不联网、不依赖 coding-practice 的构建。然后用两个明确的目录启动隔离预览，下面的变量由审阅者设置为自己的路径：

```bash
python scripts/preview_pair.py --site "$BUILT_SITE" --collections-learning "$COLLECTIONS_LEARNING" --port 8001
# 另一个终端，仍在仓库根目录
PLAYWRIGHT_MODULE="$TOOLS/node_modules/playwright" node tests/two_site_browser.cjs
```

`BUILT_SITE` 指向已生成的 `_site`，`COLLECTIONS_LEARNING` 只指向独立副本的 `learning`。打开预览命令在终端输出的本地入口，不将临时预览地址写入正式导航。预览只在响应中把两站公开 URL 换为同源本地路径，不改发布制品；不暴露仓库根、`.git`、父目录或目录列表。两套原有浏览器回归仍对未改写的 8000 端口运行，避免掩盖真实生产链接错误。

### 共用层开发阶段的历史验证（不是最终整合结论）

- 基线核对为 `origin/main=b6990c7`，源码高亮与 ZIP 删除均保留；未引入六个专题分支、未改用户已有工作区。
- catalog / 安全单测 10 项、原构建 / 高亮及运行资源单测 12 项通过；旧 catalog 与运行手册新鲜度通过。
- 无外部分支的本工作分支：构建 136 个 HTML 页面，2067 个本地链接 / 锚点通过；严格模式按预期拒绝六份缺失的 catalog，未将它报告成最终覆盖通过。
- 独立临时目录：从上游快照取真实标题 / 路径，复用现有训练解析实现构造三条 shared 与一条 reading 接线记录；包含 `python -m` 入口、不同函数行号与共用文件。实际 CLI 运行得到 `gpipe_ticks=18`、`persistent_state_bytes_per_rank=7000000000.0`；构建 142 页、2174 本地链接 / 锚点通过。它们仅用于接线，不作为新专题实现提交。
- Chromium 141 / Playwright 1.56.1：新目录与旧交互 177 项、源码 / Markdown 105 项浏览器断言通过；覆盖桌面、390/320 手机宽度、组合搜索、查询恢复、复制、行锚点、无 JS、旧 URL 与旧复盘存储。测试浏览器与中文字体只装在站点以外，未带入制品。
- 原 Agent 标准库测试 23 项、systems 标准库测试 15 项通过；基座 JS 6 项、后训练 / Agent DOM 接线测试与 systems 的 332 项 JS 数值断言通过。没有把这些结果冒充 CUDA、多卡、真实模型或六分支的完整验证。

整合后仍须复核指定原文章清单、运行 `topics.py check --require-all`、逐专题实际执行其 argv，并对最终目录再运行构建 / 链接 / 两组浏览器回归。本分支没有待提交的临时 catalog、模型或截图。根 `.gitignore` 将原 `models/` 限定为 `/models/`，以免误忽略应交付的 `examples/models/` 源码。

## 原站核对与独立反向链接补丁

本次只读核对 [collections 的固定 master 提交](https://github.com/daiwk/collections/tree/b58da553d69289b293397d508300c2f636d96c68/learning/llm-interview)、[实际主站](https://daiwk.github.io/collections/learning/llm-interview/index.html)和[因果注意力页面](https://daiwk.github.io/collections/learning/llm-interview/algorithm/01-transformer/causal-attention.html)。保留的是原站短标题与路径 / 关系元数据，不搬运长篇讲义或资源。

已确认：

- 站点源是 `learning/llm-interview/_source/{foundations,algorithm,models,training,serving,agents,practice}.json`，各 `sections[].lessons[]` 给出原始知识点；根目录 `gen_learning.py` 生成页面，而不是把此处 Markdown 挂进另一套主题。
- `gen_learning.py:CHAPTERS` 合并部分上下篇，旧 URL 跳到主页面 `#second`，内部锚点改为 `#second-math`、`#second-lab` 等。快照同时保留原路径和 canonical 深链，不能只按目录数算文章。
- `_source/deep-dives.json` 给出讲义的真实 `path`、`markdown`、`lessons` 关系；深入讲义不一定在知识点所在的同一目录。
- 共享资源是本地 `_assets/learning.css`、`lesson.js`、`lab.js`、`schematic.js`、`state-matrix.js` 和 `katex/`；不需要向 coding-practice 搬这些脚本 / 字体。
- 原站已有 `index.html#paths`、`deep-dives.html` 和 `practice/interview.html`，所以本首页只链接这些入口，不复制课程与岗位题单。

本次在工作区之外的干净 master 副本制作了 `daiwk/codebook-links-review` 独立本地分支，没有向 collections 推送。由于用户要求只改 `learning/`，不修改位于仓库根的 `gen_learning.py`：使用现有 `_assets/lesson.js` 和 `_assets/deep-dives/study.js` 两种共享 loader 加载一个本地 `code-links.js`。本地快照只存 173 条可运行文章路径/ID、4 个历史重定向和 25 个社招锚点，不复制讲义或跨站 fetch。两篇 `reading` 不挂运行链接。合篇的旧地址继续回主篇实现，不作为新增覆盖。

在原站执行现有生成器后，运行 `python learning/link_code.py` 幂等恢复共享加载器与唯一社招页的脚本标签；用 `--check` 防止重生成时丢失。导航以渐进增强方式插到原 h1/h2 旁，依赖原站已有 JavaScript；禁用 JS 时原讲义不受影响，但不会新增跨站链接。coding-practice 的静态代码目录和原文回链仍不依赖 JS。只在维护者主动审阅更新时通过 `--import-map` 导入外部导出快照，**两个站都不以另一站构建或在线可用为前提**。若今后获准修改原站根生成器，可将同一快照改为构建期普通锚点以补足无 JS 体验。

校验数据包含 `source`、`source_url`、`canonical_source_url`、`topic`、`permalink`、`file`、`focus`、`line_start/end`、`code`、`argv`、`expect`、`note`。`code` 是相对 coding-practice 发布根目录的源码阅读页与行锚点；`permalink` 不随代码行号变化。两站可检查 source 是否存在、topic 是否生成、focus 是否仍真实存在，不必请求在线模型。

刷新上游元数据需显式运行 `python scripts/sync_lecture_index.py`（需要已配置的只读 `gh api` 能力），工具固定解析公开 JSON 和 `CHAPTERS` 字面量，不 import 或执行外部脚本。审核 `lecture-index.json` 差异后再提交；常规 CI / 构建完全离线使用快照。

## 发布与权限

站点只发布 `site-manifest.json` 显式文件及通过 catalog 校验的 Python 文件 / 本地 Python 依赖，不递归复制整个仓库，不发布 ZIP。`b6990c7` 的 ZIP 删除保持不变。私钥、常见令牌和机器绝对路径的扫描仅为防误传辅助，不能替代人工隐私 / 权利审核。

`.github/workflows/pages.yml` 的 PR 阶段严格校验六份 catalog、运行单测、构建并上传制品；不自动发布。手动 workflow 的 `deploy` 默认 false，只有维护者在 main 明确选择 true 才进入受保护的部署 job。本轮只在工作分支提交，不推送、不部署、不修改仓库设置。
