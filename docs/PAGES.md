# 预览与审核后发布 GitHub Pages

[学习入口](../interview/index.html) · [验证记录](../interview/VALIDATION.md)

## 架构

源页面是HTML/CSS/原生JS，无bundler、CDN、API或外部字体。Python-Markdown仅在构建时将已审核Markdown渲染成阅读页；固定版本Pygments在构建期为源码和有语言标记的代码块生成token，使用本地生成的CSS，无浏览器高亮依赖。未知语言不猜测，安全退化为纯文本。Python / shell / JSON / TOML / JS / CSS源码都有阅读页，仍保留原文件供下载。所有内链为相对路径，能部署到 `/coding-practice/`，不假设站点占域名根目录。

`site-manifest.json`为逐文件白名单，不使用`cp -r .`、ZIP解包或通配整个仓库。`scripts/build_site.py`拒绝非文本格式、越界/符号链接、常见私钥/令牌及机器绝对路径；生成`_site/asset-manifest.json`供检查。扫描是防误传的辅助，不替代人工权利/隐私审阅。无LICENSE的原ZIP不发布、不新增许可；第三方材料只链接不镜像。

## 本地可复现构建

```bash
# 在项目外创建专用venv，激活后从仓库根执行
python -m pip install -r requirements-site.txt
python scripts/generate_catalog.py --check
python scripts/generate_run_docs.py --check
python scripts/test_site_build.py
python scripts/build_site.py
python scripts/check_site.py
python scripts/preview_site.py --port 8000
```

打开 `http://127.0.0.1:8000/coding-practice/`，实际工作台为 `/coding-practice/interview/index.html`。根入口有跳转与静态备用链接。只监听127.0.0.1，只服务`_site/`；外部访问由IDE端口转发，别为了预览服务仓库根目录。构建会拒绝覆盖已存在的`_site`；重建前确认路径与内容后，只移除这个生成目录。它已被Git忽略。

源目录直接file打开可用题库/实验/本机记录；构建版还提供风格统一的文档和代码页面。`localStorage`按来源隔离，换协议/端口不会迁移进度。输出资产清单中的哈希仅用于完整性与可复现性检查，不是签名或授权证明。

## 工作流

`.github/workflows/pages.yml`可复用：

1. PR只做检查、构建并上传`_site`页面制品，无发布权限；不会安装PyTorch/浏览器。
2. 手动`workflow_dispatch`默认`deploy=false`，只构建。没有push自动发布触发器。
3. **未来维护者明确许可后**才把内容纳入main，人工审核白名单与资产、确认权利，在仓库设置中将Pages来源改为GitHub Actions，并配置github-pages环境保护/审批。
4. 由维护者在main手动选择`deploy=true`，部署job仅有`pages:write`与`id-token:write`，用`upload-pages-artifact`/`deploy-pages`。非main与PR均不能进入deploy。

本地或PR通过不代表线上已更新。源码高亮修复使用独立分支和PR，只有维护者之后合并并明确部署才会更新Pages；修复任务不合并、不部署、不改Settings。

## 新增内容时的审查门槛

- 先核对中文题面/公式/代码/默认JS数值一致，给seed、单位、近似前提和失败边界。
- 原有章节索引变更后运行`python scripts/generate_catalog.py`并提交生成文件；新深练在生成器中添加，不手工漂移数据。
- 运行命令只修改 `scripts/example_catalog.py`，然后运行 `python scripts/generate_run_docs.py`；README / GUIDE生成区、RUNNING、代码页不各自复制维护。用 `python scripts/verify_examples.py` 在临时检出执行文档命令（会写本地 outputs，不安装软件）。
- 单独将已审阅文件加入manifest的`files`，不要改成目录通配；未列文件不可能出现在输出。
- `check_site.py`检查真实产物的本地资源/锚点、目录跳转、动态catalog目标、CSS资源与额外文件；浏览器验收脚本见`tests/site_browser.cjs`。
- 图片、字体、第三方库、数据集要先有可核对许可和隐私审查；Pygments（BSD）只作构建依赖，不发布其Python实现或依赖目录。源码复制功能仅使用本站原生JS。
