# coding-practice

**从一道手撕题，到可验证的答案。** 基座 / 预训练、后训练 / 对齐、Agent、训练 / 推理系统四条路线，包含原有 24 章和新增 8 组深练。全部为教学练习，不冒充公司真题或招聘标准。

- **[进入学习工作台](interview/index.html)**：搜索、岗位 / 基础筛选、交互实验、本机完成状态与复盘。
- [一周起步计划](interview/PLAN.md) · [评分证据表](interview/RUBRIC.md) · [真实覆盖与差距](interview/GAPS.md)
- [整合验证记录](interview/VALIDATION.md) · [预览 / GitHub Pages 部署](docs/PAGES.md)
- [原工程 README 的恢复副本](README.portable.md) · [原有 24 章索引](docs/chapter-map.md)

## 预览页面（不需要 PyTorch）

```bash
# Python >=3.10。建议在仓库外创建并激活文档专用 venv。
python -m pip install -r requirements-site.txt
python scripts/generate_catalog.py --check
python scripts/build_site.py
python scripts/check_site.py
python scripts/preview_site.py --port 8000
# 打开 http://127.0.0.1:8000/coding-practice/
```

产物为 `_site/`。构建拒绝覆盖旧产物；重建前请确认后仅移除这个生成目录。预览仅服务生成站点，不服务原仓库，不会暴露 ZIP。源码 `interview/index.html` 可直接打开，正式站点请使用构建版（含渲染后的中文讲义、代码阅读页和下载）。

## 运行代码

```bash
# 使用已有 Python >=3.10 / PyTorch >=2.5,<3 环境；无需下载模型
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m llm_lab.checks
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest discover -s interview/foundations -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python -m unittest discover -s interview/post-training -v
python -m unittest discover -s interview/agents/tests -v
python -m unittest discover -s interview/systems -v
python interview/systems/verify.py --strict-integration
```

各题给出本地命令、先修与生产边界；浏览器不执行 Python。CPU 正确性、合成轨迹和解析资源估算**不等于**大模型收敛、泛化或 A100 性能。

## 保留与发布边界

保留原 ZIP、恢复后的 `llm_lab/`、`chapters/` 等用户代码；没有改写压缩包，没有新增许可声明。ZIP 无 LICENSE，第三方资料只链接一手来源，不复制参考站代码 / 字体 / 数据。发布前维护者仍需确认权利；Pages 仅接受 `site-manifest.json` 中审核的页面和示例，排除原 ZIP、私有审阅、机器历史、模型、输出、缓存、凭据与依赖。

`.github/workflows/pages.yml` 默认仅校验 / 构建；只有维护者将审核内容纳入 main、配置 Pages 为 Actions、手动选择 deploy=true 后才可能发布。本次仅本地整合与提交，没有推送、发布、PR 或仓库设置变更。
