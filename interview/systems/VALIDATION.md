# 验证记录与交接

本记录只写本工作区真实执行的检查，不复用原 ZIP 的 GPU 历史跑分。

## 环境与已运行检查

- Python 3.12.4、Node v24.24.0；核心代码只需 Python 3.10+ 标准库。Node 是网页自动测试的可选依赖，不是 Python 实验依赖。
- `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s interview/systems -p 'test_*.py' -v`：**15/15 通过**（训练6、推理9）。包括45组GPipe/独立tick对拍、180次分页GQA/dense对拍、数值和错误状态断言。
- 两个默认 `lab.py` 入口均真实运行成功，输出见各 README 的精确字段；推理默认最大绝对误差为 `5.551115123125783e-17`，阈值 `1e-12`，不以此暗示 BF16 精度。
- `node interview/systems/assets/test_labs.cjs`：**332 项数值断言通过**，包括分页、在线 softmax、roofline、训练公式和非法输入；这不是浏览器渲染测试。
- `node --check interview/systems/assets/labs.js` 与 `git diff --check` 通过。

- `PYTHONDONTWRITEBYTECODE=1 python interview/systems/verify.py`：3 页 HTML 标签配对、本地资源/锚点/viewport/JS 反馈目标及本地 Markdown 链接通过；**96组训练成本、45组调度、9组roofline、75组attention、2组页状态**的 Python↔JavaScript 数值一致性通过。
- 两方向默认命令及 README 的 DP=1、page_size=1/batch=8/Hkv=1 变体共4个 CLI 正常退出且输出可解析 JSON；`--pp 3`、`--kv-heads 3`、`--page-size 0` 均按预期以 **exit code 2** 拒绝输入。
- 所有公式数字是可复算模型值；测试日志中的 CPU 执行耗时不作为任何硬件吞吐结论。

## 明确限制

- 没有运行/申请 GPU，没有 CUDA/Triton kernel、NCCL 带宽、真实模型性能或生产服务结论。所有毫秒数要么明确标成合成时间戳，要么为假想设备参数下的乐观解析下界。
- 当前系统没有 Chromium/Firefox 或 Playwright，**未声称完成真实浏览器/移动端截图验证**。静态页面提供 viewport、响应式布局、键盘焦点、标签、状态反馈、代码/时间线横向滚动，所有资源本地相对链接；应在最终集成后做一次真实手机宽度和桌面浏览器检查。
- 分页实现不包含 prefix sharing、COW、量化、抢占/eviction、offload、并发锁或连续批处理调度。在线算子仅前向、小规模 CPU 正确性。
- 显存模型只算持久状态与一类 gather buffer 预算；通信模型固定同步策略，不能当作 PyTorch 所有版本的运行承诺。

## 给整合者

- 所有新增内容仅 `interview/systems/`；保留 ZIP，原库只在私有临时目录阅读，未恢复进本分支，也未改其他目录。
- 入口为 `interview/systems/index.html`，方向根返回 `../index.html`；两个子方向各有 README、index.html、代码和自动测试。
- 请统一恢复原归档后检查原资源链接；此方向不复制良好原实现。入口、完整盘点与新增价值见 [README.md](README.md)。
- `verify.py` 对原库与 `interview/index.html` 的已知外部集成缺失项逐个打印 `INTEGRATION pending`，不隐藏为完整站点通过；恢复后可用 `python interview/systems/verify.py --strict-integration` 要求全部存在。
- HTML 不依赖根路径，适配 `/coding-practice/` 子路径；没有 fetch、CDN、外部字体、后端、存储或未完成按钮。交互公式可选用 Node 验证，不要求额外安装包。
