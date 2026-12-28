# 整合验收记录

[机器可读摘要](evidence.json) · [可打开的学习工作台](index.html)

## 来源与隔离

整合分支：`daiwk/llm-interview`。基线已包含 foundations 的 `74d4549`、`4809579`；确认祖先后，分别no-ff合并后训练`3ce6c97`、Agent `3f4c942f8c4577aaa9c3814eeae852a85f10e072`、systems `0860e1b769c3023a444da80b412f4013d5c33a96`。四路线报告均声明已提交且干净，本次未复制任何其他工作区的未提交内容。

保留原ZIP和用户代码，不修改main或其他工作区；没有远程推送、发布、PR或设置变更。原方向报告仍位于各方向的VALIDATION/RECOVERY中，整合新增的验收口径以本记录为准。

## 可重复命令

代码检查：在已有PyTorch/Node环境运行 `python scripts/validate_labs.py`；它禁用GPU，将逐命令日志和微型checkpoint写到项目外临时目录，并检查每个退出码。构建检查与预览见[部署说明](../docs/PAGES.md)。浏览器测试见 `tests/site_browser.cjs`，测试依赖在项目外安装，不纳入发布。

## 已实际通过的代码检查

环境：Python 3.12.4、PyTorch 2.9.1（强制CPU）、Node 24.24.0。四方向合并后重新运行，不沿用各方向自报数字：

| 检查 | 实际结果 |
|---|---|
| foundations | 27项Python：24项数值/梯度/反例 + 3项静态入口；Node 6项 |
| post-training | 12项Python：10项损失/梯度 + 2项站点；Node数值与DOM接线烟测 |
| Agent | 23项Python；JS DOM/数据一致性；导出新鲜度；静态链接 |
| systems | 15项Python；332项JS数值断言；strict-integration通过，无pending |
| systems跨语言 | 96成本配置、45调度、9 roofline、75 attention、2页状态一致 |
| 原库检查 | llm_lab.checks 8项；手写/SDPA前向与梯度、RoPE、cache；CPU短序列benchmark仅用作可运行检查，不引用其计时 |
| 原库训练/生成 | FP32单进程2步tiny训练、保存/加载checkpoint、full/cache greedy对照 |
| 原库后训练 | SFT、DPO、LoRA、PPO、GRPO各2步；DPO/LoRA读取本轮SFT checkpoint，不使用用户旧输出 |
| 原库其他入口 | memory、MoE拥塞/容量、retrieval的evaluate/rag/agent、diagnostics五任务均退出0 |
| 两rank框架路径 | 额外实际运行Gloo/CPU DDP两步：world=2，global_batch=4，25696参数，输出保存成功；不是GPU扩展实验 |

首次批量37条命令全部退出0，另跑两rankDDP退出0；最终脚本纳入DDP统一复验，38条命令全部退出0。所有输出、完整日志、工具、截图留项目外私有目录，不把机器路径和计时复制到公开页面。

## 静态站与外链

- Python-Markdown 3.8.2；5项构建单测通过（相对路径重写、代码文本不改写、白名单、敏感内容拦截、中文slug）。
- 最终实际产物：131个显式白名单源文件，114个HTML页面（含代码/Markdown阅读器），238个总文件；1010条本地资源/锚点及32条动态题目目标通过。连续两次干净构建的全部输出摘要完全一致。
- 逐文件摘要验证、无额外资产、中文lang与viewport、HTML标签配对、CSS资源、无域根绝对路径通过；ZIP/权重/依赖/私有文件未进入制品。
- 抽取产物61个去重外部URL进行HEAD：60个HTTP200；PyTorch官方下载入口返回403（访问策略受限，不能标为已验证可达或武断认定断链）。24章原讲义URL均返回200。外链状态只代表本轮请求，不保证长期可用性。

## 真实浏览器验收与修复

Playwright 1.56.1 驱动真实 Chromium 156.0.8078.149（无头），不是仅用DOM替身。浏览器、共享库与中文字体在项目外私有工具目录解包；没有系统级安装，也没有把依赖/缓存/字体纳入仓库或制品。Playwright原厂浏览器CDN下载缓慢后已主动取消，改用Debian镜像Chromium，不将取消的下载算作成功安装。

最终 **138项断言通过**：1440×1000桌面与390×844手机视口完整交互；额外320/768/1024宽度巡检每轮10个页面；file://源码离线题库与搜索。覆盖搜索/多筛选、URL恢复、空结果、`/`与Escape、首Tab跳转链接、标记后焦点、本地持久化、笔记文本转义、评分、二次确认重置、其他应用storage不受影响、无效题号、存储拒绝/损坏、关闭JS的静态入口、四方向控件重算、Markdown/代码阅读器和ZIP的404。

真实失败并已修复：①foundations窄屏横向目录把grid的min-content宽度撑到743px，改为minmax(0,1fr)并限定子元素最小宽度、目录局部滚动；②systems推理页长数值段落撑宽到473px，增加正文长词折行。未用隐藏整个页面横向溢出来掩盖问题；代码/矩阵仍可局部滚动。最终页面无水平整页溢出，主测试无页面JS错误和意外资源缺失。

已实际读取检查桌面/手机首屏与长页截图，确认导航、筛选、练习卡、代码示意及复盘呈现。截图文件名在机器摘要列出，私有完整证据目录由本地交付报告提供，不含在发布白名单。手机是Chromium视口而非实体手机，未测Safari/Firefox、屏幕阅读器和全部输入法，不作全面无障碍合规声明。

## 未运行或不作证明

- 未安装transformers/peft/accelerate，未运行需真实模型下载的HF LoRA；没有把缺依赖标成通过。
- 未跑CUDA FSDP/NCCL/TP集合通信、torch.compile性能、CUDA/Triton、真实LLM RL、多GPU扩展与生产服务压测；CPU DDP不覆盖这些路径。
- 源码语法、CPU/JS对拍不等价于真实设备浏览器、辅助技术或生产验证；浏览器验收单独记录。

## 证据边界

所有微型训练与CPU对拍只检查可运行性和数值契约，不证明模型收敛或真实业务能力。解析状态/带宽模型、合成时间戳、虚拟ms不当作硬件性能。公开7题没有统计泛化意义。本任务不占用GPU、不下载模型、不运行需要权限的真实工具。
