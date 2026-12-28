# 整合验收记录

## 基线与范围

本轮独立分支为 `daiwk/lab-codebook`。重新 fetch 后确认 `origin/main=b6990c7`，保留已合并的源码高亮修复和 ZIP 删除；没有移动 main、修改用户已有检出、push、部署或更改仓库设置。七个来源分支以 no-ff merge 实际合入：

| 分支 | 经协调者交接并实际核对的提交 |
|---|---|
| daiwk/lab-foundations | `1fad517909a527e44070fafd0fb0b6871f556a79` |
| daiwk/lab-alignment | `ed60723c863ee21f2dc1fec0ef49ebf9e74cdabe` |
| daiwk/lab-agents | `5327e4861559c3909f690104dd89d80540bb9c36` |
| daiwk/lab-training | `1628f7b955d89effecad365698c4fd2479a819f0` |
| daiwk/lab-serving | `5bb6c98e9c925795dc178fafe3c2530322f3c3a5` |
| daiwk/lab-models | `7295bccfb9be923cd2ca5ae0e170a5ce6cc36ff8` |
| daiwk/lab-directory | `db01c17094cb34a1b4653595d0739452d530dd78` |

知识来源是公开 collections master `b58da553d69289b293397d508300c2f636d96c68` 的独立干净副本。核对 151 篇常规专题、24 篇深入讲义；四个重定向旧地址不另计文章。逐篇分类为 144 独立入口、29 共用实现记录、2 纯阅读；173 非空文章 argv、159 不同 argv、165 不同文件/符号。这些统计不是独立算法或论文系统数量。逐篇范围与未实现部分见 [COVERAGE](COVERAGE.md)，社招题见[按命题映射](SOCIAL_INTERVIEW.md)。

## 干净 CPU 环境

从本地整合分支做不带工作区产物的 `git clone --no-hardlinks --branch daiwk/lab-codebook`，在仓库以外新建 venv，未使用系统 torch。实际环境：Linux x86_64、Intel Xeon Platinum 8336C、128 个逻辑 CPU；Python 3.12.4、PyTorch 2.5.1+cpu、Markdown 3.8.2、Pygments 2.19.2、Node 24.24.0。设置 `CUDA_VISIBLE_DEVICES=''`、OMP/MKL 线程 1；双进程例子实际使用 Gloo。本轮不创建 CUDA context，不从旧机器历史文档推断 GPU 型号或性能。

固定版本安装命令从官方索引转向 download-r2 后长时间无进展，因此中止该下载，使用运行指南中同一个官方 cp312 Linux CPU wheel 的主域名地址完成安装；没有换成已有系统 PyTorch 2.9.1 来冒充复验。最小 venv 没有 numpy，torch 的桥接初始化警告原样保留；这些例子没有调用 NumPy 桥接。

## 实际执行

`python scripts/verify_all.py --legacy --group-verifiers` 最终 **197/197 编排项退出 0**：

- 173 条文章 argv 全部逐条执行，共用命令不去重；两篇阅读不执行、不冒充通过。
- 七道社招手写题全部执行，新增测试 4 项通过，包括对保序分批的穷举最优性核对、SQL 重复订单/成熟窗口/分流冲突。
- 六组单测分别为 foundations 21、alignment 51、agents 35、training 32、serving 60、models 29，共 228 项；训练组包含真正的双进程 Gloo 集合通信与环。
- 六组 README 验证器重新运行，另跑累积梯度与真实 CPU Python wall-clock 示例；嵌套重复运行不是新增实现。
- 旧实现 35 条维护中的文档命令通过，核对注意力 JSON 与测试数量契约；扩展回归 38 条通过，含 llm_lab 训练/保存/加载/greedy 对拍、五种两步后训练、85 项旧 Python 测试、Node 6 项基座测试、后训练/Agent DOM 接线、systems 332 项 JS 数值断言。

首次编排使用不带 `-t .` 的 discover，使五组相对 import 失败；已补包声明、统一顶层目录并完整重跑，不将首次失败隐藏成通过。首次浏览器目录检查误连机器上已占用的 8000 旧预览，JSON 请求返回 HTML；没有关闭或覆盖旧服务，而把本次原始制品预览改到 8010 后完整重跑。

完整 CPU 运行的代码提交为 `564f8a6`。后续三份旧数值模块只增加中文注释/契约说明，已用去除 docstring 的 AST 对比确认可执行计算相同；最终版本再跑静态、页面和旧模块增量回归。没有把文档编辑当成新的数值实验。

### 四条重点路径的输出

| 入口命令（仓库根运行） | 本轮实际输出要点 |
|---|---|
| `python scripts/topics.py run causal-attention` | 输出 `[2.0,3.0,4.666666666666666]`；改变未来 value 不影响前两项 |
| `python scripts/topics.py run dpo` | loss `.6931471805599453 → .3677247801253175`，chosen 概率 `.4 → .3`，reference 无梯度 |
| `python scripts/topics.py run agent-retries` | attempts=2、effects=1、stock=2；换参报 idempotency_conflict；11 ms 是虚拟账本，不是网络实测 |
| `python scripts/topics.py run serving-paged-attention` | COW 隔离=true、释放前 3 页、释放后空闲 5 页；本例是整数 payload 页管理，不伪称 GPU attention 内核；旧 inference 回归另验分页 attention 与 dense |

真实 CPU Python 小输入计时另得 cached `.212737 ms`、full-prefix `.744319 ms`（五次中位数）；仅记录本轮测量，不是可复现的性能断言，不外推 GPU 提速。

## 页面、源码与两站导航

- 严格目录检查、逐篇表与社招映射新鲜度、旧目录新鲜度、24 个旧章节兼容书签通过；旧章节重复作业模板退为知识主站和单一代码入口，个人笔记保留逻辑有回归。
- 构建与来源/路径/安全单测分别 13、12 项；站点检查覆盖所有本地链接/锚点、175 个稳定专题入口、32 条旧交互记录、源码原文往返、AST 关键行及资产摘要。最终构建的精确页面/链接数量见命令输出和私有交付记录，不固定成宣传数字。
- Chromium 156 / Playwright 1.56.1：代码目录 **3243** 项断言、源码/Markdown **105** 项、双站 **127** 项通过。包含桌面、390/320 手机宽度、搜索组合与恢复、复制/下载、高亮、关键行、禁剪贴板回退、无 JS、旧交互和复盘存储；手机为浏览器视口，不是实体设备。
- 双站检查覆盖注意力、DPO、工具重试、分页 KV 与两篇深入讲义，完成原文 → 稳定 topic → 运行命令/预期 → 源码关键行 → 返回原文。检查阻止对公开新 Pages 路径的请求，避免误跳到尚未部署页面。
- collections 改动只在独立副本的 `learning/`，通过两个已有共享 loader 和本地路径快照接入；不逐篇手改 173 篇、不 fetch 代码站、不形成构建依赖。25 个社招锚点按命题关联；两篇阅读不挂假运行链接。独立分支/补丁与预览位置交付给协调者，没有对外推送。

## 作者从克隆开始的首要路径

本分支尚未推送，因此不能声称 `git clone` 公开 main 就会获得新目录。审阅者应使用交付的本地分支或 bundle；下面的 `REVIEW_REPO` 是审阅者选择的本地来源，不是远程命令或仓库自动下载器：

```bash
git clone --branch daiwk/lab-codebook "$REVIEW_REPO" coding-practice-review
cd coding-practice-review
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python scripts/topics.py show causal-attention
python scripts/topics.py run causal-attention
```

应找到 `examples/foundations/attention.py` 的 `causal_demo` 与原文链接，并得到上表中的三个数。网页在专题页复制同一命令，源码链接直接定位该函数，原文回链回到知识主站的因果注意力文章。不要将社招题的另一组输入 `[2,4,9]` 的输出 `[2,3,5]` 与这个机制实验混淆。

## 没有声称完成的内容

没有实跑 CUDA/Triton/FlashAttention GPU 内核、NCCL/RDMA、多卡 GPU 扩展、HF 真实模型微调、完整 RL trainer 或生产压测；归档 README / 历史操作手册里的 auto 安装、HF、NCCL、多卡与长期训练配方未按原样逐条运行，只在维护中的 CPU 命令契约内做语法、help 或小规模等价路径。这不是“全部历史文档的每条硬件命令均已执行”。Windows、Safari、Firefox、实体手机与屏幕阅读器完整合规也未验证。

原站新增链接依赖已有 JS；若维护者允许改根生成器，建议将同一快照改为构建期静态锚点。十八道非手写社招题只实现明确列出的可运行机制子集，尤其 SRM/样本量/序贯检验、真实冷启动排序、业务因果收益、OCR 与线上 SLO 尚未由本项目完整实现。两站均须由维护者独立审阅、决定是否合入及发布，本轮不代为执行。
