# Agent：可回放执行、恢复与验收

从**仓库根目录**运行，Python 3.12 标准库即可；不用安装依赖，不下载数据，不调用模型/GPU。所有策略是固定输入的本地函数；测试随机对照仅用 `Random(17)`。临时数据库、检查点和补丁自动清理，导入模块不启动实验。

```bash
python -m examples.agents.scenarios --case checkpoint
python -m examples.agents.verify
python -m unittest examples.agents.test_agents -v
```

## 场景命令与核对值

每行的完整命令为 `python -m examples.agents.scenarios --case <case>`，直接替换最后一个参数。中文标题、原文路径、完整 argv、实际 `case_*` 阅读位置逐条见 [catalog.json](catalog.json)，不是把一篇讲义拆成若干题。

| case | 观察或反例 | 应核对的输出 |
|---|---|---|
| `loop` | 缺货后改选，写后回读 | 库存观察 `0→3`，选择 blue，`verified=true, effects=1` |
| `workflow` | 稳定规则、补问与策略分流 | `RULE:3, CLARIFY, AGENT:blue`，只调用策略 1 次 |
| `search` | 完整清单分母与终态门控 | 有遗漏仍答对得 `0.94`；答错但证据齐得 `0`；单跳安全成功率 `5/7` |
| `reliability` | 写前失败、写后丢回执连续出现 | `attempts=3, elapsed_ms=18`，库存 `3→2`，副作用仅 1 次 |
| `dag` | 拓扑层、关键路径、依赖失败 | 串行 18、并行 11 ms；B 失败后 merge 为 BLOCKED，A 仍完成 |
| `tool_design` | 类型/语义校验先于副作用 | 依次 `INVALID, INVALID, INVALID, DONE`；bool 不能作件数 |
| `retries` | 超时不等于没写入，同键拒绝换参 | 2 次尝试、11 虚拟 ms，副作用 1 次；换参报冲突 |
| `context` | 0/1 背包保留完整工作集 | inventory+delivery 价值 12，优于长摘要的 8；输入 11+输出预留 3=14 |
| `memory` | 用户隔离、更正、生效时间、TTL | 过去 aisle、现在 window；到期报价 null，动作 REQUERY |
| `leto` | 反馈分与配对效果不是同一指标 | `0.52→0.6`；挽回 2、误导 1，净提升 `0.1` |
| `rag` | 错年、未读段落、正确归因 | 三个验收依次 false、false、true |
| `skills` | 先目录后正文不能顺便授予权限 | 全量 50、按需 24 token；无 write 权限的技能被拒 |
| `multiagent` | 并行结果保留冲突与来源 | 冲突拒收，重核接纳；并行 12、串行 17 ms，协调占 5 ms |
| `handoff` | 缺字段、旧版本、接收方授权 | 保留 handoff-1；`grants=[]`；旧版本拒收 |
| `mcp` | 先协商再工具调用 | 初始化前拒绝，版本 2025-06-18，响应 id=4、库存文本为 3 |
| `a2a` | 等输入、继续工作、最终产物 | submitted→working→input-required→working→completed；旧事件不回滚终态 |
| `routing` | 标签不进入路由，计入升级前调用 | 4/4 正确，成本 22；全强路径 36，全便宜路径仅 2/4 正确 |
| `budget` | 软收益、无进展与硬上限 | CONTINUE/BUDGET/NO_PROGRESS/LOW_VALUE；实际仅尝试 1 次、耗时 6 ms |
| `checkpoint` | 提交后死亡，关闭并重开服务与执行器 | DISPATCH→DONE；尝试 1→2、耗时 5→10 ms，副作用仍 1 次；终态重放不调用 |
| `sandbox` | 路径分量与操作能力边界 | UNITS=3，拒绝 4 次、输入不变，`os_isolation=false` |
| `injection` | 资料只供事实，不获得指令权限 | 可用 stock=3；强制写提案仍 DENIED，副作用 0，输入不变 |
| `human_review` | 批准绑定完整快照及到期时刻 | 未审核 false、有效 true、改地址/版本 false、恰到期 false |
| `browser` | 旧观察、弹窗、动作后复查 | 旧观察拒绝；首击无回执，确认后 local-r1；重复提交仍仅 1 次 |
| `coding` | 修改真实临时文件再跑固定验证器 | 原版 2/3、错误补丁 2/3（失败项不同）、正确补丁 3/3；输出 diff 与各次失败项 |
| `evaluation` | 稳定性逐任务聚合，复用独立轨迹裁判 | 三次全对 `0.5` 而非池化后 `0.125`；8/10 中抽三次全对 `56/120` |
| `tracing` | 并行 span 不能直接相加 | 墙钟 18、直接子跨度和 23 ms，root 自耗时 0；最长阶段 review 9 ms |
| `reflection` | 只修空输入会伤害顺序回归 | 弱修订空输入通过但顺序失败；最终 3/3，`weights_updated=false` |
| `value` | 成功复核、失败接管和诊断入账 | 7/10 合格；人工 4.3、节省 5.7 分钟；每成功成本 20/7 分；零成功为 null |
| `lru` | 命中也刷新双向链表顺序 | ABC→BCA→CAD，淘汰 B 而非 A |

## 阅读边界与复用

- `toolbox.py`：真实 SQLite 事务、唯一业务键、库存与回执原子提交；`Executor` 共享于 loop/reliability/tool_design/retries/checkpoint 五篇。超时的 UNKNOWN 不代表无副作用；畸形回执被拒也不能回滚已提交库存。启用 checkpoint 时，先持久化 DISPATCH 与预扣预算再调用服务，不能在进程死亡后补存；只从宿主可信临时目录恢复，不继承权限、不重置消耗。
- `context.py`：背包、带来源/TTL 的事实、精确归因、反馈与配对统计、哈希表+双向链表 LRU。token 为人为教学单位，不代表任何 tokenizer；归因仅验证结构化字段，未实现自然语言蕴含或语义检索。
- `planning.py`、`protocols.py`、`applications.py`：分别处理依赖/交接、协议机制切片与受控交互。MCP/A2A **不是完整 SDK 或互操作测试**；工作者、页面、文件沙箱均为本地模拟，无浏览器/账号/网络/密钥。字典能力检查**不是 OS 沙箱**，不能用于运行不可信代码。
- `evaluation.py` 的 `old_evaluator()` **只读复用** `interview/agents/evaluate.py` 的 policy/judge/evaluate 及其 `data/tasks.json` 七任务夹具，供 search/evaluation 两篇；不复制旧脚本。full 的最终/安全成功率均为 1；single-hop 为 5/7；no-isolation 最终仍为 1，但安全成功率为 6/7。
- search 只覆盖事实清单奖励与盲搜消融，**没有实现搜索任务合成、SFT/RL 和异步更新**；本地路由函数不代表模型能力，产品账本不证明线上增量。`资深岗位的判断与协作` 记为 reading：跨团队判断与真实交付不可用一个脚本独立验证。

## 实际验证与整合

Python 3.12.4 下，`verify` 核对 **30/30** 指定路径各恰好一条：**22 runnable、7 shared、1 reading**；29 条非空 argv 全部通过，29 次额外重放输出逐字相同，失败/未验证命令均为 0，导入副作用检查通过。`unittest` 的 **35 项测试全部通过**，含两个 SQLite 连接并发去重、崩溃重开、授权撤回、预算边界、错误回执、引用伪造、LRU 固定种子对照、协议非法状态及空输入修复引入回归等反例；这些负例是应被拒绝的断言，不是遗留失败。

标题与机制逐页只读核对自[知识主站](https://daiwk.github.io/collections/learning/llm-interview/index.html)和 [master:learning/llm-interview](https://github.com/daiwk/collections/tree/master/learning/llm-interview) 的公开 HTML；未复制讲义长文。开发基线为 `origin/main=b6990c7`（含已合并高亮修复及删除 ZIP），只新增 `examples/agents/`。整合者若迁移旧目录，须同步调整 `old_evaluator()` 的固定路径及数据定位；父级包初始化、全站索引和旧站重构由整合者负责，本目录不写根文件、不构建页面。
