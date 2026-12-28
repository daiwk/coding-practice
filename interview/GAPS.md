# 覆盖证据、差距与优先级

[工作台](index.html) · [一周计划](PLAN.md) · [整合验证](VALIDATION.md)

## 原产出与增量

原库不是空壳：`llm_lab/`有RoPE/GQA小模型、训练/缓存生成、SFT/DPO/单token PPO/GRPO、TF-IDF/RAG证据、DDP/FSDP与NCCL/TP练习；`chapters/`24章主要是链接、命令、扩展作业和笔记模板。整合保留全部，新增工作台统一收录，不把空笔记栏目包装成完整答案。

| 岗位能力 | 可核对的现有证据 | 差距与优先级 | 下一个可验收交付物 |
|---|---|---|---|
| 基座正确性 | [F1实现](foundations/attention_lab.py)、[F2实现](foundations/packing_lab.py)，24项数值方法+3项入口测试 | P0：数据划分/去重、真实优化稳定性，未做大规模预训练 | 3模型×3token预算，固定验证文档、真实loss曲线与拟合残差 |
| 后训练目标 | [losses.py](post-training/losses.py)的shift、DPO、变长GRPO和梯度；10项数值+2项站点测试，共12项 | P0：多token模型采样、verifier与rollout/actor管线未实现 | 真实checkpoint的SFT基线+独立验证，再接版本绑定的rollout；固定预算比较 |
| Agent可靠性 | [runtime.py](agents/runtime.py)、[evaluate.py](agents/evaluate.py)，23项测试、7任务×5消融 | P0：内存账本不是生产事务；规则策略不等于LLM Agent；公开小题集不能检验泛化 | 持久intent、数据库唯一键、并发超时注入；隔离来源/时间测试集 |
| 训练并行 | [S3](systems/training/README.md)，15项systems测试中6项训练方法；45组GPipe对拍 | P1：成本模型不是多卡实测，缺拓扑/通信重叠/恢复评估 | 固定global batch做1/2/4卡强扩展，记录最慢rank、通信和峰值显存 |
| 推理与内核 | [S4](systems/inference/README.md)，9项推理方法；在线softmax、180次dense对拍 | P0（NVIDIA类岗）：无CUDA/Triton kernel、Nsight、真实连续批处理或量化误差证据 | 一个GPU kernel的输出/梯度误差、warmup/同步计时与profile；服务负载/SLO固定 |
| 研究判断 | 原库diagnostics、代理奖励/OOD反例、独立裁判与资源口径 | P1：小样本无统计效力，不能声称公司/硬件效果 | 预注册指标、固定样本、配对区间、负结果与停止条件 |

P0指目标岗位起步最容易产生误解且应先补的差距；不是所有方向都要同时完成。P1是专项进阶，P2才是更广的论文谱系与更多框架。先保正确性与测量口径，再追求吞吐。

## 本次集成实际修复

- foundations的恢复两提交已是整合基线；post/Agent/systems各已验证提交以merge保留溯源，不从别的工作区复制未提交文件。
- 补上各方向返回链接所需的 `interview/index.html`，所有32题从统一题库进入代码/讲义/实验/追问/复盘。
- 原始Markdown在Pages上不再仅下载：构建渲染讲义与代码阅读页，重写内部链接并检查锚点；原始代码保留可下载。
- 原ZIP、机器历史、私有审阅、模型缓存和依赖不在显式发布清单内。原文件保留本地，不为上线把整个仓库打包。
- 各方向旧报告中的“未浏览器验收”是原提交时事实；最新桌面/手机验收以整合记录为准，不篡改历史结果。

## 参考站点：只读结构借鉴

实际用gh核对：

- [auto-research](https://github.com/daiwk/auto-research)：`mkdocs.yml`按研究域/主题/证据组织；`.github/workflows/docs.yml`进行严格构建、上传`site`再用Pages Actions部署。参考快照 `375ca9148ec024ff585aadad0e2289167d2bccbc`；[线上首页](https://daiwk.github.io/auto-research/)返回200，可见专题/学习卡片导航。
- [mock-interview](https://github.com/daiwk/mock-interview)：main根目录`index.html`、`site.js`、`style.css`与`data/*.js`，Pages API确认legacy main `/`；不是Actions构建站。参考快照 `4fe73b176a48766c07abac0b14a93d6d2418ad8a`；[线上首页](https://daiwk.github.io/mock-interview/)返回200，入口为学习计划/专题/模拟/岗位，搜索和进度在本机。

本库没有既有前端构建栈，故选择轻量静态HTML/JS + Python-Markdown构建：保留离线交互，不引入整套MkDocs主题或复制参考站资产。参考的是信息架构、构建/发布分离，不是其内容授权。
