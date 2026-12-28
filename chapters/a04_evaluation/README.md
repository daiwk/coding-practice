# A4 评测与在线实验

[在线讲义](https://daiwk.github.io/collections/learning/llm-interview/algorithm/05-evaluation/deep-dives/evaluation-online-experiments.html) · [学习路线](../../docs/roadmap.md)

从项目根目录激活 `.venv` 后执行。P4 需要先完成 SFT，B7 需要先完成单卡 smoke；其他教学入口可独立运行。所有扩展作业均需自行实现。

```bash
python -m llm_lab.diagnostics --task evaluation
```

本章实验与验收：推导pass@k与Wilson区间；按同题paired bootstrap比较两模型；实际A/B需随机分流与护栏指标。

## 学习记录

- 核心公式及每个张量的形状：
- 运行配置、seed、数据划分和结果文件：
- 只改变一个变量的对照结果：
- 失败案例与证据支持的解释：
- 讲义自测题及自己的解答：
