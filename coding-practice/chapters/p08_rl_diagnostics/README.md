# P8 强化学习训练诊断：更新稀疏、遗忘与异步系统

[在线讲义](https://daiwk.github.io/collections/learning/llm-interview/training/training-systems/deep-dives/rl-systems-and-experiments.html) · [学习路线](../../docs/roadmap.md)

从项目根目录激活 `.venv` 后执行。P4 需要先完成 SFT，B7 需要先完成单卡 smoke；其他教学入口可独立运行。所有扩展作业均需自行实现。

```bash
python -m llm_lab.diagnostics --task updates
```

本章实验与验收：区分FP32主权重变化与BF16前向变化；记录采样/训练模型版本差；异步系统属于后续扩展。

## 学习记录

- 核心公式及每个张量的形状：
- 运行配置、seed、数据划分和结果文件：
- 只改变一个变量的对照结果：
- 失败案例与证据支持的解释：
- 讲义自测题及自己的解答：
