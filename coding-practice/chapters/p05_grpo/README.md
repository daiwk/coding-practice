# P5 GRPO 与推理强化学习

[在线讲义](https://daiwk.github.io/collections/learning/llm-interview/algorithm/04-posttraining/deep-dives/grpo-reasoning-rl.html) · [学习路线](../../docs/roadmap.md)

从项目根目录激活 `.venv` 后执行。P4 需要先完成 SFT，B7 需要先完成单卡 smoke；其他教学入口可独立运行。所有扩展作业均需自行实现。

```bash
python -m llm_lab.posttrain --method grpo --group-size 8 --output outputs/grpo
```

本章实验与验收：比较G=4/8/16与beta；监控零方差组；扩展多token任务后才比较长度归一化、DAPO和GSPO。

## 学习记录

- 核心公式及每个张量的形状：
- 运行配置、seed、数据划分和结果文件：
- 只改变一个变量的对照结果：
- 失败案例与证据支持的解释：
- 讲义自测题及自己的解答：
