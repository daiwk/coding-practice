# 一周起步与后续进阶

[工作台](index.html) · [差距与优先级](GAPS.md) · [评分表](RUBRIC.md)

每天建议90–120分钟，是学习预算而非承诺完成时间。没有Python/矩阵乘法基础，先用2–3天补先修；不要压缩成一周背题。固定seed，产出自己可复放的反例，每天复盘最弱一维。

| 天 | 任务与入口 | 当天必须留下的证据 |
|---|---|---|
| D1 共同底座 | B1/B2 → [F1](practice.html?id=F1)，画形状，手写mask与稳定softmax | C=3,T=2 可见数[4,5]；错误offset负对照；full/chunk与梯度对拍命令 |
| D2 目标与数据 | [F2](practice.html?id=F2)，不等token微批归一化 | 替换A不改B；EOS不跨文档监督；ΣS/ΣN梯度等价；零目标跳步 |
| D3 后训练 | P7/P1/P4 → [P9](practice.html?id=P9) | 首回答token的shift；ln4、-.25梯度；DPO序列和/均值反转反例 |
| D4 强化学习诊断 | P3/P5 → [P10](practice.html?id=P10) | 正负优势四方向；两种分母；KL的采样前提；OOD独立判据 |
| D5 Agent | A1/A3 → [A8](practice.html?id=A8) / [A9](practice.html?id=A9) | 超时/恢复1副作用；7/7最终正确≠安全7/7；一个失败归因与消融表 |
| D6 系统 | B5/B7 → [S3](practice.html?id=S3) / [S4](practice.html?id=S4) | 状态vs峰值、通信频率；在线softmax与dense对拍；下界vs实测 |
| D7 模拟 | 选目标岗位一题，按[60分钟流程](RUBRIC.md)闭卷 | 五维评分+证据路径、90秒复述、最弱点的一周后复测计划 |

## 目标岗位的取舍

- **国内头部基座岗**：D1/D2各拆两次深做；D3/D4掌握目标接口即可。下一周重点是B3/B4的真实数据划分、训练稳定性、预算扫参，不能拿两步微型训练代替Scaling Law。
- **后训练岗**：D3/D4各占两次，D6聚焦不等token DDP分母和异步版本。下一周接真实checkpoint的SFT/LoRA和独立验证，再讨论rollout/reward/actor pipeline。
- **Agent岗**：D5拆成工具恢复与独立评估两天；补A1/A2检索基线。下一周用持久化intent/事务账本并做并发故障注入；再接真实模型与隔离任务集。
- **NVIDIA类训练/推理岗**：D6拆为并行账本、调度、在线算子三次；D3/D4只保留目标语义。下一周先做一个CUDA/Triton kernel的正确性、误差、计时边界，再做Nsight/实际HBM与扩展曲线。

## 2–6周的可验收进阶

1. **第2周：单机真实链路**。原库tiny训练到保存/加载/greedy对拍；选一个固定checkpoint，固定数据与模板的SFT/LoRA。保存版本、配置、有效token与验证NLL，不只截图loss。
2. **第3–4周：岗位专项**。基座做文档级去重划分与3模型×3token预算；后训练做真实多token rollout和独立verifier、拒绝stale版本；Agent做持久化并发幂等/权限隔离；系统做kernel正确性、warmup、同步计时和显存峰值。
3. **第5–6周：系统证据**。有多卡才做DDP/FSDP固定global batch强扩展及恢复；有服务引擎才测固定到达分布的TTFT/ITL P50/95/99与每成功任务成本。报告失败样本、置信区间与回滚线，不把估算填成实测。

每周一次盲测：换输入形状、长度分布、故障位置或预算之一；评分≥8且无零维度才进入下一层。生产边界中的未实现项目不因“读过讲义”自动完成。
