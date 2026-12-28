# 验证记录与整合约定

## 环境与实跑命令

本工作区使用 Python 3.12.4、PyTorch 2.9.1、Node v24.24.0。所有 tensor 都由 CPU 创建，不访问 CUDA、不下载权重、不启动训练任务。固定 seed=7、double 数值检查、单线程。无第三方 JS 包。

```bash
python -m unittest discover -s interview/post-training -p 'test_*.py' -v
python interview/post-training/examples.py
node interview/post-training/test_demo.js
git diff --check
```

结果：Python 12 项测试通过；Node 数值与 DOM 接线烟测通过；默认样例输出与 README/网页一致；Git 空白检查通过。

## 验证覆盖

* SFT：因果 shift、变长计数、有效标签越界、空监督拒绝、padding 不变性、精确梯度，以及全 logits 的 `torch.autograd.gradcheck`。
* DPO：稳定 softplus、非初始 margin 的解析梯度、reference detach、共同平移不变性、序列和/均值的偏好反转、double 有限差分。
* GRPO：题内总体标准差、同奖励、G=1、reward detach、仅中心化变体、正负优势四个裁剪方向、old/reference/advantage detach、两种长度归一化、padding 极值、空 mask、非法 reduction、有效指数溢出、sampled k3 非负及梯度、double 有限差分。
* 诊断：平台 PG 梯度为零、移回 ratio=1 恢复 PG、同奖励无 PG 但 KL 可更新、代理 reward 升而合成 OOD 真值下降。
* 网页：无网络请求/服务依赖；JS 和 Python 默认例的 loss、梯度、clip fraction、sampled k3 自动跨语言对拍；HTML ID 唯一、本页锚点和本地资源存在、无站点根路径资源；Node 依据实际 HTML ID 模拟 DOM，触发输入、空值错误、同奖励/恢复按钮和答题反馈。

**诚实边界：** 环境无 Playwright，未做真实浏览器截图、移动设备渲染或无障碍辅助技术实测；Node DOM 接线烟测不等于浏览器端到端测试。页面使用响应式单/双列、viewport、原生 label/fieldset、键盘焦点和 aria-live，整合者可在真实浏览器进一步目测窄屏布局。未测 CUDA、混合精度、DDP、完整 tokenizer/attention/rollout，也未验证外部论文 URL 的持续可用性；它们是可人工核查的一手来源，不作为测试前置条件。

## 给整合者

只新增 `interview/post-training/`，不修改原库或根 README，保留 ZIP；本地 `.gitignore` 排除 Python 缓存。原库只在私有临时目录解压阅读，不要求整合该临时目录。

唯一预期待整合链接是 `../index.html`，由总导航提供。README 中 `../../llm_lab/...` 与 `../../chapters/...` 为原归档真实资源的复用指路，原库恢复后生效，独立本目录运行不依赖这些路径。可直接链接 `interview/post-training/index.html`；所有静态资源相对 URL，支持 GitHub Pages `/coding-practice/` 子路径。不需要构建步骤或外部字体。

本材料聚焦可验证的目标函数与诊断，不宣称完整复现 PPO/GRPO 框架或任何模型能力结果。后续可在原库的 TinyLM / 一 token bandit 上接入真实 rollout，但请保留 old/reference、归一化和 KL 变体声明。
