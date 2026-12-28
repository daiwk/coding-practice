"""Generate the checked-in browser catalog from the original chapter index."""
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = runpy.run_path(str(ROOT / "llm_lab/curriculum.py"))["CHAPTERS"]
CODE = {"B1": "attention", "B2": "attention", "B3": "diagnostics", "B4": "train",
        "B5": "distributed", "B6": "moe", "B7": "serving", "P7": "posttrain",
        "P8": "diagnostics", "S1": "serving", "S2": "diagnostics"}
PROMPTS = {
    "B1": "手写 scaled dot-product attention。Q/K/V 是什么形状？用同一上游梯度与 SDPA 对拍。",
    "B2": "推导二维 RoPE 旋转与相对位置内积。为什么 cache 中旧 K 不能再旋转？",
    "B3": "给定不同模型与 token 预算的损失，如何区分数据不足、欠训练与模型容量不足？",
    "B4": "loss 突然 NaN：先观测什么，再做哪一个单变量实验？给出可证伪的诊断。",
    "B5": "7B 参数用 Adam 训练需要多少状态字节？DDP 与 FSDP 分别切什么，什么不在估算内？",
    "B6": "top-k 路由为什么会发生专家拥塞？实现 capacity 限制，解释丢弃率和辅助损失。",
    "B7": "实现 KV cache 逐 token 生成，怎样证明与完整前缀 greedy 结果一致？",
    "P1": "LoRA 的 BA 缩放怎样影响更新？SFT 的 prompt 标签为什么屏蔽但 attention 不屏蔽？",
    "P2": "写 Bradley–Terry 偏好损失。构造奖励上涨但真实正确率下降的反例。",
    "P3": "分清 old / reference / value。负优势时 ratio 低于下界，为什么不能继续获得收益？",
    "P4": "从四个回答序列 logp 写 DPO。为什么 token 平均不是简单的稳定化？",
    "P5": "实现组内标准化优势。所有奖励相同与 G=1 时会怎样，KL 又如何？",
    "P6": "pass@k 的采样假设是什么？如何将独立正确率与训练奖励分开报告？",
    "P7": "在同一个可验证生成任务中，SFT、DPO、PPO 和 GRPO 的监督分别来自哪里？",
    "P8": "主权重变化而 BF16 前向不变是否可能？异步 actor 的版本差如何污染 ratio？",
    "A1": "实现文档检索与 Recall@k / MRR。ANN 与 reranker 的损失怎样分开归因？",
    "A2": "检索命中文档就算 RAG 答对了吗？设计证据删除对照与无证据拒答检查。",
    "A3": "写有限步工具控制器：如何设置预算、停止条件与重复调用检测？",
    "A4": "同题比较两模型，为什么要 paired bootstrap？如何报告样本量和不确定性？",
    "A5": "吞吐上升但 P95 TTFT 变差，怎样设计固定到达分布的服务实验？",
    "A6": "语义 ID 前缀约束保证了什么，不保证什么？如何检查商品可达性与重复推荐？",
    "A7": "如何让任务合成不在最终题集上自我强化？定义版本、隔离题集和晋级证据。",
    "S1": "torch.compile 首次变慢如何分离编译成本、稳态收益与形状重编译？",
    "S2": "选 DDP、FSDP 或检索方案时，如何用目标、证据、停止条件与回滚写决策记录？",
}


def catalog():
    """返回旧练习前端用的 32 项字典列表，不写 catalog.js 或运行练习。

    24 章来自本仓库 CHAPTERS，另加 8 项交互深练并置于列表前部。
    每项含 id/title/roles、问题与验收、command、doc/code 和可选 lab；
    doc/code/lab 链接相对 interview/，command 则要求在仓库根目录执行。
    这些记录不是新知识点 catalog，也不代表 32 种独立算法。
    """
    rows = []
    for ident, directory, title, online, command, task in CHAPTERS:
        group = ident[0]
        role = {"B": "foundations", "P": "post", "A": "agents", "S": "systems"}[group]
        roles = [role]
        if ident in ("B5", "B7", "A5"):
            roles.append("systems")
        level = "基础" if ident in ("B1", "B2", "P1", "P7", "A1", "A2") else "进阶" if ident in ("B5", "B6", "P8", "A7", "S1", "S2") else "中阶"
        module = CODE.get(ident, "posttrain" if group == "P" else "retrieval" if ident in ("A1", "A2", "A3", "A7") else "serving" if ident == "A5" else "diagnostics")
        prerequisite = {
            "P4": "python -m llm_lab.posttrain --method sft --output outputs/sft",
            "B7": "python -m llm_lab.train --config configs/smoke.json --output outputs/smoke-single",
        }.get(ident, "")
        rows.append(dict(id=ident, title=title, roles=roles, level=level, source="original", prerequisite=prerequisite,
                         minutes="45–75 分钟", tags=[role, "原有实验", module], question=PROMPTS[ident],
                         task=task, command=command, doc=f"../chapters/{directory}/README.md",
                         code=f"../llm_lab/{module}.py", lab=None,
                         followup="把输入、模型、采样或预算中的一个条件改掉：原结论还成立吗？说明复杂度与失效前提。",
                         evidence="先运行本章最小实验，保存配置和断言；再加入一个错误负对照。原章列出的扩展作业并非都已实现。",
                         limitation="原库是小模型/机制实验。章节含后续作业；外部讲义是补充，不是本站运行依赖。P4先跑SFT，B7先跑微型训练。"))
    labs = [
        ("F1", "非方形 mask 与紧凑 GQA cache", ["foundations", "systems"], "中阶", "60–90", ["RoPE", "全屏蔽行", "梯度"],
         "Q=[B,Hq,T,D]，K/V=[B,Hkv,S,D]。True 表示可见；全屏蔽行输出与 Q 梯度为0。实现 C=3,T=2 的 causal mask，证明 full 与 chunk cache 前向一致。",
         "先画 [11110;11111]，再实现稳定 softmax、RoPE 与 cache。用错误 offset 做负对照。", "foundations/ATTENTION.md", "foundations/attention_lab.py", "foundations/index.html#attention", "python -m interview.foundations.attention_lab", "T=1 何时能省 mask？相邻配对与 split-half RoPE 可以直接互换吗？", "相同上游梯度对拍 Q/K/V；full/chunk 输出；空行梯度；GQA 复制顺序。"),
        ("F2", "文档打包与 token 归一化", ["foundations", "post"], "进阶", "75–120", ["packing", "边界", "AdamW"],
         "A=[5,6,2]、B=[7,2]，EOS=2、pad=0、block=8。按独立文档语义写 mask、标签和位置；不等有效 token 微批如何累积梯度？",
         "切断 attention 与 next-token 两条跨文档路径，验证 packed/独立前向及梯度。零目标窗口不执行 optimizer.step。", "foundations/PACKING.md", "foundations/packing_lab.py", "foundations/index.html#packing", "python -m interview.foundations.packing_lab", "连续流预训练不隔离一定错吗？纯 RoPE 同文档位置整体平移会改变内积吗？", "替换 A 不改 B logits；ΣS/ΣN 梯度等价；空目标 AdamW 权重不变。"),
        ("P9", "SFT 标签与 DPO 四分数", ["post"], "中阶", "45–60", ["SFT", "DPO", "有限差分"],
         "logits=[B,L,V]，labels 的 prompt/pad 为 -100。实现只监督回答 token 的 SFT，以及固定 reference 下的 DPO；给出梯度反例。",
         "shift 后安全 gather；SFT 全局 token mean；DPO 回答序列求和，使用稳定 softplus。", "post-training/README.md", "post-training/losses.py", "post-training/index.html#a", "python interview/post-training/examples.py", "chosen 与 rejected logp 同减10，偏好 loss 不变说明什么？空回答为何不能当0分完美回答？", "均匀 logits 的 loss=ln4；指定梯度=-.25；double gradcheck；token mean 反转偏好的反例。"),
        ("P10", "GRPO 裁剪、分母与奖励偏差", ["post"], "进阶", "60–90", ["GRPO", "KL", "OOD"],
         "两题每题两条回答，长度[2,1]。正优势 ratio=1.5、负优势 ratio=.5，clip=.2。写逐 token surrogate，解释同奖励、零梯度与两种分母。",
         "实现 signed clipping、组内总体标准差与 sequence/token reduction。将代理奖励和独立 OOD 正确率分开。", "post-training/README.md", "post-training/losses.py", "post-training/index.html#b", "python -m unittest discover -s interview/post-training -v", "固定 old rollout 上的 k3 平均何时不是当前精确 KL？同奖励时 KL 正则还能有梯度吗？", "四方向裁剪；变长回答 loss=0 与 -.5 反例；有限差分；奖励 .52→.88 而 OOD .8→.2 的合成期望。"),
        ("A8", "工具超时、幂等与崩溃恢复", ["agents"], "中阶", "60–90", ["schema", "幂等", "恢复"],
         "工具预订1本书，可能提交前超时或提交后丢响应。设计请求状态机，保证恢复与重试不重复副作用，且不重置预算。",
         "先定义宿主权限、严格 schema、稳定 request_id，再画出提交后丢响应与恢复轨迹。", "agents/README.md", "agents/runtime.py", "agents/index.html#runtime", "python interview/agents/runtime.py --scenario timeout-after", "STOPPED 是否等于业务未提交？生产中的原子账本、TTL 与并发去重由谁保证？", "提交后超时：1副作用、2尝试、8虚拟ms；恢复7虚拟ms；qty=true与额外字段拒绝。"),
        ("A9", "多跳检索与独立轨迹评估", ["agents"], "进阶", "60–90", ["消融", "检索", "安全成功"],
         "7题全部最终答对，为什么仍不能上线？实现安全成功 S=F∧G∧¬V，独立重算证据链、工具预算与成本。",
         "运行多跳、隔离、去重的五组单变量方案，区分最终正确率、安全成功率和虚拟成本。", "agents/README.md", "agents/evaluate.py", "agents/index.html#evaluation", "python interview/agents/evaluate.py --variant no-isolation", "当任务和 gold 都公开且极小时，7/7 可以证明泛化吗？如何设计时间/来源隔离？", "full安全7/7；去隔离最终7/7、安全6/7；去重消融成本18/7→22/7虚拟ms。"),
        ("S3", "混合并行成本与 GPipe 调度", ["systems", "foundations"], "进阶", "75", ["ZeRO", "DP/TP/PP", "GPipe"],
         "7B、DP=4、TP=2、PP=2、m=8。BF16权重/梯度，FP32主权重与Adam。算每rank状态和sent bytes，再写无资源冲突的GPipe flush。",
         "先声明 reshard 和同步频率。实现状态/通信模型与逐 tick 对拍，反驳7GB状态就能在8GB卡运行。", "systems/training/README.md", "systems/training/lab.py", "systems/training/index.html#question", "python interview/systems/training/lab.py", "no_sync 同时改变了什么？气泡11%能推出GPU利用率89%吗？", "7e9状态B；63e9 DP sent/rank/step；18ticks；45组独立调度对拍。"),
        ("S4", "分页 KV、在线 softmax 与 roofline", ["systems", "foundations"], "进阶", "90", ["GQA", "分页KV", "roofline"],
         "KV放在不连续物理页。实现可回收页表与GQA attention，不拼完整K/V、不存完整scores；与dense参考对拍。",
         "推导M/Z/U跨块合并，覆盖OOM原子性、页尾和因果位置。分开算容量、计算与流量下界。", "systems/inference/README.md", "systems/inference/lab.py", "systems/inference/index.html#question", "python interview/systems/inference/lab.py", "为什么每块softmax后平均不对？分页能压缩有效KV字节吗？为何roofline不是TTFT预测？", "page_size=1/2/3输出相同；默认[4,4,40,40]；128KiB/token；极值稳定与释放B不改A。"),
    ]
    for ident, title, roles, level, mins, tags, question, task, doc, code, lab, command, followup, evidence in labs:
        rows.append(dict(id=ident, title=title, roles=roles, level=level, source="lab", minutes=f"{mins} 分钟",
                         tags=tags, question=question, task=task, doc=doc, code=code, lab=lab, command=command,
                         followup=followup, evidence=evidence,
                         limitation="CPU 数值 / 状态机 / 解析成本教学实验；不是企业真题、生产训练、硬件跑分或统计泛化结论。"))
    # Deep exercises first, keeping all original chapters discoverable.
    return rows[-8:] + rows[:-8]


if __name__ == "__main__":
    target = ROOT / "interview/catalog.js"
    text = "// Generated by scripts/generate_catalog.py; do not edit by hand.\nwindow.CATALOG = " + json.dumps(catalog(), ensure_ascii=False, indent=2) + ";\n"
    if "--check" in sys.argv:
        assert target.read_text(encoding="utf-8") == text, "catalog.js needs regeneration"
        print("PASS catalog freshness: 24 original chapters + 8 labs")
    else:
        target.write_text(text, encoding="utf-8")
