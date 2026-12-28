"""P1-P8：TinyLM 的 SFT/LoRA/DPO；一 token 可验证加法环境的 PPO/GRPO。"""
import argparse
import copy
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from .common import device_for, report, seed_all
from .model import TinyLM, add_lora, load_model


def completion_batch(prompts, answers, device):
    """把 B 对字符串编码成右填充的输入和未移位标签，供字节级 TinyLM 使用。

    prompts/answers 是等长、非空的字符串序列；每个 prompt 至少一个 UTF-8
    字节，空 answer 仍监督追加的换行字节 10。这里的 token 是字节，不是汉字：
    例如一个汉字常占 3 个位置。device 是 torch 接受的设备名或设备对象。
    返回 (tokens, targets)，均为该设备上的 long [B,L]，L 是本批最长拼接长度；
    tokens 值域 0..255，targets 仅在回答及换行位置保留字节 ID，其余为 -100。
    如 prompt='Q:'、answer='a'，一行输入为 [81,58,97,10]，标签为
    [-100,-100,97,10]。本函数不 shift，也不构造 attention mask、不写文件。
    """
    if not prompts or len(prompts) != len(answers):
        raise ValueError("prompt/answer 必须非空且一一对应")
    rows, labels = [], []
    for prompt, answer in zip(prompts, answers):
        prefix = list(prompt.encode("utf-8"))
        suffix = list(answer.encode("utf-8")) + [10]
        if not prefix:
            raise ValueError("prompt 至少需要一个 token")
        rows.append(prefix + suffix)
        labels.append([-100] * len(prefix) + suffix)
    # 0是填充输入ID；-100才是交叉熵/手工loss用来忽略标签的标记。
    length = max(map(len, rows))
    tokens = torch.zeros(len(rows), length, dtype=torch.long, device=device)
    targets = torch.full_like(tokens, -100)
    for i, (row, target) in enumerate(zip(rows, labels)):
        tokens[i, :len(row)] = torch.tensor(row, device=device)
        targets[i, :len(target)] = torch.tensor(target, device=device)
    return tokens, targets


def completion_logps(model, prompts, answers, device):
    """训练路径的轻量适配：本模块构造保证至少有终止标签的有效 batch。

    任意外部 logits/labels 的严格校验见 interview/post-training/losses.py；
    不把它 import 回来，避免底层训练库反向依赖教学页面目录。

    model 接受 long [B,L] 字节 ID，返回 (logits, cache)，logits 为浮点
    [B,L,V]、V 至少覆盖字节词表。prompts/answers/device 同 completion_batch。
    返回 (sums, counts)：FP32 [B] 回答条件 logp 之和（nat）及 long [B]
    有效目标数，包含终止换行。只 sums 保留到 model 的梯度；本函数不切换
    train/eval、不主动 detach，评测和 reference 冻结由调用者负责。
    """
    tokens, labels = completion_batch(prompts, answers, device)
    logits, _ = model(tokens)
    # logits[:,i]预测tokens[:,i+1]；输入已拼接，标签仍需向左错开一位。
    labels = labels[:, 1:]
    mask = labels != -100
    # [B,L-1,V] 按词表归一化；索引扩成 [B,L-1,1] 才能逐位置取目标词。
    # logit 的第1位置预测上例的 'a'，不是预测同位置的 ':'；最后位置无后继可评分。
    logps = logits[:, :-1].float().log_softmax(-1).gather(
        -1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    # DPO比较序列logp的和；SFT用返回的有效token数做全batch归一化。
    return (logps * mask).sum(-1), mask.sum(-1)


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """比较同 prompt 下 chosen 相对 rejected 的优势较 reference 增加多少。

    四个浮点 [B] 分别为策略/参考对胜者/败者的回答 logp 总和，单位 nat，
    不能改为 token 均值。beta 是非负缩放，本轻量接口不做形状/数值校验。
    返回 (loss, margin)：可微的 0 维 batch 平均损失，以及已 detach 的 [B]
    beta 缩放偏好差。例如两模型偏好差相等时 margin=0、loss=ln2。
    本函数不自动冻结 reference；训练调用者必须用 no_grad 计算两项参考分数。
    """
    # 优化的是相对 reference 的偏好差，而非 chosen 绝对概率。
    # 本训练调用者在 no_grad 中计算 reference；白板 losses.py 另提供参数校验和 detach。
    margin = beta * ((chosen - rejected) - (ref_chosen - ref_rejected))
    return -F.logsigmoid(margin).mean(), margin.detach()


def group_advantages(rewards, eps=1e-6):
    """按同题的 G 个回答归一化奖励，返回优势 [Q,G] 和总体标准差 [Q]。

    rewards 为浮点 [Q,G]，Q 是问题数，不同题不应拼进同一行；eps>0 与奖励
    同单位，防止常奖励组除零。[1,0] 得到约 [1,-1]，[1,1] 或 G=1 得全零。
    mean/std 的 [Q,1] 只沿组内轴广播。本轻量函数不 detach 或校验输入，
    reinforcement_training 在 no_grad 内调用，不能因此假定任意调用都无梯度。
    """
    # rewards=[问题数,每题采样数]；只能在同一题内部标准化奖励。
    mean = rewards.mean(-1, keepdim=True)
    std = rewards.std(-1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps), std.squeeze(-1)


def clipped_policy_loss(new_logp, old_logp, advantages, clip=0.2):
    """对同批已采样动作算 PPO-Clip，返回两个 0 维张量 (loss, 越界比例)。

    本模块传入同形状浮点 [N]：当前/收集策略的动作 logp（nat）和优势；
    每个动作在这里恰好一个 token。clip 通常在 (0,1)，所有 N 项等权平均，
    没有 padding mask。本函数不 detach old 或优势，调用者负责冻结它们。
    正优势仅上越界进入平台，负优势仅下越界进入平台；所以 detach 的越界
    比例不是零梯度比例。loss 保留当前 logp 梯度，min 前先乘优势，不能换序。
    """
    # old_logp来自冻结的rollout，不是固定reference；每轮更新都使用同一old值。
    ratio = (new_logp - old_logp).exp()
    objective = torch.minimum(ratio * advantages,
                              ratio.clamp(1 - clip, 1 + clip) * advantages)
    return -objective.mean(), ((ratio - 1).abs() > clip).float().mean().detach()


def language_training(a, device):
    """在合成两数相加文本上执行 a.steps 次 SFT、LoRA 或 DPO 参数更新。

    a 是 main 生成的 Namespace：使用 method/init/rank/lr/seed/steps/
    batch_size/beta/output；device 指定模型和 batch 所在设备。无 init 时新建
    TinyLM，训练集/留出集按 400 个 (i,j) 的固定模5规则划分，不下载数据。
    SFT/LoRA 用全 batch 有效回答 token 均值；DPO 则平均同题胜败偏好对。
    返回可 JSON 序列化 dict：method/base、参数数目、heldout_before/after
    的 NLL/配对准确率/logp、last_step 损失与方法指标、scope。NLL 是
    nat/token，不是自由生成准确率。创建输出目录并写 model.pt，不打印；
    主入口另写 summary.json。随机性取自已设置的 torch 种子和局部 rng。
    """
    model = load_model(a.init, device) if a.init else TinyLM().to(device)
    # 在任何训练更新之前复制reference，防止它随policy一起移动。
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    if a.method == "lora":
        add_lora(model, rank=a.rank, alpha=2 * a.rank)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    train = [(i, j) for i in range(20) for j in range(20) if (20 * i + j) % 5 != 0]
    heldout = [(i, j) for i in range(20) for j in range(20) if (20 * i + j) % 5 == 0]
    rng = random.Random(a.seed)

    def strings(pairs):
        """将 K 个整数对转为三个长 K 字符串列表：问题、正确和差1的错误答案。"""
        return ([f"{i}+{j}=" for i, j in pairs], [str(i + j) for i, j in pairs],
                [str(i + j + 1) for i, j in pairs])

    @torch.no_grad()
    def evaluate():
        """对闭包内80个留出加法对评分，返回三个 Python float 的字典。

        answer_token_nll 是含终止换行的总 NLL/总有效词数（nat/token）；
        raw_pair_accuracy 是 chosen 序列和大于 rejected 的比例，并列记错；
        mean_chosen_sequence_logp 是 chosen 序列和的均值（nat/回答）。
        两次评分各产生 [80] logp，chosen 的 long [80] 计数供全局分母使用。
        不生成文本；no_grad 隔离评测，先 eval，结束一律置 train。
        """
        model.eval()
        prompts, chosen, rejected = strings(heldout)
        lc, counts = completion_logps(model, prompts, chosen, device)
        lr, _ = completion_logps(model, prompts, rejected, device)
        model.train()
        return {"answer_token_nll": (-lc.sum() / counts.sum()).item(),
                "raw_pair_accuracy": (lc > lr).float().mean().item(),
                "mean_chosen_sequence_logp": lc.mean().item()}

    before = evaluate()
    records = []
    for step in range(a.steps):
        pairs = [rng.choice(train) for _ in range(a.batch_size)]
        prompts, chosen, rejected = strings(pairs)
        lc, counts = completion_logps(model, prompts, chosen, device)
        if a.method == "dpo":
            lr, _ = completion_logps(model, prompts, rejected, device)
            with torch.no_grad():
                # reference分支不创建反向图，也不更新参数。
                rc, _ = completion_logps(reference, prompts, chosen, device)
                rr, _ = completion_logps(reference, prompts, rejected, device)
            loss, margin = dpo_loss(lc, lr, rc, rr, a.beta)
            metrics = {"relative_margin": margin.mean().item(),
                       "relative_pair_accuracy": (margin > 0).float().mean().item()}
        else:
            # 按有效回答 token 数平均，prompt 和右 padding 不参与损失。
            loss = -lc.sum() / counts.sum()
            metrics = {"supervised_tokens": counts.sum().item()}
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        records.append({"step": step + 1, "loss": loss.item(), **metrics})
    after = evaluate()
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    # checkpoint记录rank/targets，load_model先重建LoRA结构再加载权重。
    torch.save({"config": vars(model.config), "model": model.state_dict(),
                "lora_rank": a.rank if a.method == "lora" else None,
                "lora_targets": ["q_proj", "v_proj"] if a.method == "lora" else [],
                "note": "weights only"}, output / "model.pt")
    return {"method": a.method, "base": a.init or "random TinyLM (mechanism experiment)",
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "heldout_before": before, "heldout_after": after, "last_step": records[-1],
            "scope": "合成加法与序列似然；没有证明通用指令能力或自由生成准确率"}


class DigitPolicy(nn.Module):
    """一步加法 bandit 的策略和价值头，没有语言序列或 KV cache。

    状态ID=10*a+b，a/b 均为0..9；embedding 存100个64维状态向量，
    policy 的两层投影输出10个数字动作 logits，正确动作是 (a+b)%10，
    即和的个位数；value 输出状态期望回报，而不是下一个状态的价值。
    两个头共享 embedding，价值损失也会更新该共享表示。
    """
    def __init__(self):
        """新建可训练的 embedding、10类策略头及1维价值头；不采样也不训练。"""
        super().__init__()
        self.embedding = nn.Embedding(100, 64)
        self.policy = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 10))
        self.value = nn.Linear(64, 1)

    def forward(self, states):
        """将 long [N] 状态ID映为浮点 logits [N,10] 和 value [N]。

        N 可以是普通 batch，也可以是问题数乘组大小。value 只挤掉最后的
        单通道轴，不能 squeeze 全部轴，否则 N=1 时会丢失 batch 维。
        states 应与模块同设备、ID在0..99；embedding 后为 [N,64]。输出
        dtype 随模块参数（默认 float32），未 softmax，由 Categorical 归一化；
        这里对10个动作分类，不把64维隐向量误当词表。前向不改变参数或状态。
        """
        # 状态ID=10*a+b；policy给10个数字的logits，value估计一步回报。
        h = self.embedding(states)
        return self.policy(h), self.value(h).squeeze(-1)


def reinforcement_training(a, device):
    """训练 DigitPolicy 的一步 PPO/GRPO，回报是数字是否匹配的0/1奖励。

    a 来自 main，使用 method/lr/beta/seed/steps/batch_size/group_size/output；
    不读取 TinyLM checkpoint。PPO 的 N=batch_size，GRPO 的 N=B*G，
    每次收集后对同一批动作做4轮更新，old 和 reference 均冻结，但用途不同。
    返回 dict：method、before/after 的100状态贪心准确率与期望奖励、
    last_rollout 的奖励/策略损失/参考KL/裁剪率/价值损失，另有 scope。
    GRPO 额外报告常奖励组比例。reward 来自更新前采样，损失/裁剪率来自
    第4轮更新前的前向，after 则在全部更新后重新计算，三者时间点不同。
    写 output/digit-policy.pt，不打印，评测
    是全100个已知状态，不是留出泛化；此处无需多 token 的 mask 或 GAE。
    """
    model = DigitPolicy().to(device)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    contexts = torch.arange(100, device=device)
    target = (contexts // 10 + contexts % 10) % 10
    generator = torch.Generator(device=device).manual_seed(a.seed + 1)

    @torch.no_grad()
    def evaluate():
        """枚举闭包的100状态，返回 greedy_accuracy/expected_reward 两个 float。

        logits [100,10] 沿动作轴 softmax；target[:,None] 为 long [100,1]，
        gather 出每状态正确个位动作的概率，平均为期望0/1奖励。贪心准确率
        改用 argmax 后与 target [100] 比较；两者均无量纲，无梯度或采样。
        """
        logits, _ = model(contexts)
        probabilities = logits.softmax(-1)
        return {"greedy_accuracy": (logits.argmax(-1) == target).float().mean().item(),
                "expected_reward": probabilities.gather(1, target[:, None]).mean().item()}

    before = evaluate()
    stats = {}
    for _ in range(a.steps):
        states = torch.randint(100, (a.batch_size,), device=device, generator=generator)
        if a.method == "grpo":
            # 把每题复制G次，使连续G个样本来自同一个问题。
            # [B] → [B,1] → [B,G] → [B*G]；顺序使奖励能安全 view 回 [B,G]。
            states = states[:, None].expand(-1, a.group_size).reshape(-1)
        correct = (states // 10 + states % 10) % 10
        with torch.no_grad():
            # 采样/奖励/old policy都脱离梯度图；梯度只穿过后面的new policy。
            logits, old_value = model(states)
            old_dist = torch.distributions.Categorical(logits=logits)
            actions = old_dist.sample()
            rewards = (actions == correct).float()
            old_logp = old_dist.log_prob(actions)
            ref_logits, _ = reference(states)
            if a.method == "grpo":
                # 先在 [B,G] 内比较同题，再 flatten 成 [N] 与 actions 一一对应。
                advantages, std = group_advantages(rewards.view(-1, a.group_size))
                advantages = advantages.flatten()
                stats["zero_variance_group_fraction"] = (std < 1e-6).float().mean().item()
            else:
                # 一步任务的 return=reward；多步语言 PPO 还需要 token mask/GAE/终止状态。
                advantages = rewards - old_value
                advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)
        # rollout 内所有更新都使用固定且 detached 的 old policy。
        for _ in range(4):
            new_logits, value = model(states)
            new_dist = torch.distributions.Categorical(logits=new_logits)
            pg, clip_fraction = clipped_policy_loss(new_dist.log_prob(actions), old_logp, advantages)
            ref_dist = torch.distributions.Categorical(logits=ref_logits)
            kl = torch.distributions.kl_divergence(new_dist, ref_dist).mean()
            # 这里可以精确计算10动作的KL；LLM中通常采用token级采样估计。
            # KL 为每状态先沿10动作求和、再平均 N；value MSE 仅 PPO 开启。
            value_loss = F.mse_loss(value, rewards) if a.method == "ppo" else torch.zeros((), device=device)
            loss = pg + a.beta * kl + 0.5 * value_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        stats.update({"reward": rewards.mean().item(), "policy_loss": pg.item(),
                      "kl_to_fixed_reference": kl.item(), "clip_fraction": clip_fraction.item(),
                      "value_loss": value_loss.item()})
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "digit-policy.pt")
    return {"method": a.method, "before": before, "after": evaluate(), "last_rollout": stats,
            "scope": "一 token contextual bandit，评测为已知100种状态，不是多步 LLM RL 或泛化评测"}


def main():
    """解析训练 CLI、校验正数约束和 checkpoint 类型，设种子后打印/写入结果。

    无参数默认训练80步 SFT；无返回值。创建 --output 及对应权重和
    summary.json，--device=auto 可选择GPU；CPU烟测应显式传 --device cpu。
    --steps/batch-size/rank/lr 须为正，group-size>=2、beta>=0；PPO/GRPO
    使用数字策略，拒绝 --init；错误参数通过 argparse 报错并退出。
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["sft", "lora", "dpo", "ppo", "grpo"], default="sft")
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--lr", type=float, help="DPO 默认3e-4，其余教学实验默认3e-3")
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init", help="预训练或 SFT 的普通 TinyLM checkpoint")
    p.add_argument("--output", default="outputs/posttrain")
    a = p.parse_args()
    if a.lr is None:
        a.lr = 3e-4 if a.method == "dpo" else 3e-3
    if min(a.steps, a.batch_size, a.rank, a.lr) <= 0 or a.group_size < 2 or a.beta < 0:
        p.error("steps/batch/rank/lr > 0；group_size >= 2；beta >= 0")
    if a.init and a.method in ("ppo", "grpo"):
        p.error("PPO/GRPO 使用 DigitPolicy，不能加载 TinyLM checkpoint")
    seed_all(a.seed)
    device = device_for(a.device)
    result = reinforcement_training(a, device) if a.method in ("ppo", "grpo") else language_training(a, device)
    report(result, Path(a.output) / "summary.json")


if __name__ == "__main__":
    main()
