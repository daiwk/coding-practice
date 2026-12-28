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
    """将变长 prompt/answer 拼接、右填充，并只监督回答和终止换行。"""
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
    """
    tokens, labels = completion_batch(prompts, answers, device)
    logits, _ = model(tokens)
    # logits[:,i]预测tokens[:,i+1]；输入已拼接，标签仍需向左错开一位。
    labels = labels[:, 1:]
    mask = labels != -100
    logps = logits[:, :-1].float().log_softmax(-1).gather(
        -1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    # DPO比较序列logp的和；SFT用返回的有效token数做全batch归一化。
    return (logps * mask).sum(-1), mask.sum(-1)


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """四个分数均为回答序列logp；reference必须冻结，两个回答必须共享prompt。"""
    # 优化的是相对 reference 的偏好差，而非 chosen 绝对概率。
    # 本训练调用者在 no_grad 中计算 reference；白板 losses.py 另提供参数校验和 detach。
    margin = beta * ((chosen - rejected) - (ref_chosen - ref_rejected))
    return -F.logsigmoid(margin).mean(), margin.detach()


def group_advantages(rewards, eps=1e-6):
    """总体标准差；零方差组优势=0，避免 G=1 的 unbiased std NaN。"""
    # rewards=[问题数,每题采样数]；只能在同一题内部标准化奖励。
    mean = rewards.mean(-1, keepdim=True)
    std = rewards.std(-1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps), std.squeeze(-1)


def clipped_policy_loss(new_logp, old_logp, advantages, clip=0.2):
    # old_logp来自冻结的rollout，不是固定reference；每轮更新都使用同一old值。
    ratio = (new_logp - old_logp).exp()
    objective = torch.minimum(ratio * advantages,
                              ratio.clamp(1 - clip, 1 + clip) * advantages)
    return -objective.mean(), ((ratio - 1).abs() > clip).float().mean().detach()


def language_training(a, device):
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
        return ([f"{i}+{j}=" for i, j in pairs], [str(i + j) for i, j in pairs],
                [str(i + j + 1) for i, j in pairs])

    @torch.no_grad()
    def evaluate():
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
    """状态=(a,b)，动作是答案 (a+b)%10 的一个数字；每条 rollout 恰好一 token。"""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(100, 64)
        self.policy = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 10))
        self.value = nn.Linear(64, 1)

    def forward(self, states):
        # 状态ID=10*a+b；policy给10个数字的logits，value估计一步回报。
        h = self.embedding(states)
        return self.policy(h), self.value(h).squeeze(-1)


def reinforcement_training(a, device):
    model = DigitPolicy().to(device)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    contexts = torch.arange(100, device=device)
    target = (contexts // 10 + contexts % 10) % 10
    generator = torch.Generator(device=device).manual_seed(a.seed + 1)

    @torch.no_grad()
    def evaluate():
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
