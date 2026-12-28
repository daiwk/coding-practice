"""对齐有效回答的概率，再比较监督、偏好与结果奖励。

从仓库根运行 python -m examples.alignment.training --case sft。
仅用 CPU 小张量；不把这些损失截面称为完整 LLM 训练系统。
"""
import argparse
from importlib import import_module
import json
import math

import torch
from torch.nn import functional as F

from llm_lab.model import LoRALinear, ModelConfig, TinyLM
from llm_lab.posttrain import clipped_policy_loss, completion_batch, completion_logps

# 旧目录名含连字符，不能写普通 from 语句；import_module 可按真实包名加载。
# 不复制旧算法，也不改 sys.path。整合时请保留该文件与 llm_lab 的兼容入口。
losses = import_module("interview.post-training.losses")


def sft_case():
    """非均匀预测检出漏 shift；不等长回答检出错误分母。"""
    # [B=2,L=5,V=2]。两条回答的有效目标数分别为 2、1；prompt/pad=-100。
    labels = torch.tensor([[-100, -100, 1, 0, -100], [-100, 1, -100, -100, -100]])
    logits = torch.zeros(2, 5, 2, dtype=torch.float64)
    # 目标的概率分别为 exp(-1)、exp(-1)、exp(-3)。预测位置比目标早一位。
    for b, t, target, nll in [(0, 1, 1, 1.), (0, 2, 0, 1.), (1, 0, 1, 3.)]:
        logits[b, t, target] = math.log(math.exp(-nll) / (1 - math.exp(-nll)))
    logits.requires_grad_()
    sums, counts = losses.completion_scores(logits, labels)
    loss = losses.sft_loss(logits, labels)
    gradient = torch.autograd.grad(loss, logits)[0]
    active = labels[:, 1:].ne(-100)
    assert counts.tolist() == [2, 1]
    assert torch.allclose(sums, torch.tensor([-2., -3.], dtype=torch.float64))
    assert math.isclose(loss.item(), 5 / 3)
    assert gradient[:, :-1][~active].abs().sum() == 0
    wrong_unshifted = F.cross_entropy(logits.reshape(-1, 2), labels.reshape(-1))
    assert not torch.isclose(loss, wrong_unshifted)

    # 再走旧 TinyLM 的真实前向：用户标签不监督，但 prompt embedding 仍接收回答梯度。
    model = TinyLM(ModelConfig(dim=16, layers=1, heads=2, kv_heads=1, hidden_dim=24))
    tokens, targets = completion_batch(["Q:", "X:"], ["a", "ab"], "cpu")
    lp, n = completion_logps(model, ["Q:", "X:"], ["a", "ab"], "cpu")
    direct_lp, direct_n = losses.completion_scores(model(tokens)[0], targets)
    assert torch.equal(n, direct_n) and torch.allclose(lp, direct_lp)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    before = -lp.sum() / n.sum()
    before.backward()
    prompt_gradient = model.embedding.weight.grad[ord("Q")].norm().item()
    assert prompt_gradient > 0
    optimizer.step()
    after_lp, _ = completion_logps(model, ["Q:", "X:"], ["a", "ab"], "cpu")
    assert -after_lp.sum() / n.sum() < before.detach()
    return {"counts": counts.tolist(), "token_mean_nll": loss.item(),
            "sequence_mean_nll": (-sums / counts).mean().item(),
            "wrong_unshifted_nll": wrong_unshifted.item(),
            "tiny_lm_counts_including_newline": n.tolist(),
            "prompt_embedding_gradient_norm": prompt_gradient, "one_sgd_step_decreases_nll": True}


def lora_case():
    """复用旧 LoRALinear；验证零初始化、冻结和合并，而非只打印参数公式。"""
    base = torch.nn.Linear(8, 6, bias=False)
    layer = LoRALinear(base, rank=2, alpha=4)
    x = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 24
    base_before = base.weight.detach().clone()
    assert torch.equal(layer(x), base(x))
    optimizer = torch.optim.SGD([layer.a, layer.b], lr=0.1)
    F.mse_loss(layer(x), torch.ones(3, 6)).backward()
    assert layer.a.grad.abs().sum() == 0 and layer.b.grad.abs().sum() > 0
    assert base.weight.grad is None
    optimizer.step()
    # PyTorch Linear 存 [out,in]；A 是 [r,in]，B 是 [out,r]，不能写成 A@B。
    merged = base.weight + layer.scale * (layer.b @ layer.a)
    error = (layer(x) - F.linear(x, merged)).abs().max().item()
    assert error < 1e-6 and torch.equal(base.weight, base_before)
    # 反例：两支都零会让两支数据梯度一起消失。
    broken = LoRALinear(torch.nn.Linear(8, 6, bias=False), rank=2, alpha=4)
    with torch.no_grad():
        broken.a.zero_()
    broken(x).sum().backward()
    assert broken.a.grad.abs().sum() == broken.b.grad.abs().sum() == 0
    return {"base_parameters": 48, "adapter_parameters": layer.a.numel() + layer.b.numel(),
            "merge_max_error": error, "base_unchanged": True,
            "first_step_A_gradient": 0, "both_zero_initialization_stalls": True}


def dpo_case():
    # 三种互斥回答的归一化概率，避免任意 logp 没有概率意义。
    ref = torch.tensor([.4, .3, .3], dtype=torch.float64, requires_grad=True)
    policy = torch.tensor([.3, .1, .6], dtype=torch.float64, requires_grad=True)
    loss, margin = losses.dpo_loss(policy[0:1].log(), policy[1:2].log(),
                                   ref[0:1].log(), ref[1:2].log(), beta=1)
    loss.backward()
    assert ref.grad is None and policy.grad[0] < 0 < policy.grad[1]
    assert math.isclose(margin.item(), math.log(2.25)) and loss.item() < math.log(2)
    return {"relative_margin_nat": margin.item(), "loss": loss.item(),
            "initial_loss": math.log(2), "chosen_probability": .3,
            "reference_chosen_probability": .4, "reference_has_gradient": False}


def generalized_advantage(rewards, values, terminated, gamma=1., lam=.95):
    """单条长度 T 的轨迹；values[T] 是采集截断时的 bootstrap 价值。

    真正终止要屏蔽 V[t+1]；采集窗口截断不是环境终止。这里不拼接多条轨迹，
    所以递推初值为零，只从窗口末端 bootstrap，不穿越到下一条不相关轨迹。
    """
    if (rewards.ndim != 1 or rewards.numel() == 0 or values.shape != (len(rewards)+1,)
            or terminated.shape != rewards.shape or terminated.dtype != torch.bool
            or not 0 <= gamma <= 1 or not 0 <= lam <= 1
            or not torch.isfinite(rewards).all() or not torch.isfinite(values).all()):
        raise ValueError("需要有限 [T] reward、[T+1] value 和 bool terminated，gamma/lam ∈ [0,1]")
    with torch.no_grad():
        result = torch.zeros_like(rewards)
        carry = torch.zeros_like(rewards[0])
        for t in reversed(range(len(rewards))):
            live = (~terminated[t]).to(rewards.dtype)
            delta = rewards[t] + gamma * live * values[t+1] - values[t]
            carry = delta + gamma * lam * live * carry
            result[t] = carry
    return result


def importance_expectation(target, behavior, outcome):
    """枚举有限动作，精确展示 E_mu[(pi/mu)f]；不是对真实日志的因果结论。"""
    for p in (target, behavior):
        if (p.ndim != 1 or p.shape != target.shape or (p < 0).any()
                or not torch.isfinite(p).all() or not torch.isclose(p.sum(), p.new_tensor(1.))):
            raise ValueError("策略需要同形状、归一化的有限非负概率")
    if outcome.shape != target.shape or not torch.isfinite(outcome).all():
        raise ValueError("每个动作需要有限 outcome")
    if ((target > 0) & (behavior == 0)).any():
        raise ValueError("采样分布缺少目标支持集，不能靠重要性权重补回未出现的动作")
    present = behavior > 0
    return (behavior[present] * target[present] / behavior[present] * outcome[present]).sum()


def ppo_case():
    old = torch.full((4,), math.log(.2), dtype=torch.float64, requires_grad=True)
    new = (old.detach() + torch.tensor([1.5, .5, 1.5, .5]).double().log()).requires_grad_()
    advantages = torch.tensor([1., 1., -1., -1.], dtype=torch.float64)
    loss, outside = clipped_policy_loss(new, old.detach(), advantages)
    gradient = torch.autograd.grad(loss, new)[0]
    assert torch.allclose(gradient, torch.tensor([0., -.125, .375, 0.], dtype=torch.float64))
    # 精确二动作策略梯度。奖励不可微，stopgrad 后乘 logp；按采样概率枚举期望。
    z = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    p = z.sigmoid()
    probabilities = torch.stack((p, 1-p))
    pg_loss = -(probabilities.detach() * probabilities.log() * torch.tensor([1., 0.])).sum()
    exact = torch.autograd.grad(pg_loss, z)[0].item()
    assert math.isclose(exact, -.25)
    terminal = generalized_advantage(torch.tensor([1.]), torch.tensor([.6, .5]), torch.tensor([True]))
    truncated = generalized_advantage(torch.tensor([1.]), torch.tensor([.6, .5]), torch.tensor([False]))
    pi, mu, r = map(lambda x: torch.tensor(x, dtype=torch.float64), ([.3, .7], [.1, .9], [1., 0.]))
    corrected = importance_expectation(pi, mu, r).item()
    assert math.isclose(corrected, .3)
    return {"gradient_wrt_new_logp": gradient.tolist(), "outside_interval_fraction": outside.item(),
            "actual_flat_gradient_fraction": .5, "binary_pg_loss_gradient": exact,
            "current_over_old": .3/.2, "current_over_reference_not_ppo_ratio": .3/.15,
            "terminal_advantage": terminal.item(), "truncated_advantage": truncated.item(),
            "naive_sampling_reward": (mu*r).sum().item(), "importance_corrected_reward": corrected}


def grpo_case():
    rewards = torch.tensor([[1., 0.], [1., 1.]], dtype=torch.float64)
    advantages = losses.group_advantages(rewards)
    assert torch.equal(advantages[1], torch.zeros(2, dtype=torch.float64))
    old = torch.full((1, 2, 3), -2., dtype=torch.float64)
    new = old.clone().requires_grad_()
    mask = torch.tensor([[[True, False, False], [True, True, True]]])
    a = advantages[:1]
    seq, _ = losses.grpo_loss(new, old, old, a, mask, beta=0, reduction="sequence")
    token, _ = losses.grpo_loss(new, old, old, a, mask, beta=0, reduction="token")
    assert seq == 0 and math.isclose(token.item(), .5, abs_tol=2e-6)
    # 奖励恒定只消灭策略项，reference 正则仍可能更新，不能说整个 loss 永远没梯度。
    constant_new = (old + .1).requires_grad_()
    regularized, _ = losses.grpo_loss(constant_new, old, old, advantages[1:], mask, beta=.04)
    grad = torch.autograd.grad(regularized, constant_new)[0]
    assert grad[mask].abs().sum() > 0 and grad[~mask].abs().sum() == 0
    return {"advantages": advantages.tolist(), "sequence_reduction": seq.item(),
            "token_reduction": token.item(), "valid_tokens": mask.sum().item(),
            "constant_reward_KL_gradient_nonzero": True}


def gspo_loss(new, old, advantages, mask, clip=.1):
    """[B,T] logp → 每回答几何平均比率。只实现 GSPO 策略项，不含 KL/VA-SPO。"""
    if (new.ndim != 2 or min(new.shape) < 1 or old.shape != new.shape
            or mask.shape != new.shape or mask.dtype != torch.bool
            or advantages.shape != new.shape[:1] or (mask.sum(-1) == 0).any()
            or not 0 < clip < 1 or not torch.isfinite(new).all()
            or not torch.isfinite(old).all() or not torch.isfinite(advantages).all()):
        raise ValueError("需要有限 [B,T] logp、非空回答 mask 与 [B] advantage，0<clip<1")
    delta = (new - old.detach()).masked_fill(~mask, 0)
    # 分母是每条回答的真实长度，不是 padding 后的 T，更不是整个 batch 的长度。
    ratio = (delta.sum(-1) / mask.sum(-1)).exp()
    if not torch.isfinite(ratio).all():
        raise ValueError("序列概率比溢出，请核查 rollout 版本")
    a = advantages.detach()
    return -torch.minimum(ratio*a, ratio.clamp(1-clip, 1+clip)*a).mean(), ratio


def gspo_case():
    old = torch.full((1, 4), -2., dtype=torch.float64)
    new = (old + torch.tensor([[1.6, .8, .8, .8]], dtype=torch.float64).log()).requires_grad_()
    loss, ratio = gspo_loss(new, old, torch.ones(1), torch.ones_like(new, dtype=torch.bool))
    grad = torch.autograd.grad(loss, new)[0]
    token_loss, _ = clipped_policy_loss(new, old, torch.ones_like(new), clip=.1)
    token_grad = torch.autograd.grad(token_loss, new)[0]
    assert math.isclose(token_loss.item(), -.875) and token_grad[0, 0] == 0
    assert torch.allclose(grad, torch.full_like(grad, -ratio.item()/4))
    return {"joint_ratio": .8192, "geometric_ratio": ratio.item(),
            "token_objective": -token_loss.item(), "sequence_objective": -loss.item(),
            "sequence_logp_gradients": grad.tolist()}


def selection_success(correct, high_error, n):
    """三类独立候选：虚高分错误 > 正确 > 普通错。不是一般评分器定律。"""
    if (not isinstance(n, int) or isinstance(n, bool) or n < 1
            or not math.isfinite(correct) or not math.isfinite(high_error)
            or not 0 <= correct <= 1 or not 0 <= high_error <= 1-correct):
        raise ValueError("n 为正整数，正确与虚高分错误是互斥概率")
    return {"coverage": 1-(1-correct)**n,
            "selected_correct": (1-high_error)**n-(1-correct-high_error)**n}


def verifier_precision(prevalence, true_positive_rate, false_positive_rate):
    """FPR 的分母是实际错误，不是全部生成；输出放行率及放行后的真实正确率。"""
    if any(not math.isfinite(x) or not 0 <= x <= 1
           for x in (prevalence, true_positive_rate, false_positive_rate)):
        raise ValueError("三个输入均应是 [0,1] 内的概率")
    tp = prevalence * true_positive_rate
    accepted = tp + (1-prevalence)*false_positive_rate
    return accepted, tp/accepted if accepted else None


def reward_case():
    scores = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    bt = F.softplus(-(scores[0]-scores[1]))
    gradient = torch.autograd.grad(bt, scores)[0]
    assert torch.equal(gradient, torch.tensor([-.5, .5], dtype=torch.float64))
    shifted = scores.detach() + 100
    assert F.softplus(-(shifted[0]-shifted[1])) == bt.detach()
    accepted, precision = verifier_precision(.01, 1., .02)
    small, large = selection_success(.4, .02, 4), selection_success(.4, .02, 32)
    assert large["coverage"] > small["coverage"] and large["selected_correct"] < small["selected_correct"]
    return {"bradley_terry_loss": bt.item(), "score_gradients": gradient.tolist(),
            "accepted_fraction": accepted, "accepted_precision": precision,
            "best_of_4": small, "best_of_32": large,
            "scope": "三类候选精确概率；未拟合神经奖励模型，未证明真实训练效果"}


def distillation_loss(student, teacher, mask, temperature=1., direction="forward"):
    """同前缀、同词表 [B,T,V]；先沿 V 求 KL，再按有效 token 数平均，单位 nat。

    forward=KL(teacher||student)，reverse=KL(student||teacher)。完整词表 KL 不等于
    一个采样 token 上的 logp 差；teacher detach，标签无 shift（已是同前缀下一词 logits）。
    """
    if (student.ndim != 3 or min(student.shape) < 1 or teacher.shape != student.shape
            or mask.shape != student.shape[:2] or mask.dtype != torch.bool or not mask.any()
            or not math.isfinite(temperature) or temperature <= 0
            or direction not in ("forward", "reverse")
            or not torch.isfinite(student).all() or not torch.isfinite(teacher).all()):
        raise ValueError("需要同形状有限 logits、非空 bool mask、正温度及合法 KL 方向")
    s = (student / temperature).log_softmax(-1)
    t = (teacher.detach() / temperature).log_softmax(-1)
    per_token = ((t.exp()*(t-s)).sum(-1) if direction == "forward"
                 else (s.exp()*(s-t)).sum(-1))
    # T² 是经典 logit 蒸馏的梯度尺度约定，不意味着原始 KL 也乘了 T²。
    return per_token.masked_fill(~mask, 0).sum() / mask.sum() * temperature**2


def distillation_case():
    teacher = torch.tensor([[[3., 1., 0.], [0., 0., 0.]]], requires_grad=True)
    student = torch.zeros_like(teacher, requires_grad=True)
    mask = torch.tensor([[True, False]])
    loss = distillation_loss(student, teacher, mask, temperature=2)
    loss.backward()
    assert teacher.grad is None and student.grad[0, 1].abs().sum() == 0
    same = distillation_loss(teacher.detach(), teacher, mask, temperature=2)
    assert same.abs() < 1e-7
    p1, p2 = teacher[0, 0].softmax(-1), (teacher[0, 0]/2).softmax(-1)
    assert p2.max() < p1.max()
    return {"teacher_T1": p1.tolist(), "teacher_T2": p2.tolist(),
            "T_squared_scaled_KL": loss.item(), "identical_logits_KL": same.item(),
            "padding_gradient": 0, "teacher_has_gradient": False}


def on_policy_case():
    # 二分类、唯一正确路径的解析模拟，概率表替代真实师生 LLM。
    # 沿正确前缀的每一步都固定 p=.2,q=.8；不声称错误前缀上的概率也不变。
    z = torch.tensor(math.log(.2/.8), dtype=torch.float64, requires_grad=True)
    student = torch.stack((z, z*0)).reshape(1, 1, 2)
    teacher = torch.tensor([[[math.log(.8), math.log(.2)]]], dtype=torch.float64)
    mask = torch.ones(1, 1, dtype=torch.bool)
    forward = distillation_loss(student, teacher, mask)
    reverse = distillation_loss(student, teacher, mask, direction="reverse")
    gate = -torch.expm1(-forward.detach()/.5)
    mixture_loss = (1-gate)*reverse + gate*forward
    fgrad = torch.autograd.grad(forward, z, retain_graph=True)[0].item()
    rgrad = torch.autograd.grad(reverse, z, retain_graph=True)[0].item()
    mgrad = torch.autograd.grad(mixture_loss, z)[0].item()
    mix_probability = (1-gate.item())*.2 + gate.item()*.8
    assert math.isclose(fgrad, -.6) and abs(rgrad) < abs(fgrad)
    assert mix_probability**3 > .2**3 and not gate.requires_grad
    return {"forward_KL": forward.item(), "reverse_KL": reverse.item(), "detached_gate": gate.item(),
            "forward_logit_gradient": fgrad, "reverse_logit_gradient": rgrad,
            "mixture_logit_gradient": mgrad, "student_prefix_coverage_at_4": .2**3,
            "mixture_prefix_coverage_at_4": mix_probability**3,
            "scope": "完整二分类分布的局部梯度与前缀到达概率；不是一次模型训练"}


CASES = {"sft": sft_case, "lora": lora_case, "dpo": dpo_case, "ppo": ppo_case,
         "grpo": grpo_case, "gspo": gspo_case, "reward": reward_case,
         "distillation": distillation_case, "on-policy": on_policy_case}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    print(json.dumps(CASES[args.case](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
