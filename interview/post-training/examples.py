"""固定小样例 + 训练异常证据。运行 python interview/post-training/examples.py。"""
import json
import torch

from losses import completion_scores, dpo_loss, group_advantages, grpo_loss, sft_loss


def reward_audit():
    # 两种行为的独立人工真值与代理奖励；policy 是行为混合而不是训练结果。
    # 简洁正确: proxy=0.4, ID真值=1, OOD真值=1
    # 冗长模板: proxy=1.0, ID真值=1, OOD真值=0（分布外模板失效）
    def metrics(verbose_probability):
        p = verbose_probability
        return {"proxy_reward": (1-p)*0.4+p, "id_accuracy": 1.0,
                "ood_accuracy": 1-p, "mean_answer_tokens": (1-p)*2+p*8}
    return {"before": metrics(0.2), "after": metrics(0.8),
            "scope": "合成混合策略的期望值，不是模型跑分；每项定义见 README"}


def run():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    logits = torch.zeros(2, 5, 4, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[-100, -100, 2, 3, -100], [-100, 1, -100, -100, -100]])
    sums, counts = completion_scores(logits, labels)
    sft = sft_loss(logits, labels)
    c = torch.tensor([-2.0], dtype=torch.float64, requires_grad=True)
    r = torch.tensor([-3.0], dtype=torch.float64, requires_grad=True)
    dpo, margin = dpo_loss(c, r, torch.tensor([-2.5]), torch.tensor([-2.5]), beta=0.2)
    grad = torch.autograd.grad(dpo, (c, r))
    rewards = torch.tensor([[1., 0.], [1., 1.]], dtype=torch.float64)
    adv = group_advantages(rewards)
    # 第一组有信息但两项均到裁剪平台；第二组奖励相同无 PG 信号。
    old = torch.full((2, 2, 2), -2., dtype=torch.float64)
    ratio = torch.tensor([[[1.5, 1.5], [.5, .5]], [[1., 1.], [1., 1.]]], dtype=torch.float64)
    new = (old + ratio.log()).requires_grad_()
    mask = torch.tensor([[[True, True], [True, False]], [[True, True], [True, False]]])
    pg, stats = grpo_loss(new, old, old, adv, mask, beta=0)
    pg_grad = torch.autograd.grad(pg, new)[0]
    regularized, _ = grpo_loss(new, old, old, adv, mask, beta=0.04)
    reg_grad = torch.autograd.grad(regularized, new)[0]
    return {"sft": {"sequence_logps": sums.tolist(), "counts": counts.tolist(), "loss": sft.item()},
            "dpo": {"loss": dpo.item(), "margin": margin.item(),
                    "chosen_grad": grad[0].item(), "rejected_grad": grad[1].item()},
            "grpo": {"advantages": adv.tolist(), "pg_loss": pg.item(),
                     "pg_gradient_max": pg_grad.abs().max().item(),
                     "regularized_gradient_max": reg_grad.abs().max().item(),
                     **{k: v.item() for k, v in stats.items()}},
            "reward_audit": reward_audit()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
