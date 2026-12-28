"""固定小样例 + 训练异常证据。运行 python interview/post-training/examples.py。"""
import json
import torch

from losses import completion_scores, dpo_loss, group_advantages, grpo_loss, sft_loss


def reward_audit():
    """无参重算两种固定行为混合的期望，不训练模型、不打印或改随机状态。

    模板行为概率从.2改为.8。返回 dict：before/after 各含 float 型
    proxy_reward、id_accuracy、ood_accuracy、mean_answer_tokens，另有
    scope 字符串。奖励/准确率无量纲，最后一项单位 token；代理奖励上涨
    而 OOD 正确率下降，说明按代理指标选策略可能与真实目标冲突。
    """
    # 两种行为的独立人工真值与代理奖励；policy 是行为混合而不是训练结果。
    # 简洁正确: proxy=0.4, ID真值=1, OOD真值=1
    # 冗长模板: proxy=1.0, ID真值=1, OOD真值=0（分布外模板失效）
    def metrics(verbose_probability):
        """给定模板行为概率 p∈[0,1]，返回奖励、两种正确率及回答长度的4项精确期望。"""
        p = verbose_probability
        return {"proxy_reward": (1-p)*0.4+p, "id_accuracy": 1.0,
                "ood_accuracy": 1-p, "mean_answer_tokens": (1-p)*2+p*8}
    return {"before": metrics(0.2), "after": metrics(0.8),
            "scope": "合成混合策略的期望值，不是模型跑分；每项定义见 README"}


def run():
    """无参创建固定 CPU 小张量，返回 sft/dpo/grpo/reward_audit 四组结果字典。

    SFT logits 为 double [2,5,4]，有效目标数[2,1]；DPO 只比较一对
    chosen=-2/rejected=-3。GRPO 的 [题=2,回答=2,时间=2] 仅6格有效，
    第1题两条都落入策略梯度平台，第2题常奖励。sft含长2的序列logp/
    counts列表及loss；dpo含loss/margin/chosen_grad/rejected_grad四个float；
    grpo含2×2优势列表、PG损失、两种最大梯度、裁剪率、k3及有效token数6。
    另有reward_audit的前后期望与scope文本，计数为int，不含可训练张量；
    核对 PG 梯度0而KL梯度非0。
    本函数将 torch 种子设7、线程设1，执行局部 autograd，但不更新模型或
    写文件；脚本末尾才将返回值打印成 JSON。
    """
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
    # bool [2,2,2] 的最后一轴是时间；第二条回答长1，不应把补位算入分母。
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
