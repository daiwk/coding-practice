"""固定状态的两种写入规则：核注意力相加，Delta 则校正当前键方向。"""
import torch
from torch.nn import functional as F

from ._runner import run


def linear_attention(q, k, v, eps=1e-12):
    """单序列 q/k=[T,R], v=[T,Dv]；phi=ELU+1，非 softmax 注意力。

    状态按 [Dv,R] 存，与某些教材的 [R,Dv] 互为转置；z=[R] 是归一化质量。
    每步先写当前 k/v 再读当前 q，所以含对角线，绝不提前写未来 token。

    T>0为序列长，R为核特征宽，Dv为值宽；三输入同设备同浮点dtype。
    eps>0只保护分母，不是温度。返回(output,state,mass)，形状分别为
    [T,Dv]、[Dv,R]、[R]；dtype跟随输入，不原地修改或保存外部状态。
    """
    if q.ndim != 2 or q.shape != k.shape or v.ndim != 2 or v.shape[0] != q.shape[0] or q.shape[0] == 0 or eps <= 0:
        raise ValueError("需要非空同长二维 Q/K/V 和 eps>0")
    qf, kf = F.elu(q)+1, F.elu(k)+1
    state = q.new_zeros(v.shape[1], k.shape[1])
    mass = q.new_zeros(k.shape[1])
    outputs = []
    for qt, kt, vt in zip(qf, kf, v):
        # vt=[Dv]、kt=[R]外积成[Dv,R]；qt=[R]读取后是[Dv]，
        # mass@qt为一个标量，对所有值通道使用相同归一化分母。
        state = state + torch.outer(vt, kt)
        mass = mass + kt
        outputs.append((state @ qt)/(mass @ qt + eps))
    return torch.stack(outputs), state, mass


def linear_demo():
    """无形参：Q/K为[3,2]双精度零向量，V=[3,1]内容2/6/10，读出前缀均值。

    与[T,T]显式核的值和Q/K/V梯度对拍。返回dict：output为3×1 float表，
    state_Dv_R为1×2 float表，normalizer_R为2个float，scope为str；不打印。
    """
    q = torch.zeros(3, 2, dtype=torch.float64, requires_grad=True)
    k = torch.zeros_like(q, requires_grad=True)
    v = torch.tensor([[2.], [6.], [10.]], dtype=torch.float64, requires_grad=True)
    actual, state, mass = linear_attention(q, k, v)
    qf, kf = F.elu(q)+1, F.elu(k)+1
    weights = (qf @ kf.T).tril()
    reference = (weights @ v)/(weights.sum(-1, keepdim=True)+1e-12)
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(actual.flatten(), torch.tensor([2., 4., 6.], dtype=torch.float64))
    ga = torch.autograd.grad(actual.square().sum(), (q, k, v), retain_graph=True)
    gb = torch.autograd.grad(reference.square().sum(), (q, k, v))
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-9)
    return {"output": actual.tolist(), "state_Dv_R": state.tolist(), "normalizer_R": mass.tolist(),
            "scope": "phi=ELU+1 的归一化线性核；不是 softmax 的无损加速"}


def delta_step(state, key, value, alpha=1., beta=1.):
    """value×key 状态。先全局衰减，再用衰减后的预测算误差。

    此实验强制单位键，以使 beta=1 的精确覆盖性质有意义；真实模型还含
    投影、卷积、输入相关门和输出归一化，这里只隔离状态更新。

    state=[Dv,Dk]、key=[Dk]、value=[Dv]为同设备同浮点dtype，key范数须接近1。
    alpha/beta为[0,1]标量：分别保留历史和校正当前方向。返回同形新state，
    不修改旧state；非单位键/形状或门范围不符抛ValueError。
    """
    if state.ndim != 2 or state.shape != (value.numel(), key.numel()) or key.ndim != 1 or value.ndim != 1:
        raise ValueError("state=[Dv,Dk], key=[Dk], value=[Dv]")
    if not 0 <= alpha <= 1 or not 0 <= beta <= 1:
        raise ValueError("本实验门值应在[0,1]")
    if not torch.isclose(key.norm(), key.new_tensor(1.), atol=1e-10, rtol=1e-8):
        raise ValueError("本实验要求单位 key，不能静默归一化改变问题")
    faded = alpha*state
    # [Dv,Dk]@[Dk] -> [Dv]；残差外积key后恢复[Dv,Dk]，
    # 因此对正交键无校正贡献，对相似键的干扰正比于两键内积。
    residual = value-faded @ key
    return faded+beta*torch.outer(residual, key)


def delta_demo():
    """无形参：旧state形状[1,2]、内容[6,4]，单位键A=[1,0]把目标10写入。

    数据均float64；全局衰减.5后再校正得到[10,2]，用相似键B测额外干扰。
    返回dict：old_state/faded_state/new_state均1×2 float表，
    read_current_key/wrong_order_read/other_key_write_interference为float，
    scope为str；不训练网络、不打印。
    """
    state = torch.tensor([[6., 4.]], dtype=torch.float64)
    a = torch.tensor([1., 0.], dtype=torch.float64)
    b = torch.tensor([0.5, 3**0.5/2], dtype=torch.float64)
    target = torch.tensor([10.], dtype=torch.float64)
    new = delta_step(state, a, target, alpha=0.5)
    assert new.tolist() == [[10., 2.]]
    # 常见错误：拿衰减前的6算残差，得到3+(10-6)=7，无法完整改写。
    wrong = 0.5*state+torch.outer(target-state @ a, a)
    assert (wrong @ a).item() == 7
    interference = ((new-0.5*state) @ b).item()
    assert interference == 3.5  # 残差7 × k_A·k_B=0.5
    torch.testing.assert_close(delta_step(state, a, target, beta=0), state)
    return {"old_state": state.tolist(), "faded_state": (0.5*state).tolist(),
            "new_state": new.tolist(), "read_current_key": (new @ a).item(),
            "wrong_order_read": (wrong @ a).item(), "other_key_write_interference": interference,
            "scope": "只实现单位键的 Gated Delta 状态步，不是完整 GDN 网络"}


if __name__ == "__main__":
    run({"linear": linear_demo, "delta": delta_demo})
