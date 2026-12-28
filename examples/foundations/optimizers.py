"""小矩阵更新：AdamW对拍、Muon旧动量、反缩放/裁剪顺序与token日程。"""
import math

import torch

from ._runner import run


def adamw_step(theta, gradient, m, v, step, *, lr=0.01, betas=(0.9, 0.999), decay=0.1, eps=1e-8):
    """纯函数一步；矩的形状与参数相同，step从1开始，eps在sqrt之后。

    此处gradient是已经反缩放、累积和裁剪后的任务梯度；不要把decay*theta
    加进矩估计。返回新张量，不修改调用方用于参考对照的检查点。

    theta/gradient/m/v为同设备同浮点dtype的任意同形Tensor，m/v初值为0，
    v记录平方梯度而非方差；step>=1为已含当前步的整数计数。
    lr/decay>=0，betas两项在[0,1)，eps>0。返回(theta_new,m_new,v_new)
    三个同形Tensor；不会写入.grad，也不处理grad=None的跳步语义。
    """
    b1, b2 = betas
    if step < 1 or not 0 <= b1 < 1 or not 0 <= b2 < 1 or lr < 0 or decay < 0 or eps <= 0:
        raise ValueError("非法步数或优化器系数")
    if not (theta.shape == gradient.shape == m.shape == v.shape):
        raise ValueError("参数、梯度、矩形状应一致")
    m_new = b1*m+(1-b1)*gradient
    v_new = b2*v+(1-b2)*gradient.square()
    # 由于矩从0起步，累计权重和是1-beta^step，除掉它校正冷启动缩小。
    # eps在sqrt外；改到sqrt内会让极小梯度的步长与PyTorch不一致。
    direction = (m_new/(1-b1**step))/((v_new/(1-b2**step)).sqrt()+eps)
    return theta*(1-lr*decay)-lr*direction, m_new, v_new


def adamw_demo():
    """无形参：float64参数[2,-1]收三次手写梯度，逐步与torch AdamW对拍。

    返回dict：three_step_torch_max_errors为3个float，final_theta为2个float，
    negative_gradient_first_AdamW/negative_gradient_first_Adam_L2为标量float，
    note为str。优化局部参数，不打印；末步零梯度仍保留历史动量影响。
    """
    theta = torch.tensor([2., -1.], dtype=torch.float64)
    ref = torch.nn.Parameter(theta.clone())
    opt = torch.optim.AdamW([ref], lr=0.01, betas=(0.9, 0.999), weight_decay=0.1, eps=1e-8,
                           foreach=False)
    m, v = torch.zeros_like(theta), torch.zeros_like(theta)
    errors = []
    for step, grad in enumerate(([-0.1, 0.2], [0.3, -0.4], [0., 0.]), start=1):
        gradient = torch.tensor(grad, dtype=theta.dtype)
        theta, m, v = adamw_step(theta, gradient, m, v, step)
        ref.grad = gradient.clone()
        opt.step()
        torch.testing.assert_close(theta, ref, atol=1e-12, rtol=1e-10)
        errors.append((theta-ref).abs().max().item())
    first, _, _ = adamw_step(torch.tensor([2.], dtype=torch.float64), torch.tensor([-0.1], dtype=torch.float64),
                             torch.zeros(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64), 1)
    l2 = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float64))
    coupled = torch.optim.Adam([l2], lr=0.01, weight_decay=0.1, foreach=False)
    l2.grad = torch.tensor([-0.1], dtype=torch.float64)
    coupled.step()
    assert first > 2 and l2 < 2
    return {"three_step_torch_max_errors": errors, "final_theta": theta.tolist(),
            "negative_gradient_first_AdamW": first.item(), "negative_gradient_first_Adam_L2": l2.item(),
            "note": "第三步梯度为0但矩不为0，所以仍有动量更新与衰减"}


def polar_factor(matrix):
    """有限浮点矩阵[M,N] -> 同形、同设备dtype的秩截断极因子U_r V_rᵀ。

    对拍使用非空float32/64（具体SVD dtype支持由框架决定）；紧SVD产生
    U=[M,K]、s=[K]、Vh=[K,N]，K=min(M,N)，只保留大于相对阈值的奇异值。
    零矩阵返回全0而不是任意正交基；非二维/非浮点/非有限值报ValueError。
    """
    if matrix.ndim != 2 or not matrix.is_floating_point() or not torch.isfinite(matrix).all():
        raise ValueError("需要有限二维浮点矩阵")
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    # 不把零空间的任意SVD基也映射到1，否则零动量会凭空产生更新。
    tol = max(matrix.shape)*torch.finfo(matrix.dtype).eps*s.max()
    keep = s > tol
    return (u[:, keep] @ vh[keep]) if keep.any() else torch.zeros_like(matrix)


def newton_schulz(matrix, steps=5):
    """讲义的五次多项式迭代，不是收敛到精确极因子的保证。

    初始除Frobenius范数；若行比列多就转置，使A=X Xᵀ为较小方阵。
    教学版保留输入精度，无BF16加速、Nesterov、长宽比缩放或参数分组。

    matrix为有限浮点[M,N]，steps为非负整数迭代数；返回同形同dtype的新Tensor。
    0矩阵返回全0，steps=0只返回归一化后的矩阵；非二维或负步数报ValueError，
    非整数steps在执行range时由Python报TypeError，不在这里强制转整数。
    """
    if matrix.ndim != 2 or steps < 0 or not matrix.is_floating_point() or not torch.isfinite(matrix).all():
        raise ValueError("有限二维浮点矩阵且steps>=0")
    norm = matrix.norm()
    if norm == 0:
        return torch.zeros_like(matrix)
    transposed = matrix.shape[0] > matrix.shape[1]
    x = (matrix.T if transposed else matrix)/norm
    for _ in range(steps):
        # 若M>N已转置，此时X=[min(M,N),max(M,N)]，A为较小的方阵。
        # 每项仍与X同形，五次多项式调奇异值谱，不是逐元素取sign。
        a = x @ x.T
        x = 3.4445*x - 4.7750*(a @ x) + 2.0315*(a @ a @ x)
    return x.T if transposed else x


def muon_demo():
    """无形参：双精度2×2对角矩阵分开放新/旧方向，比较保留和清空旧动量。

    旧幅度按.25/.01/1e-5/0扫描；精确极因子与NS5的差不等于输入幅度。
    返回dict：keep_vs_clear_old_momentum含4个记录，每项幅度、两个差为float，
    NS5_singular_values为2个float；beta09_steps_below_1percent为int，scope为str。
    不运行优化器训练、不打印。
    """
    fresh = torch.diag(torch.tensor([1., 0.], dtype=torch.float64))
    old = torch.diag(torch.tensor([0., 1.], dtype=torch.float64))
    rows = []
    for a in (0.25, 0.01, 1e-5, 0.):
        momentum = fresh+a*old
        exact = polar_factor(momentum)
        finite = newton_schulz(momentum)
        exact_diff = (exact-polar_factor(fresh)).norm().item()
        finite_diff = (finite-newton_schulz(fresh)).norm().item()
        if a > 0:
            assert math.isclose(exact_diff, 1.)
        else:
            assert exact_diff == finite_diff == 0
        rows.append({"old_momentum_amplitude": a, "exact_update_difference_F": exact_diff,
                     "NS5_update_difference_F": finite_diff, "NS5_singular_values": torch.linalg.svdvals(finite).tolist()})
    assert rows[1]["NS5_update_difference_F"] < rows[0]["NS5_update_difference_F"]
    # 精确polar在每个非零方向都给单位尺度；有限迭代的极小方向尚未放大到1。
    assert rows[2]["NS5_update_difference_F"] < 0.01
    assert polar_factor(torch.zeros(2, 3, dtype=torch.float64)).norm() == 0
    # beta=.9时旧动量缩到1%约44步；非线性映射后的差异不能直接等同beta^t。
    steps_to_one_percent = math.ceil(math.log(0.01)/math.log(0.9))
    assert steps_to_one_percent == 44
    return {"keep_vs_clear_old_momentum": rows, "beta09_steps_below_1percent": steps_to_one_percent,
            "scope": "对照精确极因子与有限NS；没有声称实现完整Muon训练器或矩阵都满足XᵀX=I"}


def unscale_and_clip(scaled_grads, scale, max_norm):
    """一次累积窗口结束后的唯一参数梯度列表；先还原，再检查有限性，再全局裁剪。

    返回None代表跳过整个优化器步（包含权重衰减）。真实分布式训练必须在
    唯一分片组求平方和，并跨副本一致跳步；这里不声称模拟了通信。

    scaled_grads为非空Tensor列表，各项可不同shape、须同设备且为浮点，
    scale/max_norm为有限正标量。返回(裁后梯度列表,裁前全局范数float)，
    各梯度保持原shape/dtype、不改输入；任一还原后梯度非有限则返回None。
    """
    if not scaled_grads or scale <= 0 or max_norm <= 0 or not math.isfinite(scale+max_norm):
        raise ValueError("非空梯度，有限正缩放和阈值")
    grads = [g/scale for g in scaled_grads]
    if not all(torch.isfinite(g).all() for g in grads):
        return None
    # 每个唯一参数的所有元素先平方求和为标量，再跨参数求和开根，
    # 而不是每参数各裁到max_norm；double保护范数统计，裁剪仍用原梯度dtype。
    norm = torch.stack([g.double().square().sum() for g in grads]).sum().sqrt()
    coefficient = min(1., max_norm/(norm.item()+1e-6))
    return [g*coefficient for g in grads], norm.item()


def stability_demo():
    """无形参：用[.3,.4]与缩放1024展示顺序，再以[3,4]对拍全局裁剪。

    返回dict的unscaled_norm/global_norm_3_4、两种20步权重读数为float，
    correct_gradient/wrong_order_gradient各2个float，nonfinite_step_skipped为bool，
    scope为str；局部BF16/FP32更新说明舍入，不使用AMP或打印。
    """
    gradient = torch.tensor([0.3, 0.4], dtype=torch.float64)
    good, norm = unscale_and_clip([gradient*1024], 1024., 1.)
    torch.testing.assert_close(good[0], gradient)
    # 反例同样使用正确的裁剪公式，但在错误的时点执行。
    wrong, _ = unscale_and_clip([gradient*1024], 1., 1.)
    wrong = wrong[0]/1024
    assert wrong.norm() < 0.001 and good[0].norm() == 0.5
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    p.grad = torch.tensor([3., 4.], dtype=torch.float64)
    ref_norm = torch.nn.utils.clip_grad_norm_([p], 1., error_if_nonfinite=True)
    clipped, own_norm = unscale_and_clip([torch.tensor([3., 4.], dtype=torch.float64)], 1., 1.)
    torch.testing.assert_close(clipped[0], p.grad)
    assert own_norm == ref_norm.item() == 5.
    assert unscale_and_clip([torch.tensor([float('inf')])], 1., 1.) is None
    # 真实CPU BF16舍入：单次-1e-4写不回1.0；FP32主权重累积20次后可见。
    low = torch.tensor(1., dtype=torch.bfloat16)
    master = torch.tensor(1., dtype=torch.float32)
    for _ in range(20):
        low = (low.float()-1e-4).to(torch.bfloat16)
        master -= 1e-4
    assert low.item() == 1. and master.to(torch.bfloat16).item() != 1.
    # 普通无偏置线性Q/K、固定输入下，各缩放1/2使点积缩为1/4。
    q, k = torch.tensor([2., 4.]), torch.tensor([4., 2.])
    assert ((q/2) @ (k/2)).item() == (q @ k).item()/4
    return {"unscaled_norm": norm, "correct_gradient": good[0].tolist(),
            "wrong_order_gradient": wrong.tolist(), "global_norm_3_4": own_norm,
            "low_precision_direct_after20": low.item(), "master_projected_after20": master.to(torch.bfloat16).item(),
            "nonfinite_step_skipped": True,
            "scope": "CPU数值顺序和普通QK缩放验证；无AMP训练、跨卡一致跳步或完整MuonClip"}


def token_lr(tokens, *, warmup=100, finish=1000, peak=1e-3, floor=1e-4):
    """tokens为已完成的有效监督token总数；只在成功optimizer.step后推进。

    首次调用u=0给0；刚到warmup为peak；超过finish钳位floor，不让余弦反弹。
    不把padding、IGNORE标签、TP副本重复算作新的监督。

    tokens为非负标量进度，warmup/finish与其同单位且0<warmup<finish；
    0<=floor<=peak为学习率标量。返回float，不保存进度或更新优化器，
    也不会自动统计padding/跳步，计数正确性由调用者负责。
    """
    if tokens < 0 or not 0 < warmup < finish or not 0 <= floor <= peak:
        raise ValueError("进度非负，0<warmup<finish，0<=floor<=peak")
    if tokens < warmup:
        return peak*tokens/warmup
    fraction = min(1., (tokens-warmup)/(finish-warmup))
    return floor+0.5*(peak-floor)*(1+math.cos(math.pi*fraction))


def schedule_demo():
    """无形参：在六个手写token节点取学习率，并从两组[1,3]标签统计有效目标。

    返回dict：lr_by_completed_supervised_tokens为6个str键到float的字典；
    local_valid_targets/two_equal_DP_replicas_valid_targets及两个容量计数为int，
    scope为str；DP只假设等量，不做实际通信，不打印。
    """
    points = {str(t): token_lr(t) for t in (0, 50, 100, 550, 1000, 1200)}
    assert points["0"] == 0 and points["100"] == 0.001
    assert math.isclose(points["550"], 0.00055)
    assert points["1000"] == points["1200"] == 0.0001
    micro_labels = [torch.tensor([[3, -100, 2]]), torch.tensor([[4, 5, -100]])]
    local_count = sum((labels != -100).sum().item() for labels in micro_labels)
    # 此处假设两个DP副本有效数相同；真实实现必须求和，不能总是 local*world。
    global_count = local_count*2
    assert global_count == 8
    return {"lr_by_completed_supervised_tokens": points, "local_valid_targets": local_count,
            "two_equal_DP_replicas_valid_targets": global_count,
            "dense_capacity_B8_S1024_A4_DP1": 8*1024*4,
            "half_padding_input_positions": 8*1024*4//2,
            "scope": "示例日程以有效监督token计；输入非pad位置数可与它不同"}


CASES = {"adamw": adamw_demo, "muon": muon_demo, "stability": stability_demo, "schedule": schedule_demo}

if __name__ == "__main__":
    run(CASES)
