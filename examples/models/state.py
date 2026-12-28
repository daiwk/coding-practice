"""Mamba-2 讲义的状态递推、结构化矩阵与块间携带；不是完整 SSD 层。"""

import argparse
import json

import torch


def scan(inputs, retention, initial):
    """inputs=[T,D]，retention=[T]，initial=[D]；h_t=a_t h_(t-1)+x_t。

    一个标量保留率乘同一步的所有状态通道，仅隔离半可分衰减结构。
    真正Mamba-2还有输入投影、B/C参数、多头状态、卷积和门控。
    保留率可含0或1，不能通过除以前缀积来实现，a=0会让该做法除零。

    T是流长度、D是状态通道数；三个输入为同设备、同浮点dtype张量，
    retention每项有限且在[0,1]。返回[T,D]，第t行是写入第t个输入后的状态，
    不额外包含初态；T=0返回[0,D]副本。可反传，不原位修改输入或initial。
    例如D=1、a=.8、x=[1,0,0]、初态0，输出列向量[1,.8,.64]。
    """
    _check(inputs, retention, initial)
    state, outputs = initial, []
    for x, a in zip(inputs, retention):
        # x/state均为[D]，a是零维标量，广播到所有D通道；不是沿时间做求和。
        state = a * state + x
        outputs.append(state)
    return torch.stack(outputs) if outputs else inputs.clone()


def _check(inputs, retention, initial):
    """校验[T,D]/[T]/[D]布局与保留率[0,1]；不检查输入值范围，成功返回None。"""
    if inputs.ndim != 2 or retention.shape != inputs.shape[:1] or initial.shape != inputs.shape[1:]:
        raise ValueError("需要[T,D]输入、[T]保留率、[D]初态")
    if not torch.isfinite(retention).all() or ((retention < 0) | (retention > 1)).any():
        raise ValueError("本实验限定保留率为[0,1]有限数")


def structured_scan(inputs, retention, initial):
    """把递推展开成下三角矩阵：M[t,j]=∏_(u=j+1)^t a_u。

    输入 x_j 在第j步写入，所以对角线是1，不再乘a_j。初态的系数则要乘
    a_0..a_t。先构造小矩阵便于审阅，T²存储仅作数值参考，不是高效SSD内核。

    输入及dtype约束同scan：inputs=[T,D]、retention=[T]、initial=[D]；
    返回可反传的[T,D]状态序列，不修改输入。T=0也返回[0,D]。
    对角积是空乘积1，表示当前输入直接写入；a=0仍可计算，无需除前缀积。
    """
    _check(inputs, retention, initial)
    length = inputs.shape[0]
    if length == 0:
        return inputs.clone()
    rows = []
    for t in range(length):
        row = [retention[j+1:t+1].prod() for j in range(t + 1)]
        row += [retention.new_zeros(()) for _ in range(length - t - 1)]
        rows.append(torch.stack(row))
    matrix = torch.stack(rows)
    # matrix=[T,T]左乘输入[T,D]得到[T,D]；初态保留系数[T]扩成[T,1]，
    # 再与[D]广播成[T,D]。不扩维时可能沿通道误配，T恰等于D时更难察觉。
    return matrix @ inputs + retention.cumprod(0)[:, None] * initial


def chunked_scan(inputs, retention, initial, chunk_size):
    """块内用矩阵展开，块间传递最终状态；非整除尾块不补虚假的输入。

    这份参考实现块间仍顺序执行，只验证“相同递推可以换计算组织方式”，
    不宣称复现SSD的并行扫描、融合内核或性能。

    前三个张量的[T,D]/[T]/[D]布局、范围和dtype同scan；chunk_size为正整数。
    返回[T,D]，每块最后一行[D]作为下一块初态；例如T=7、块长3分3/3/1行。
    不原位更新调用者的initial，可跨块反传；空流返回[0,D]副本。
    """
    _check(inputs, retention, initial)
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size必须为正整数")
    state, chunks = initial, []
    for start in range(0, len(inputs), chunk_size):
        chunk = structured_scan(inputs[start:start+chunk_size], retention[start:start+chunk_size], state)
        state = chunk[-1]
        chunks.append(chunk)
    return torch.cat(chunks) if chunks else inputs.clone()


def state_case():
    """构造float64的7步单通道脉冲流，核对顺序/矩阵/块长3的状态及负脉冲干扰。

    无参数；返回dict含长度7的states浮点列表、四次保留后.4096、块长3、尾长1、
    最大误差float和scope。只做CPU计算和断言，不打印/训练/写盘。
    """
    inputs = torch.tensor([[1.], [0.], [0.], [0.], [0.], [-1.], [0.]], dtype=torch.float64)
    retention = torch.full((7,), .8, dtype=torch.float64)
    initial = torch.zeros(1, dtype=torch.float64)
    sequential = scan(inputs, retention, initial)
    matrix = structured_scan(inputs, retention, initial)
    chunks = chunked_scan(inputs, retention, initial, 3)
    torch.testing.assert_close(sequential, matrix, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(sequential, chunks, atol=1e-12, rtol=1e-12)
    assert abs(sequential[4].item() - .4096) < 1e-12
    assert sequential[5].item() < 0  # 固定状态的第二次写入可以盖过旧脉冲，而非无损档案。
    return {"states": sequential[:, 0].tolist(), "after_four_retentions": sequential[4].item(),
            "chunk_size": 3, "tail_length": 1,
            "chunk_max_error": (sequential - chunks).abs().max().item(),
            "scope": "标量保留率、多通道通用递推；未实现完整Mamba-2选择性参数或SSD内核"}


def main():
    """无自定义CLI参数，设CPU线程数1并打印状态实验JSON；正常返回None。"""
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(1)
    print(json.dumps(state_case(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
