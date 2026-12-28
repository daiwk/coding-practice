"""Mamba-2 讲义的状态递推、结构化矩阵与块间携带；不是完整 SSD 层。"""

import argparse
import json

import torch


def scan(inputs, retention, initial):
    """inputs=[T,D]，retention=[T]，initial=[D]；h_t=a_t h_(t-1)+x_t。

    一个标量保留率乘同一步的所有状态通道，仅隔离半可分衰减结构。
    真正Mamba-2还有输入投影、B/C参数、多头状态、卷积和门控。
    保留率可含0或1，不能通过除以前缀积来实现，a=0会让该做法除零。
    """
    _check(inputs, retention, initial)
    state, outputs = initial, []
    for x, a in zip(inputs, retention):
        state = a * state + x
        outputs.append(state)
    return torch.stack(outputs) if outputs else inputs.clone()


def _check(inputs, retention, initial):
    if inputs.ndim != 2 or retention.shape != inputs.shape[:1] or initial.shape != inputs.shape[1:]:
        raise ValueError("需要[T,D]输入、[T]保留率、[D]初态")
    if not torch.isfinite(retention).all() or ((retention < 0) | (retention > 1)).any():
        raise ValueError("本实验限定保留率为[0,1]有限数")


def structured_scan(inputs, retention, initial):
    """把递推展开成下三角矩阵：M[t,j]=∏_(u=j+1)^t a_u。

    输入 x_j 在第j步写入，所以对角线是1，不再乘a_j。初态的系数则要乘
    a_0..a_t。先构造小矩阵便于审阅，T²存储仅作数值参考，不是高效SSD内核。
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
    return matrix @ inputs + retention.cumprod(0)[:, None] * initial


def chunked_scan(inputs, retention, initial, chunk_size):
    """块内用矩阵展开，块间传递最终状态；非整除尾块不补虚假的输入。

    这份参考实现块间仍顺序执行，只验证“相同递推可以换计算组织方式”，
    不宣称复现SSD的并行扫描、融合内核或性能。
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
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(1)
    print(json.dumps(state_case(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
