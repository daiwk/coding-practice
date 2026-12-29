"""torchrun双卡故障注入：两rank第一步AdamW更新后同时抛错，核实train.finally。

仅测试普通Python异常，不测试rank丢失/网络断开；不强杀、不过滤stderr。
用法见 docs/GPU_EXAMPLES.md；--strategy 等参数原样交给 llm_lab.train。
"""
from pathlib import Path
import sys
from unittest.mock import patch

# 直接python scripts/...时也只引用本工作区代码。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from llm_lab import train
from llm_lab.distributed import cleanup


def main():
    """无入参 -> None；故障被预期捕获，未清组/非预期异常使进程非零退出。"""
    original = torch.optim.AdamW.step
    def fail_after_update(optimizer, *args, **kwargs):
        """先真实更新，再抛指定异常；所有rank执行相同控制流。"""
        original(optimizer, *args, **kwargs)
        raise RuntimeError("injected-after-optimizer-step")
    try:
        with patch.object(torch.optim.AdamW, "step", fail_after_update):
            train.main()
    except RuntimeError as error:
        if str(error) != "injected-after-optimizer-step":
            raise
    else:
        raise AssertionError("故障未触发")
    assert not dist.is_initialized(), "异常路径进程组未释放"
    cleanup()  # 再调用须幂等，不增加collective。
    print("expected_exception_caught; process_group_initialized=false", flush=True)


if __name__ == "__main__":
    main()
