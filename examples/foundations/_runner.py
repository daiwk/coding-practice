"""目录内共用 CLI；各模块显式声明 case，不用 shell 拼命令。"""
import argparse
import json


def run(cases):
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(cases), required=True)
    args = parser.parse_args()
    # 修改线程设置仅发生在入口，不影响把核心函数导入其他训练程序的读者。
    import torch
    torch.set_num_threads(1)
    print(json.dumps(cases[args.case](), ensure_ascii=False, indent=2, allow_nan=False))
