"""目录内共用 CLI；各模块显式声明 case，不用 shell 拼命令。"""
import argparse
import json


def run(cases):
    """cases为{case名str:零参数实验函数}，读取进程--case后只执行所选函数。

    返回None；将torch线程数设1，把实验的JSON兼容dict打印到stdout。
    未知/缺失case经argparse退出；不允许NaN/Inf被悄悄序列化成非标准JSON。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(cases), required=True)
    args = parser.parse_args()
    # 修改线程设置仅发生在入口，不影响把核心函数导入其他训练程序的读者。
    import torch
    torch.set_num_threads(1)
    print(json.dumps(cases[args.case](), ensure_ascii=False, indent=2, allow_nan=False))
