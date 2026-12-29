"""目录内共用 CLI；各模块显式声明 case，不用 shell 拼命令。"""
import argparse
import json


def run(cases, device_cases=()):
    """cases为{case名str:实验函数}；device_cases中函数可接device='cpu'|'cuda'。

    未列入device_cases的函数保持零参数调用；显式CUDA请求不支持的case报错。
    返回None；将torch线程数设1，把实验的JSON兼容dict打印到stdout。
    未知/缺失case经argparse退出；不允许NaN/Inf被悄悄序列化成非标准JSON。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(cases), required=True)
    if device_cases:
        parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    # 修改线程设置仅发生在入口，不影响把核心函数导入其他训练程序的读者。
    import torch
    torch.set_num_threads(1)
    kwargs = {}
    if device_cases:
        if args.case in device_cases:
            kwargs["device"] = args.device
        elif args.device != "cpu":
            parser.error("该 case 尚无 CUDA 入口；请选 rope 或 long-rope")
    print(json.dumps(cases[args.case](**kwargs), ensure_ascii=False, indent=2, allow_nan=False))
