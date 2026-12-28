"""本地两片 checkpoint 协议演练：完整发布、校验、模型/Adam/RNG/游标精确恢复。"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import torch


def publish_checkpoint(directory, payload, complete=True):
    """用全新 generation 目录，不覆盖已发布版本。manifest 是最后的提交点。

    这里两片由单进程写入，模拟多 rank 保存协议，不是分布式 checkpoint 库。
    文件 fsync 后才发布 manifest；未实现父目录 fsync、远端对象存储事务和
    多写者协调，因此只承诺进程级中断演练，不承诺断电/共享文件系统耐久性。
    directory是尚不存在的目录路径；payload为snapshot返回的模型/训练状态字典。
    模型按排序后的参数键交错分两片（不是张量维度切片），trainer只放rank0片。
    complete=False故意只写第一片且不发布；两种路径都返回None，有目录则FileExistsError。
    调用会建目录、写.pt与JSON并fsync；不要把这个单进程协议演练当多rank库API。
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    model = payload["model"]
    keys = sorted(model)
    files = {}
    pieces = [{key: model[key] for key in keys[::2]}, {key: model[key] for key in keys[1::2]}]
    for rank, piece in enumerate(pieces):
        path = directory / f"rank{rank}.pt"
        with path.open("wb") as stream:
            torch.save({"model": piece, "trainer": {k: v for k, v in payload.items() if k != "model"} if rank == 0 else {}}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if not complete:
            return  # 故意中断：没有 rank1 和 manifest，不得作为可恢复点。
    manifest = {"format": 1, "files": files, "model_keys": keys}
    pending = directory / "manifest.pending"
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, directory / "manifest.json")


def load_checkpoint(directory):
    """从路径directory读已发布两片，返回与snapshot同结构的训练状态字典。

    model是键->CPU张量(本例weight[2,3]/bias[2])映射，另有optimizer、scheduler、
    cursor、Torch/Python RNG等字段；片缺失/损坏、manifest缺失/版本或参数键不符
    时ValueError，未发布快照绝不作为恢复点。只读文件、不恢复进程RNG或模型。
    仅用于本实验自己生成的可信文件，weights_only=True限制反序列化范围。
    """
    directory = Path(directory)
    if not (directory / "manifest.json").exists():
        raise ValueError("checkpoint 未完整发布")
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["format"] != 1 or set(manifest["files"]) != {"rank0.pt", "rank1.pt"}:
        raise ValueError("不支持的 checkpoint 布局")
    model, trainer = {}, {}
    for name, digest in sorted(manifest["files"].items()):
        path = directory / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"分片缺失或损坏: {name}")
        piece = torch.load(path, weights_only=True, map_location="cpu")
        model.update(piece["model"])
        trainer.update(piece["trainer"])
    if sorted(model) != manifest["model_keys"]:
        raise ValueError("模型参数键不完整")
    return {"model": model, **trainer}


def make_training():
    """无入参创建CPU FP64 Linear(3,2)、Adam(lr=.02)和每3步乘.8的StepLR三元组。

    模型输入[*B,3]输出[*B,2]，weight[2,3]/bias[2]；初始化消耗Torch全局RNG，
    本函数不设seed也不训练，调用者若要复现须先设置/恢复RNG。
    """
    model = torch.nn.Linear(3, 2, dtype=torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=.02)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=.8)
    return model, optimizer, scheduler


def train_steps(model, optimizer, scheduler, cursor, steps):
    """九条固定数据；顺序由 Python RNG 洗牌，特征噪声由 Torch RNG 产生。

    有意同时用两套 RNG，恢复时只设 torch.manual_seed 并不足够。
    游标和当前排列也必须恢复，否则可能重复/跳过数据。
    model/optimizer/scheduler由make_training构造；steps为更新次数。
    cursor是可变字典：order为0～8的排列，position为下一样本索引(0～9)，
    step为已更新次数。本函数原地推进三种训练对象和cursor，返回长度steps的
    Python float loss列表。单样本x[3] -> prediction/target[2] -> 均方标量loss。
    """
    base = torch.arange(27, dtype=torch.float64).reshape(9, 3) / 27
    losses = []
    for _ in range(steps):
        if cursor["position"] == 9:
            random.shuffle(cursor["order"])
            cursor["position"] = 0
        index = cursor["order"][cursor["position"]]
        x = base[index] + .01 * torch.randn(3, dtype=torch.float64)
        target = torch.tensor([.5, -.5], dtype=torch.float64)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x) - target).square().mean()
        loss.backward()
        optimizer.step()
        scheduler.step()
        cursor["position"] += 1
        cursor["step"] += 1
        losses.append(float(loss.detach()))
    return losses


def snapshot(model, optimizer, scheduler, cursor):
    """复制训练对象与游标，返回独立payload，不写磁盘、不推进训练。

    model包含weight[2,3]/bias[2]；optimizer有Adam矩，scheduler有步数/LR；
    cursor含order/position/step；torch_rng为uint8状态向量，python_rng为状态元组。
    另记固定data_version/precision字符串供恢复校验；无AMP因而无scaler状态。
    """
    # deepcopy 防止异步写入前参数继续训练，快照被原地修改。
    return copy.deepcopy({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "scheduler": scheduler.state_dict(), "cursor": cursor,
                          "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                          "data_version": "fixed-nine-v1", "precision": "fp64-no-scaler"})


def restore(payload, restore_optimizer=True, restore_rng=True):
    """从snapshot/load得到的payload返回(model,optimizer,scheduler,cursor副本)。

    先新建Linear(3,2)再装权重和scheduler；两个开关默认均True，False专为
    故障对照而跳过Adam状态或两套RNG。restore_rng=True会改当前进程的全局
    Torch/Python RNG，且须在模型构造后恢复，不能让随机初始化再消耗恢复后的状态。
    数据版本不匹配时ValueError；不读写磁盘。
    """
    if payload["data_version"] != "fixed-nine-v1":
        raise ValueError("数据版本不匹配")
    model, optimizer, scheduler = make_training()
    model.load_state_dict(payload["model"])
    if restore_optimizer:
        optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    if restore_rng:
        torch.set_rng_state(payload["torch_rng"])
        random.setstate(payload["python_rng"])
    return model, optimizer, scheduler, copy.deepcopy(payload["cursor"])


def checkpoint_overhead(interval_s, save_s, mtbf_s, restore_s):
    """四个标量均以秒计，返回长期额外耗时/有效训练时间的无量纲近似float。

    interval_s为有效训练保存间隔，save_s为暴露的保存阻塞，mtbf_s为整个作业
    平均故障间隔(不是单卡)，三者须正；restore_s为非负恢复时长。
    C/I摊销保存，I/(2M)估随机故障平均重做半个间隔，R/M摊恢复；非法值报错。
    """
    if min(interval_s, save_s, mtbf_s) <= 0 or restore_s < 0:
        raise ValueError("间隔/保存/MTBF 须正，恢复时间非负")
    return save_s / interval_s + interval_s / (2 * mtbf_s) + restore_s / mtbf_s


def experiment():
    """无入参用seed47跑4步后保存，再对比连续7步与恢复7步的逐位loss/权重。

    另演练只写第一片、篡改第二片、漏Adam、漏RNG四种失败；只在临时目录写入，
    退出清理文件，但会设置全局seed与CPU线程数。返回字典含相同步数7、末步11、
    残片/损坏拒绝与缺状态分歧bool、最优间隔48.9898分钟；失败用断言暴露。
    """
    torch.set_num_threads(1)
    torch.manual_seed(47)
    random.seed(47)
    model, optimizer, scheduler = make_training()
    cursor = {"position": 0, "step": 0, "order": list(range(9))}
    train_steps(model, optimizer, scheduler, cursor, 4)
    payload = snapshot(model, optimizer, scheduler, cursor)
    # 跨过一次 shuffle 边界，验证恢复的不只是固定排列中的前几项。
    continuous = train_steps(model, optimizer, scheduler, cursor, 7)
    expected = copy.deepcopy(model.state_dict())
    with tempfile.TemporaryDirectory(prefix="training-restart-") as tmp:
        complete, partial = Path(tmp, "complete"), Path(tmp, "partial")
        publish_checkpoint(complete, payload)
        publish_checkpoint(partial, payload, complete=False)
        try:
            load_checkpoint(partial)
        except ValueError:
            partial_rejected = True
        else:
            raise AssertionError("未完成分片被错误发布")
        loaded = load_checkpoint(complete)
        restored = restore(loaded)
        resumed = train_steps(*restored, 7)
        assert resumed == continuous
        for key, value in restored[0].state_dict().items():
            assert torch.equal(value, expected[key])
        no_optimizer = restore(loaded, restore_optimizer=False)
        wrong = train_steps(*no_optimizer, 7)
        assert wrong != continuous
        no_rng = restore(loaded, restore_rng=False)
        assert train_steps(*no_rng, 7) != continuous
        # 完整 manifest 也不能让损坏文件静默通过。只改临时生成的分片。
        shard = complete / "rank1.pt"
        shard.write_bytes(shard.read_bytes() + b"corrupt")
        try:
            load_checkpoint(complete)
        except ValueError:
            corrupt_rejected = True
        else:
            raise AssertionError("损坏分片未被拒绝")
    optimum = math.sqrt(2 * 120 * 36000)
    center = checkpoint_overhead(optimum, 120, 36000, 60)
    assert center < checkpoint_overhead(optimum / 2, 120, 36000, 60)
    assert center < checkpoint_overhead(optimum * 2, 120, 36000, 60)
    return {"resumed_steps_bitwise_equal": len(resumed), "final_step": cursor["step"],
            "partial_rejected": partial_rejected, "corrupt_rejected": corrupt_rejected,
            "missing_optimizer_or_rng_diverges": True, "optimal_interval_minutes": optimum / 60,
            "scope": "单机模拟两片发布，CPU 真实训练恢复；无跨拓扑 reshard/AMP scaler"}


def main():
    """无自定义CLI参数，执行experiment并打印JSON，正常返回None；--help只显示用法。"""
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(experiment(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
