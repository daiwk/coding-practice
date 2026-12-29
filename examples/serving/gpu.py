"""真实 PyTorch 张量后端；冷导入仅用标准库，调用时才加载可选 PyTorch。

调度与坐标遍历仍由 CPU Python 控制；无自定义 INT4/分页内核或性能承诺。
"""
from collections import defaultdict
from functools import wraps
import struct

from .scheduler import Job, simulate
from .quantization import _groups, quantize, dequantize


def _inference_mode(function):
    """延迟导入torch的推理装饰器；保持函数签名，不让冷导入触发可选依赖警告。"""
    @wraps(function)
    def call(*args, **kwargs):
        import torch
        with torch.inference_mode():
            return function(*args, **kwargs)
    return call


@_inference_mode
def scheduled_demo(device="cuda"):
    """设备字符串 -> JSON 字典；用现有调度器 actions 驱动真实 TinyLM。

    按(C,N)桶批处理，C为旧KV长度，N为本轮片长，免去padding；tokens[B,N]
    -> logits[B,N,256]和每层KV[B,1,C+N,16]。逐动作与无缓存单请求完整前缀
    logits对拍，逐请求核对greedy token。到达/页池/毫秒仍是合成控制计划，
    不输出GPU延迟；完成立即删除对应GPU缓存。随机小模型不代表语言能力。
    """
    import torch
    from llm_lab.common import device_for
    from llm_lab.model import ModelConfig, TinyLM

    dev = device_for(device)
    dev = torch.empty(0, device=dev).device
    torch.manual_seed(42)
    model = TinyLM(ModelConfig(dim=32, layers=1, heads=2, kv_heads=1,
                               hidden_dim=64, attention="manual")).to(dev).eval()
    assert all(p.device == dev for p in model.parameters())
    jobs = [Job("short", 0, 4, 2), Job("long", 0, 4, 6), Job("late", 2, 6, 2)]
    plan = simulate(jobs, slots=2, chunk=2, token_budget=4)
    prompts = {j.name: torch.arange(32, 32+j.prompt, device=dev)[None] for j in jobs}
    by_name = {j.name: j for j in jobs}
    caches, consumed, generated, completed = {}, {}, defaultdict(list), {}
    trace, max_error, max_batch = [], 0., 0
    for iteration, tick in enumerate(plan["trace"]):
        buckets = defaultdict(list)
        for name, kind, n in tick["actions"]:
            c = consumed.get(name, 0)
            tokens = (prompts[name][:, c:c+n] if kind == "prefill" else
                      torch.tensor([[generated[name][-1]]], device=dev))
            buckets[(c, n)].append((name, tokens))
        for (c, n), rows in buckets.items():
            names = [name for name, _ in rows]
            inputs = torch.cat([t for _, t in rows])
            cache = None if c == 0 else [tuple(torch.cat([caches[name][layer][kv] for name in names])
                                                   for kv in range(2)) for layer in range(1)]
            logits, new_cache = model(inputs, cache, use_cache=True)
            assert logits.device == inputs.device == dev
            assert all(t.device == dev for pair in new_cache for t in pair)
            max_batch = max(max_batch, len(rows))
            trace.append({"iteration": iteration, "names": names, "input_shape": list(inputs.shape),
                          "cache_shape": list(new_cache[0][0].shape), "device": str(logits.device)})
            for i, name in enumerate(names):
                # 参考不读取增量缓存，重新计算完整前缀。
                prefix = torch.cat((prompts[name], torch.tensor([generated[name]], device=dev,
                                                                 dtype=torch.long)), dim=1)[:, :c+n]
                ref, _ = model(prefix)
                torch.testing.assert_close(logits[i:i+1], ref[:, -n:], atol=2e-6, rtol=2e-4)
                max_error = max(max_error, (logits[i:i+1]-ref[:, -n:]).abs().max().item())
                caches[name] = [tuple(t[i:i+1].clone() for t in pair) for pair in new_cache]
                consumed[name] = c+n
                if c+n >= by_name[name].prompt:
                    token = logits[i, -1].argmax().item()
                    assert token == ref[0, -1].argmax().item()
                    generated[name].append(token)
                    if len(generated[name]) == by_name[name].output:
                        completed[name] = generated[name].copy()
                        del caches[name]
    # 第二份逐条完整生成参考，检查每个请求的整个输出序列。
    for job in jobs:
        prefix, ref_tokens = prompts[job.name], []
        for _ in range(job.output):
            logits, _ = model(prefix)
            token = logits[:, -1].argmax(-1, keepdim=True)
            ref_tokens.append(token.item())
            prefix = torch.cat((prefix, token), dim=1)
        assert completed[job.name] == ref_tokens
    assert not caches and max_batch >= 2
    return {"device": str(dev), "model_device": str(next(model.parameters()).device),
            "tokens_identical": True, "completed": completed, "max_logit_error": max_error,
            "max_batch": max_batch, "live_request_caches": len(caches), "trace": trace,
            "scope": f"{dev.type}真实批推理与KV复用；CPU合成到达/调度/页账本，不是GPU页分配或延迟基准"}


def tensor_int4(matrix, axis=1, group_size=8):
    """浮点[R,C] -> (uint8[ceil(R*C/2)], scales[G], restored[R,C])，均同设备。

    编码遍历与标准库quantize一致，q∈[-7,7]加8存nibble；奇数尾高位0。
    CPU仅生成坐标组；amax/round/clamp/位打包/拆包/反量化在matrix.device。
    每组独立检查半scale误差界；本函数为教学小矩阵，不是融合量化内核。
    """
    import torch

    if matrix.ndim != 2 or not matrix.numel() or not matrix.is_floating_point() or not torch.isfinite(matrix).all():
        raise ValueError("需要非空有限浮点二维张量")
    codes, scales = [], []
    groups = _groups(*matrix.shape, axis, group_size)
    for coords in groups:
        idx = tuple(torch.tensor(a, device=matrix.device) for a in zip(*coords))
        values = matrix[idx]
        peak = values.abs().amax()
        scale = torch.where(peak == 0, torch.ones_like(peak), peak/7)
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError("scale 下溢/非有限；请调整数值尺度")
        scales.append(scale)
        codes.append((values/scale).round().clamp(-7, 7).to(torch.uint8)+8)
    codes, scales = torch.cat(codes), torch.stack(scales)
    if codes.numel() % 2:
        codes = torch.cat((codes, codes.new_zeros(1)))
    packed = codes[::2] | (codes[1::2] << 4)
    decoded = torch.stack((packed & 15, packed >> 4), dim=1).flatten()[:matrix.numel()]
    restored, offset = torch.empty_like(matrix), 0
    for coords, scale in zip(groups, scales):
        idx = tuple(torch.tensor(a, device=matrix.device) for a in zip(*coords))
        restored[idx] = (decoded[offset:offset+len(coords)].to(matrix.dtype)-8)*scale
        assert ((restored[idx]-matrix[idx]).abs() <= scale/2+1e-12).all()
        offset += len(coords)
    assert all(t.device == matrix.device for t in (packed, scales, restored))
    return packed, scales, restored


@_inference_mode
def quantized_demo(case="weights", device="cuda"):
    """weights/kv与设备 -> JSON。FP64张量输入、打包、反量化和读出均在设备。

    独立标准库CPU参考额外核对每个编码字节、scale及反量化值；不计作GPU计算。
    W[4,8]@x[8]->y[4]；KV[16,8]旧14行INT4，末2行原精度，Q[8]读O[8]。
    """
    import torch
    from llm_lab.common import device_for

    dev = device_for(device)
    dev = torch.empty(0, device=dev).device
    def checked(x, axis):
        packed, scales, restored = tensor_int4(x, axis)
        cpu = quantize(x.cpu().tolist(), axis=axis)
        assert bytes(packed.cpu().tolist()) == cpu.packed
        torch.testing.assert_close(scales, torch.tensor(struct.unpack('<'+'d'*len(scales), cpu.scales),
                                                        device=dev, dtype=x.dtype), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(restored, torch.tensor(dequantize(cpu), device=dev, dtype=x.dtype),
                                   atol=1e-12, rtol=1e-12)
        return packed, scales, restored
    if case == "weights":
        w = torch.arange(32, device=dev, dtype=torch.float64).sin().reshape(4, 8)
        x = torch.arange(1, 9, device=dev, dtype=w.dtype)/8 * torch.tensor([1., -1.]*4, device=dev)
        packed, scales, restored = checked(w, 1)
        reference, output = w@x, restored@x
        assert reference.device == output.device == packed.device == scales.device == dev
        error = (reference-output).abs().max().item()
        bound = (w-restored).abs().max().item()*x.abs().sum().item()
        assert error <= bound+1e-12
        result = {"packed_shape": list(packed.shape), "scale_shape": list(scales.shape),
                  "packed_device": str(packed.device), "output_device": str(output.device),
                  "payload_bytes": packed.numel()+scales.numel()*8,
                  "output_max_abs_error": error, "output_error_upper_bound": bound}
    elif case == "kv":
        i = torch.arange(16, device=dev, dtype=torch.float64)[:, None]
        j = torch.arange(8, device=dev, dtype=torch.float64)[None]
        k, v = (i+2*j).sin()*(j+1), (2*i+j).cos()
        pk, sk, kr = checked(k[:-2], 0)
        pv, sv, vr = checked(v[:-2], 1)
        kr, vr = torch.cat((kr, k[-2:])), torch.cat((vr, v[-2:]))
        q = torch.full((8,), .1, device=dev, dtype=k.dtype)
        attend = lambda a, b: (q@a.T/(8**.5)).softmax(-1)@b
        reference, output = attend(k, v), attend(kr, vr)
        assert reference.device == output.device == pk.device == pv.device == dev
        error = (reference-output).abs().max().item()
        assert error < .01 and torch.equal(kr[-2:], k[-2:]) and torch.equal(vr[-2:], v[-2:])
        result = {"K_axis": 0, "V_axis": 1, "exact_recent_tokens": 2,
                  "packed_device": str(pk.device), "output_device": str(output.device),
                  "attention_max_abs_error": error,
                  "payload_bytes": pk.numel()+pv.numel()+8*(sk.numel()+sv.numel())+256}
    else:
        raise ValueError(case)
    return dict(result, device=str(dev), tensor_computation_device=str(dev),
                packing_reference="CPU stdlib bytes/scales/dequantization passed",
                scope=f"{dev.type}量化/位打包/反量化/浮点读出；CPU坐标遍历与独立参考；无自定义低比特内核加速")
