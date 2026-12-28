"""分组对称 INT4 打包与反量化；验证权重输出误差和 K/V 分组轴。

真正存储两个 4-bit 编码/byte；scale 为 float64/8 字节以便标准库数值对照，
不是声称实现 W4A16、AWQ 或 KIVI kernel。容量报告是序列化 payload 字节，
不含 Python 对象开销，也不拿此处反量化后的 float 矩阵乘宣称低位提速。
GPU 可融合 nibble unpack、scale 乘法与 GEMM/attention，需目标硬件实测。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import struct

from .attention import attend


@dataclass(frozen=True)
class Int4Matrix:
    shape: tuple[int, int]
    axis: int
    group_size: int
    packed: bytes
    scales: bytes

    @property
    def payload_bytes(self) -> int:
        return len(self.packed) + len(self.scales)


def _groups(rows: int, cols: int, axis: int, size: int) -> list[list[tuple[int, int]]]:
    """axis=0 沿时间/行分组，axis=1 沿特征/列分组；尾组不跨另一轴。"""
    if axis not in (0, 1) or size <= 0:
        raise ValueError("axis 只能为 0/1，group_size 必须为正")
    if axis == 0:
        return [[(i, j) for i in range(s, min(s + size, rows))]
                for j in range(cols) for s in range(0, rows, size)]
    return [[(i, j) for j in range(s, min(s + size, cols))]
            for i in range(rows) for s in range(0, cols, size)]


def quantize(matrix: list[list[float]], axis: int = 1, group_size: int = 8) -> Int4Matrix:
    """q=clip(round(x/scale),-7,7)，scale=max(abs(group))/7。

    对称范围不用 -8，零点编码为 8，因此一个 nibble 的有效码为 1..15。
    奇数元素最后高半字节补零，读取时按 shape 截断，不能误读成额外权重。
    """
    if not matrix or not matrix[0] or any(len(r) != len(matrix[0]) for r in matrix):
        raise ValueError("需要非空矩形矩阵")
    if any(not math.isfinite(x) for row in matrix for x in row):
        raise ValueError("不能量化 NaN/Inf")
    rows, cols = len(matrix), len(matrix[0])
    codes, scales = [], []
    for coords in _groups(rows, cols, axis, group_size):
        peak = max(abs(matrix[i][j]) for i, j in coords)
        scale = peak / 7 if peak else 1.0
        if scale == 0:
            raise ValueError("极小值导致 float64 scale 下溢；先调整数值尺度")
        scales.append(scale)
        codes.extend(max(-7, min(7, round(matrix[i][j] / scale))) + 8 for i, j in coords)
    packed = bytes(codes[i] | ((codes[i + 1] if i + 1 < len(codes) else 0) << 4)
                   for i in range(0, len(codes), 2))
    return Int4Matrix((rows, cols), axis, group_size, packed,
                      struct.pack("<" + "d" * len(scales), *scales))


def dequantize(q: Int4Matrix) -> list[list[float]]:
    rows, cols = q.shape
    groups = _groups(rows, cols, q.axis, q.group_size)
    if rows <= 0 or cols <= 0 or len(q.packed) != (rows * cols + 1) // 2 or len(q.scales) != 8 * len(groups):
        raise ValueError("量化 schema/payload 长度不匹配")
    scales = struct.unpack("<" + "d" * len(groups), q.scales)
    out = [[0.0] * cols for _ in range(rows)]
    offset = 0
    for coords, scale in zip(groups, scales):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale 必须为有限正数")
        for i, j in coords:
            code = (q.packed[offset // 2] >> (4 * (offset % 2))) & 15
            if code == 0:
                raise ValueError("遇到保留编码 0")
            out[i][j] = (code - 8) * scale
            offset += 1
    return out


def quantization_bound(matrix: list[list[float]], q: Int4Matrix) -> float:
    """逐组检查 |x-x_hat|<=scale/2；返回最大全局误差。"""
    restored = dequantize(q)
    groups = _groups(*q.shape, q.axis, q.group_size)
    scales = struct.unpack("<" + "d" * len(groups), q.scales)
    for coords, scale in zip(groups, scales):
        assert all(abs(matrix[i][j] - restored[i][j]) <= scale / 2 + 1e-12 for i, j in coords)
    return max(abs(x - y) for a, b in zip(matrix, restored) for x, y in zip(a, b))


def demo(case: str) -> dict:
    if case == "weights":
        weights = [[math.sin(i * 8 + j) for j in range(8)] for i in range(4)]
        x = [(-1) ** j * (j + 1) / 8 for j in range(8)]
        q = quantize(weights, axis=1, group_size=8)
        error = quantization_bound(weights, q)
        restored = dequantize(q)
        y = [sum(w * a for w, a in zip(row, x)) for row in weights]
        yq = [sum(w * a for w, a in zip(row, x)) for row in restored]
        output_error = max(abs(a - b) for a, b in zip(y, yq))
        bound = error * sum(abs(a) for a in x)
        assert output_error <= bound + 1e-12
        assert q.payload_bytes == 48  # 32 个 nibble=16B，加 4 个 float64 scale=32B。
        return {"int4_code_bytes": len(q.packed), "scale_bytes": len(q.scales),
                "payload_bytes": q.payload_bytes, "float64_reference_bytes": 256,
                "output_max_abs_error": output_error, "output_error_upper_bound": bound}
    if case == "kv":
        keys = [[math.sin(i + j * 2) * (j + 1) for j in range(8)] for i in range(16)]
        values = [[math.cos(i * 2 + j) for j in range(8)] for i in range(16)]
        residual = 2
        # 简化 KIVI 式轴选择：旧 K 每通道沿时间分组，旧 V 每 token 沿特征分组。
        # 最近 residual 行保持原样；没有实现在线 group flush 或生产低精度 kernel。
        kq = quantize(keys[:-residual], axis=0, group_size=8)
        vq = quantize(values[:-residual], axis=1, group_size=8)
        quantization_bound(keys[:-residual], kq)
        quantization_bound(values[:-residual], vq)
        kr = dequantize(kq) + keys[-residual:]
        vr = dequantize(vq) + values[-residual:]
        query = [.1] * 8
        ref, got = attend(query, keys, values), attend(query, kr, vr)
        err = max(abs(a - b) for a, b in zip(ref, got))
        payload = kq.payload_bytes + vq.payload_bytes + residual * 8 * 2 * 8
        assert kr[-2:] == keys[-2:] and vr[-2:] == values[-2:]
        assert err < .01 and payload < 16 * 8 * 2 * 8
        return {"K_axis": 0, "V_axis": 1, "exact_recent_tokens": residual,
                "serialized_payload_bytes": payload, "float64_reference_bytes": 2048,
                "attention_max_abs_error": err}
    raise ValueError(case)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["weights", "kv"], default="weights")
    print(json.dumps(demo(p.parse_args().case), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
