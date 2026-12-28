"""CPU 参考实现：分页 KV、GQA 在线分块 softmax、解析 roofline 与延迟口径。"""
import argparse
import heapq
import json
import math
import random
from dataclasses import asdict, dataclass


def positive_int(name, value):
    """校验名为 name 的标量是正 int（不把 bool 当整数）；成功 None，否则 ValueError。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须为正整数")


class PagedKV:
    """单层 KV：[token,kv_head,dim]；每个 sequence 有独占页，不做前缀共享。

    page_size 是每页槽数，num_pages 是总页数，kv_heads=Hkv，dim=D 为每头宽度。
    free 是空闲物理页号小根堆；tables:{seq:[物理页号,...]} 保存逻辑块顺序；
    lengths:{seq:T} 是有效 token 数。pages:{页号:[槽,...]} 的每个有效槽存
    (K:[Hkv,D],V:[Hkv,D]) 不可变元组，尾槽为 None。没有共享引用计数，
    release 可以直接回收本请求全部页；不能套用到多请求共享同页的缓存。
    """

    def __init__(self, page_size, num_pages, kv_heads, dim):
        """以四个正整数建立空页表/长度表及空闲堆，不创建任何 K/V 数据页。"""
        for name, value in locals().copy().items():
            if name != "self":
                positive_int(name, value)
        self.page_size, self.num_pages = page_size, num_pages
        self.kv_heads, self.dim = kv_heads, dim
        self.free = list(range(num_pages))
        self.pages = {}
        self.tables = {}
        self.lengths = {}

    def _validate_head_matrix(self, matrix, heads):
        """检查单 token 的 matrix:[heads,self.dim] 数值列表且所有元素有限；不变更输入。"""
        if len(matrix) != heads or any(len(row) != self.dim for row in matrix):
            raise ValueError("head/dim 形状不匹配")
        if any(not math.isfinite(x) for row in matrix for x in row):
            raise ValueError("KV/Q 必须为有限数值")

    def append(self, seq, keys, values):
        """给 seq 追加 N 个位置，keys/values 均为 [N,Hkv,D] 数值列表，N>0。

        整个 append 先检查容量/形状；ValueError 或 MemoryError 时不修改
        页表或已有 token。新 seq 自动创建，旧 seq 可继续追加；成功复制输入
        为元组并更新长度，返回 None。这里仅追加已经算好的 K/V，不投影 token。
        """
        if len(keys) != len(values) or not keys:
            raise ValueError("K/V token 数必须相等且非空")
        for k, v in zip(keys, values):
            self._validate_head_matrix(k, self.kv_heads)
            self._validate_head_matrix(v, self.kv_heads)
        old = self.lengths.get(seq, 0)
        existing = self.tables.get(seq, [])
        total = old + len(keys)
        # ceil(total/page_size) 是目标逻辑页数；扣掉已有页，尾页空槽先被填满。
        needed = (total + self.page_size - 1) // self.page_size - len(existing)
        if needed > len(self.free):
            raise MemoryError("KV 页耗尽：本次 append 未产生部分写入")
        table = self.tables.setdefault(seq, [])
        for _ in range(needed):
            page_id = heapq.heappop(self.free)
            self.pages[page_id] = [None] * self.page_size
            table.append(page_id)
        for i, (k, v) in enumerate(zip(keys, values), start=old):
            # i 是绝对 token 位置：i//页长查逻辑页，再 i%页长定位物理页内槽。
            # A、B 交错申请时 table 可为 [0,2,3]，不能用 i//页长直接当物理页号。
            page_id = table[i // self.page_size]
            # 拷贝输入，避免调用者修改列表污染缓存。
            self.pages[page_id][i % self.page_size] = (
                tuple(tuple(row) for row in k), tuple(tuple(row) for row in v))
        self.lengths[seq] = total

    def blocks(self, seq):
        """按 seq 的逻辑块顺序 yield (start,有效槽列表)，未知 seq 抛 KeyError。

        start 是此块首 token 的绝对位置；列表长≤page_size，每槽是
        (K:[Hkv,D],V:[Hkv,D])。只暴露 length 范围，末页 None 不参与 softmax；
        本函数是生成器，调用本身不产生结果列表，也不修改页表。
        """
        length = self.lengths[seq]
        for logical, page_id in enumerate(self.tables[seq]):
            start = logical * self.page_size
            yield start, self.pages[page_id][:min(self.page_size, length - start)]

    def release(self, seq):
        """删除 seq 的页表/长度及独占数据页，把页号放回空闲堆；重复释放抛 KeyError。"""
        table = self.tables.pop(seq)  # 未知/重复释放抛 KeyError。
        self.lengths.pop(seq)
        for page_id in table:
            del self.pages[page_id]
            heapq.heappush(self.free, page_id)

    def stats(self):
        """返回 live_tokens、allocated_slots、slack_slots、free_pages 四个整数。

        slots 的单位是 token 槽而非字节：占3页且页长3便有9槽，8个有效
        token 留1个尾部空槽；不统计 Python/页表元数据开销，也不修改状态。
        """
        live = sum(self.lengths.values())
        slots = len(self.pages) * self.page_size
        return {"live_tokens": live, "allocated_slots": slots,
                "slack_slots": slots - live, "free_pages": len(self.free)}

    def attend(self, seq, query, position):
        """用 query:[Hq,D] 读取 seq 的分页 KV，返回 [Hq,D] float 列表。

        这是单位置、单层注意力，无 batch 轴；position 是已缓存 token 的
        绝对位置（含当前），可见 j≤position。Hq>0 且须整除成 Hkv 组，
        Hq/Hkv 个连续 Q 头共读一份 KV。例如 Hq=4/Hkv=2，头0/1用KV0，
        头2/3用KV1，不能写 h%Hkv 交错映射；各 Q 头仍有独立概率分布。
        query 元素须有限，缓存/形状/位置无效报错；只读取、不追加 K/V。
        """
        if seq not in self.lengths:
            raise KeyError(seq)
        if (isinstance(position, bool) or not isinstance(position, int)
                or not 0 <= position < self.lengths[seq]):
            raise ValueError("position 必须是有效的缓存绝对位置")
        hq = len(query)
        positive_int("query_heads", hq)
        if hq % self.kv_heads:
            raise ValueError("query_heads 必须是 kv_heads 的整数倍")
        self._validate_head_matrix(query, hq)
        outputs = []
        group = hq // self.kv_heads
        for h, q in enumerate(query):
            kh = h // group
            maximum, denominator = -math.inf, 0.0
            numerator = [0.0] * self.dim
            for start, block in self.blocks(seq):
                if start > position:
                    break
                visible = block[:position - start + 1]
                # visible 长 Ti，选出共享 KV 头 kh 后是 [Ti,D]；与 q:[D] 点积
                # 沿特征 D 求和得 scores:[Ti]，归一化沿 token 而非沿 head。
                scores = [sum(a * b for a, b in zip(q, k[kh])) / math.sqrt(self.dim)
                          for k, _ in visible]
                new_max = max(maximum, max(scores))
                correction = math.exp(maximum - new_max)  # 第一个块 exp(-inf)=0。
                weights = [math.exp(s - new_max) for s in scores]
                # maximum 是旧块的尺度；必须把旧分子[D]和分母标量都乘 correction，
                # 才能加到以 new_max 为基准的新概率质量，最后只归一化一次。
                denominator = correction * denominator + sum(weights)
                numerator = [correction * old + sum(w * token[1][kh][d]
                             for w, token in zip(weights, visible))
                             for d, old in enumerate(numerator)]
                maximum = new_max
            outputs.append([x / denominator for x in numerator])
        return outputs


def dense_attention(query, keys, values, position):
    """朴素独立 oracle：一次性建立完整可见分数向量、一次 softmax。

    query:[Hq,D]，keys/values:[T,Hkv,D] 为有限数值列表，T>0，Hq 是 Hkv
    的正整数倍；position 为 0..T-1 的绝对位置，返回 [Hq,D] 列表。
    每头的 scores/weights 仅长 position+1，输入不修改；共享输入校验，
    不复用分页/在线归约算法，以便抓出页映射或归一化错误，非法输入报错。
    """
    if not keys or len(keys) != len(values):
        raise ValueError("K/V 必须非空且等长")
    kvh, dim = len(keys[0]), len(keys[0][0])
    # 共用输入校验，不复用分块/页表/softmax 算法。
    validator = PagedKV(1, 1, kvh, dim)
    if not query or len(query) % kvh:
        raise ValueError("GQA 头数不匹配")
    validator._validate_head_matrix(query, len(query))
    for k, v in zip(keys, values):
        validator._validate_head_matrix(k, kvh)
        validator._validate_head_matrix(v, kvh)
    if isinstance(position, bool) or not isinstance(position, int) or not 0 <= position < len(keys):
        raise ValueError("position 越界")
    result = []
    for h, q in enumerate(query):
        kh = h // (len(query) // kvh)
        scores = [sum(q[d] * k[kh][d] for d in range(dim)) / math.sqrt(dim)
                  for k in keys[:position + 1]]
        maximum = max(scores)
        weights = [math.exp(s - maximum) for s in scores]
        normalizer = sum(weights)
        # values 可长 T，但 weights 只有可见前缀长；zip 只读取相同前缀，
        # 因而后面故意放极大 V 的测试也不能改变过去 position 的结果。
        result.append([sum(w * v[kh][d] for w, v in zip(weights, values)) / normalizer
                       for d in range(dim)])
    return result


@dataclass(frozen=True)
class Model:
    """Roofline 的配置标量，不持有权重张量或执行模型。

    params 是全模型 dense 参数总数，layers 是层数；query_heads=Hq、
    kv_heads=Hkv、dim=D 为每头宽度，element_bytes 是权重/KV 每元素字节数。
    默认 7B、32 层、32 个Q头/8个KV头、128维、2 B；GQA 改 KV 容量而
    参数总数仍按传入 params 固定，这是一项显式的解析简化。
    """
    params: int = 7_000_000_000
    layers: int = 32
    query_heads: int = 32
    kv_heads: int = 8
    dim: int = 128
    element_bytes: int = 2

    def validate(self):
        """检查所有配置为正整数且 Hq 是 Hkv 整数倍；成功 None，否则 ValueError。"""
        for name, value in asdict(self).items():
            positive_int(name, value)
        if self.query_heads % self.kv_heads:
            raise ValueError("query_heads 必须被 kv_heads 整除")

    @property
    def kv_bytes_per_token(self):
        """返回单 token 跨全部层的 KV 字节数：K/V两份×层×KV头×头宽×元素字节。"""
        return 2 * self.layers * self.kv_heads * self.dim * self.element_bytes


def roofline(model, batch=1, prompt=2048, old_context=2048,
             tflops=100.0, bandwidth_gbs=1000.0):
    """单设备、一次权重读取、理想 GQA KV 复用的乐观解析下界，非耗时预测。

    model 为 Model；batch=B、prompt=S、old_context=C 都是正整数 token
    计数（B 为请求数）。tflops 单位 10**12 FLOP/s，bandwidth_gbs 是
    十进制 10**9 B/s，不是 GiB/s。prefill 同时消费 [B,S] 提示，decode
    每请求消费1项、读取旧 C 加当前1项历史；Q/KV 实际布局由 PagedKV 演示。
    返回字典含全层每token字节、resident_kv_bytes（仅B*C份旧历史），以及 prefill/decode
    两个阶段字典（FLOP、理想HBM字节、算术强度、计算/访存毫秒和较大下界）。
    配置/速率无效抛 ValueError；不测时、不分配设备、不修改 model。
    """
    model.validate()
    for name, value in (("batch", batch), ("prompt", prompt), ("old_context", old_context)):
        positive_int(name, value)
    if not all(math.isfinite(x) and x > 0 for x in (tflops, bandwidth_gbs)):
        raise ValueError("TFLOP/s 与 GB/s 必须有限且 >0")
    m = model
    weights = m.params * m.element_bytes
    kv = m.kv_bytes_per_token
    # GEMM 的 multiply+add=2 FLOP；不包括 softmax、norm、激活函数等。
    # 每个可见query-key对需QK点积及概率乘V，各2*D FLOP，合为4*D；
    # prefill每条有S(S+1)/2对，decode每个Q头只有当前query的C+1对。
    prefill_flops = (2 * m.params * batch * prompt
                     + 4 * m.layers * m.query_heads * m.dim * batch * prompt * (prompt + 1) // 2)
    decode_flops = 2 * m.params * batch + 4 * m.layers * m.query_heads * m.dim * batch * (old_context + 1)

    def bound(flops, traffic):
        """把 FLOP/字节标量按闭包给定算力/带宽换算为 ms，返回两下界及强度字典。"""
        compute_ms = flops / (tflops * 1e12) * 1000
        memory_ms = traffic / (bandwidth_gbs * 1e9) * 1000
        return {"flops": flops, "ideal_hbm_bytes": traffic,
                "arithmetic_intensity_flop_per_byte": flops / traffic,
                "compute_ms": compute_ms, "memory_ms": memory_ms,
                "lower_bound_ms": max(compute_ms, memory_ms),
                "limiting_bound": "compute" if compute_ms >= memory_ms else "memory"}

    # prefill最少写B*S份KV；decode最少读B*C份旧KV再写B份当前KV。
    # 当前KV假定片上复用，两阶段各读一次权重，未计中间激活/重复读等流量。
    return {"kv_bytes_per_token_all_layers": kv,
            "resident_kv_bytes": kv * batch * old_context,
            "prefill": bound(prefill_flops, weights + kv * batch * prompt),
            "decode": bound(decode_flops, weights + kv * batch * (old_context + 1)),
            "hardware_assumption": {"tflops": tflops, "bandwidth_GBps": bandwidth_gbs},
            "scope": "乐观下界；无排队/网络/采样/通信；prefill 理想三角计算和最小 KV 写入"}


def latency_metrics(arrival_ms, emitted_ms):
    """将一个请求的绝对毫秒时间转为 ttft_ms/tpot_ms/e2e_ms 字典。

    arrival_ms 为标量，emitted_ms 为 N>0 个有效 token 完成时刻的列表，
    须同一时钟、有限、非递减且不早于到达；否则 ValueError。TPOT=(末-首)
    /(N-1)，单 token 为 None 而非 0，如 10/[35,43,55] 得 25/10/45 ms。
    不测真实网络或排队，输入不变，调用者负责说明客户端还是引擎内端点。
    """
    if not emitted_ms or not all(math.isfinite(x) for x in [arrival_ms, *emitted_ms]):
        raise ValueError("需要有限的到达/输出时间")
    if emitted_ms[0] < arrival_ms or any(b < a for a, b in zip(emitted_ms, emitted_ms[1:])):
        raise ValueError("时间戳必须单调且输出不早于到达")
    return {"ttft_ms": emitted_ms[0] - arrival_ms,
            "tpot_ms": ((emitted_ms[-1] - emitted_ms[0]) / (len(emitted_ms) - 1)
                        if len(emitted_ms) > 1 else None),
            "e2e_ms": emitted_ms[-1] - arrival_ms}


def fixture(seed=7, tokens=7, kv_heads=2, dim=3, query_heads=4):
    """用局部 RNG 产生均匀 [-1,1] 的 (Q,K,V) 列表，不污染全局随机态。

    正整数 tokens=T、kv_heads=Hkv、dim=D、query_heads=Hq 分别给出
    Q:[Hq,D]、K/V:[T,Hkv,D]，默认 [4,3] 与两份 [7,2,3]；seed 可重复。
    此工具只造数，不检查 GQA 可整除性，约束在注意力入口验证。
    """
    rng = random.Random(seed)

    def matrix(heads):
        """从闭包 RNG 抽取 [heads,dim] float 列表；每次调用推进同一局部随机序列。"""
        return [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(heads)]

    return matrix(query_heads), [matrix(kv_heads) for _ in range(tokens)], [matrix(kv_heads) for _ in range(tokens)]


def demo(page_size=3):
    """用默认 fixture 的 7-token A 和 1-token B 检查交错分页与 dense 等价。

    page_size 为正整数，固定16页、Hkv=2/D=3/Hq=4；A先写一块、B插入、
    再续写 A，使默认 A 页表 [0,2,3] 非连续。返回字典包含释放前页表副本/
    槽统计、释放B后统计、最大误差标量和首Q头输出 [3]，还带 seed/page_size。
    断言误差<1e-12；只变更局部缓存，不打印或做硬件计时。
    """
    query, keys, values = fixture()
    cache = PagedKV(page_size, 16, 2, 3)
    # 故意交错申请，形成非连续物理页；B 请求只占1页。
    cache.append("A", keys[:page_size], values[:page_size])
    cache.append("B", keys[:1], values[:1])
    if page_size < len(keys):
        cache.append("A", keys[page_size:], values[page_size:])
    out = cache.attend("A", query, 6)
    ref = dense_attention(query, keys, values, 6)
    error = max(abs(a - b) for x, y in zip(out, ref) for a, b in zip(x, y))
    assert error < 1e-12
    before = {"tables": {k: v[:] for k, v in cache.tables.items()}, **cache.stats()}
    cache.release("B")
    return {"seed": 7, "page_size": page_size, "before_release": before,
            "after_release": cache.stats(), "max_absolute_error": error,
            "first_query_head_output": out[0]}


def main():
    """解析页长/batch/KV头参数，打印分页、Roofline 与合成延迟三组 JSON。

    无显式函数参数，正常返回 None；默认合成时间 10/[35,43,55] ms，
    不是本次程序耗时。ValueError 转成 argparse 错误，不产生模型下载/文件写入。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page-size", type=int, default=3)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--kv-heads", type=int, default=8)
    args = parser.parse_args()
    try:
        result = {"paged_attention": demo(args.page_size),
                  "roofline": roofline(Model(kv_heads=args.kv_heads), batch=args.batch),
                  "synthetic_timestamp_example": latency_metrics(10, [35, 43, 55])}
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
