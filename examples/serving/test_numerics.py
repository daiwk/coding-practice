"""数值核心：对照整段算法、枚举概率和完整排序，故意构造错误实现的反例。"""
from dataclasses import replace
import itertools
import math
import random
import struct
import unittest

from . import attention as a
from . import quantization as q
from . import speculative as s
from . import topk as t


class AttentionTests(unittest.TestCase):
    """用同形数值参照检验注意力；各测试正常返回 None，不把误差测试当测速。"""
    def test_chunk_boundaries_and_empty_chunk(self):
        """把6-token输入在每个边界切两块并插空块，要求输出[6,4]与整段误差<1e-12。"""
        tokens = [1, 4, 2, 8, 3, 9]
        for cut in range(len(tokens) + 1):
            with self.subTest(cut=cut):
                cache = a.IncrementalAttention()
                actual = cache.push(tokens[:cut]) + cache.push([]) + cache.push(tokens[cut:])
                self.assertLess(a.max_error(actual, a.full_attention(tokens)), 1e-12)

    def test_ring_windows_wrap_with_absolute_position(self):
        """17个位置扫窗口1/3/20，既核对窗口数值，又核对物理槽上限与逻辑位置不回绕。"""
        tokens = list(range(17))
        for window in (1, 3, 20):
            cache = a.IncrementalAttention(window)
            self.assertLess(a.max_error(cache.push(tokens), a.full_attention(tokens, window)), 1e-12)
            self.assertEqual(len(cache.slots), min(window, 17))
            self.assertEqual(cache.position, 17)

    def test_split_all_sizes_nondivisible_and_large_logits(self):
        """用K:[7,1]/V:[7,2]和大logits扫分段1/2/3/7/10，验证尾段及稳定归并。"""
        keys = [[float(i * 100)] for i in range(7)]
        values = [[float(i), -float(i)] for i in range(7)]
        ref = a.attend([10.0], keys, values)
        for split in (1, 2, 3, 7, 10):
            self.assertLess(a.max_error([a.split_decode([10.0], keys, values, split)], [ref]), 1e-12)

    def test_local_average_is_wrong(self):
        """确认内置3行KV反例中局部输出均值与dense差>1，避免测试只覆盖正确路径。"""
        out = a.demo("split")
        self.assertGreater(abs(out["wrong_local_average"][0] - out["dense"][0]), 1)

    def test_fork_isolation_and_empty_branch(self):
        """2-token前缀接空/1项/2项候选，分别对拍独立前缀输出并确认串读反例出错。"""
        prefix, branches = [1, 2], [[], [3], [8, 9]]
        result = a.fork_attention(prefix, branches)
        for actual, branch in zip(result, branches):
            self.assertLess(a.max_error(actual, a.full_attention(prefix + branch)[2:]), 1e-12)
        self.assertGreater(a.demo("fork")["triangular_mask_leak_error"], .1)

    def test_invalid_shapes_and_windows(self):
        """空Q/KV、错特征维、非正窗口/分段及错形误差比较都须明确抛ValueError。"""
        for args in (([], [[1]], [[1]]), ([1], [], []), ([1], [[1, 2]], [[1]]),
                     ([1], [[1]], [[], []])):
            with self.assertRaises(ValueError):
                a.attend(*args)
        for w in (0, -1):
            with self.assertRaises(ValueError):
                a.IncrementalAttention(w)
        with self.assertRaises(ValueError):
            a.split_decode([1], [[1]], [[1]], 0)
        with self.assertRaises(ValueError):
            a.max_error([[1]], [])


class QuantizationTests(unittest.TestCase):
    """检验真实INT4字节布局、轴选择及误差界；构造损坏包确保解码拒绝。"""
    def test_zero_group_and_odd_nibbles(self):
        """3个零元素需2个编码字节，尾高半字节不能被当成第4个有效元素。"""
        packed = q.quantize([[0.0, 0.0, 0.0]], group_size=2)
        self.assertEqual(len(packed.packed), 2)
        self.assertEqual(q.dequantize(packed), [[0, 0, 0]])

    def test_both_axes_partial_groups(self):
        """对[7,5]矩阵扫两种轴/三种组长，要求35个nibble占18B并逐组守半格误差界。"""
        matrix = [[math.sin(i * 5 + j) for j in range(5)] for i in range(7)]
        for axis, group in itertools.product((0, 1), (1, 2, 8)):
            with self.subTest(axis=axis, group=group):
                encoded = q.quantize(matrix, axis, group)
                self.assertLess(q.quantization_bound(matrix, encoded), .08)
                self.assertEqual(len(encoded.packed), 18)

    def test_axis_is_not_interchangeable(self):
        """[3,2]中小通道旁有100异常尺度，逐token会抹零小值，逐通道仍能保留。"""
        matrix = [[1., 100.], [2., 100.], [3., 100.]]
        channel = q.dequantize(q.quantize(matrix, 0, 3))
        token = q.dequantize(q.quantize(matrix, 1, 2))
        self.assertNotEqual(channel, token)
        self.assertEqual(token[0][0], 0)
        self.assertGreater(channel[0][0], .5)

    def test_corrupt_schema_and_scale_rejected(self):
        """替换两元素编码包的长度/负scale/保留码，要求反量化逐一拒绝而非静默读错。"""
        encoded = q.quantize([[1., -1.]])
        for bad in (replace(encoded, scales=b""), replace(encoded, packed=b""),
                    replace(encoded, scales=struct.pack("<d", -1.)),
                    replace(encoded, packed=b"\x00")):
            with self.assertRaises(ValueError):
                q.dequantize(bad)

    def test_bad_matrix_rejected(self):
        """空/参差/非有限矩阵和axis=2均须在编码前报ValueError。"""
        for matrix in ([], [[]], [[1], [1, 2]], [[float("nan")]], [[float("inf")]]):
            with self.assertRaises(ValueError):
                q.quantize(matrix)
        with self.assertRaises(ValueError):
            q.quantize([[1]], axis=2)

    def test_output_bound_and_recent_rows(self):
        """核对W:[4,8]乘法误差上界，以及KV保留2行后的608B payload与<0.01读出误差。"""
        weights, kv = q.demo("weights"), q.demo("kv")
        self.assertLessEqual(weights["output_max_abs_error"], weights["output_error_upper_bound"])
        self.assertEqual(kv["serialized_payload_bytes"], 608)
        self.assertLess(kv["attention_max_abs_error"], .01)


class SpeculativeTests(unittest.TestCase):
    """以概率枚举和固定种子验证接受/补采样，不要求与另一RNG路径逐token相同。"""
    def test_exact_law_including_disjoint_support(self):
        """对相同/部分重叠/不相交支持分布逐词表核对交付律=p，包括q(x)=0的词。"""
        for p, d in (([.2, .8], [.7, .3]), ([1., 0.], [0., 1.]),
                     ([.3, .7], [.3, .7]), ([0., .5, .5], [.9, .1, 0.])):
            for actual, expected in zip(s.first_token_law(p, d), p):
                self.assertAlmostEqual(actual, expected, places=12)

    def test_equal_draft_accepts_k_plus_bonus(self):
        """草稿=目标时20项应全接受，k=3每轮加bonus，恰好5轮验证。"""
        output, stats = s.speculative_generate(20, 3, random.Random(3), s.TARGET, s.TARGET)
        self.assertEqual(len(output), 20)
        self.assertEqual(stats["target_validation_rounds"], 5)
        self.assertEqual(stats["rejected_rounds"], 0)

    def test_rejection_discards_suffix(self):
        """目标永远0/草稿永远1时五轮各补一个0，不得泄漏任何已拒路径的后缀。"""
        # target 永远输出 0、draft 永远输出 1，所有草稿必须拒绝，不能泄漏后缀。
        target, draft = [[1., 0.], [1., 0.]], [[0., 1.], [0., 1.]]
        output, stats = s.speculative_generate(5, 3, random.Random(4), target, draft)
        self.assertEqual(output, [0] * 5)
        self.assertEqual(stats["target_validation_rounds"], 5)
        self.assertEqual(stats["accepted_draft_tokens"], 0)

    def test_joint_distribution_seeded(self):
        """复跑seed=17的12000条双token样本，要求九种联合概率最大误差<0.02。"""
        # 两步联合分布会抓住“拒绝后仍使用旧前缀分布”这类首 token 测试漏掉的问题。
        self.assertLess(s.demo()["seeded_joint_distribution_max_error"], .02)

    def test_zero_length_and_invalid_probabilities(self):
        """零输出允许[]；非法概率、p=q却补采样、草稿长0则须报错。"""
        self.assertEqual(s.speculative_generate(0, 2, random.Random(0))[0], [])
        for p in ([], [.2, .2], [-.1, 1.1], [float("nan"), 1.]):
            with self.assertRaises(ValueError):
                s.validate(p)
        with self.assertRaises(ValueError):
            s.residual_distribution([1., 0.], [1., 0.])
        with self.assertRaises(ValueError):
            s.speculative_generate(3, 0, random.Random(0))


class TopKTests(unittest.TestCase):
    """把堆合并和独立完整排序对照，同时检验去重、边界及不足候选的失败语义。"""
    def test_random_sorted_reference_all_k(self):
        """seed=11造六个长0..5的有序分片，k=0..19均须等于完整排序前k项。"""
        rng = random.Random(11)
        shards = [sorted([(rng.randint(-2, 3), f"{i}:{j}") for j in range(i)], key=t.order)
                  for i in range(6)]
        for k in range(20):
            self.assertEqual(t.sharded_topk(shards, k), sorted(sum(shards, []), key=t.order)[:k])

    def test_duplicate_ids_keep_best_score_and_refill(self):
        """ID a跨片分数9/10，只留10分且继续拉取b/c凑3条，不把重复项计入k。"""
        shards = [[(9, "a"), (8, "b")], [(10, "a"), (8, "c")], []]
        self.assertEqual(t.sharded_topk(shards, 3, deduplicate=True), [(10, "a"), (8, "b"), (8, "c")])

    def test_empty_k_zero_and_large_k(self):
        """无分片/k=0返回空列表，k超总候选时只返回实际可见条目。"""
        self.assertEqual(t.sharded_topk([], 3), [])
        self.assertEqual(t.sharded_topk([[(1, "a")]], 0), [])
        self.assertEqual(t.sharded_topk([[(1, "a")]], 9), [(1, "a")])

    def test_unsorted_negative_k_and_nan_rejected(self):
        """分数逆序、并列ID逆序、负k与NaN均须明确报错。"""
        with self.assertRaises(ValueError):
            t.sharded_topk([[(1, "a"), (2, "b")]], 2)
        with self.assertRaises(ValueError):
            t.sharded_topk([[(1, "b"), (1, "a")]], 2)
        with self.assertRaises(ValueError):
            t.sharded_topk([], -1)
        with self.assertRaises(ValueError):
            t.sharded_topk([[(float("nan"), "a")]], 1)

    def test_insufficient_upload_counterexample(self):
        """确认每片只传2条会漏全局93分，即精确堆合并也无法修复上游截断。"""
        d = t.demo()
        self.assertNotEqual(d["exact_scores"], d["insufficient_upload_scores"])


if __name__ == "__main__":
    unittest.main()
