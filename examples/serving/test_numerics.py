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
    def test_chunk_boundaries_and_empty_chunk(self):
        tokens = [1, 4, 2, 8, 3, 9]
        for cut in range(len(tokens) + 1):
            with self.subTest(cut=cut):
                cache = a.IncrementalAttention()
                actual = cache.push(tokens[:cut]) + cache.push([]) + cache.push(tokens[cut:])
                self.assertLess(a.max_error(actual, a.full_attention(tokens)), 1e-12)

    def test_ring_windows_wrap_with_absolute_position(self):
        tokens = list(range(17))
        for window in (1, 3, 20):
            cache = a.IncrementalAttention(window)
            self.assertLess(a.max_error(cache.push(tokens), a.full_attention(tokens, window)), 1e-12)
            self.assertEqual(len(cache.slots), min(window, 17))
            self.assertEqual(cache.position, 17)

    def test_split_all_sizes_nondivisible_and_large_logits(self):
        keys = [[float(i * 100)] for i in range(7)]
        values = [[float(i), -float(i)] for i in range(7)]
        ref = a.attend([10.0], keys, values)
        for split in (1, 2, 3, 7, 10):
            self.assertLess(a.max_error([a.split_decode([10.0], keys, values, split)], [ref]), 1e-12)

    def test_local_average_is_wrong(self):
        out = a.demo("split")
        self.assertGreater(abs(out["wrong_local_average"][0] - out["dense"][0]), 1)

    def test_fork_isolation_and_empty_branch(self):
        prefix, branches = [1, 2], [[], [3], [8, 9]]
        result = a.fork_attention(prefix, branches)
        for actual, branch in zip(result, branches):
            self.assertLess(a.max_error(actual, a.full_attention(prefix + branch)[2:]), 1e-12)
        self.assertGreater(a.demo("fork")["triangular_mask_leak_error"], .1)

    def test_invalid_shapes_and_windows(self):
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
    def test_zero_group_and_odd_nibbles(self):
        packed = q.quantize([[0.0, 0.0, 0.0]], group_size=2)
        self.assertEqual(len(packed.packed), 2)
        self.assertEqual(q.dequantize(packed), [[0, 0, 0]])

    def test_both_axes_partial_groups(self):
        matrix = [[math.sin(i * 5 + j) for j in range(5)] for i in range(7)]
        for axis, group in itertools.product((0, 1), (1, 2, 8)):
            with self.subTest(axis=axis, group=group):
                encoded = q.quantize(matrix, axis, group)
                self.assertLess(q.quantization_bound(matrix, encoded), .08)
                self.assertEqual(len(encoded.packed), 18)

    def test_axis_is_not_interchangeable(self):
        matrix = [[1., 100.], [2., 100.], [3., 100.]]
        channel = q.dequantize(q.quantize(matrix, 0, 3))
        token = q.dequantize(q.quantize(matrix, 1, 2))
        self.assertNotEqual(channel, token)
        self.assertEqual(token[0][0], 0)
        self.assertGreater(channel[0][0], .5)

    def test_corrupt_schema_and_scale_rejected(self):
        encoded = q.quantize([[1., -1.]])
        for bad in (replace(encoded, scales=b""), replace(encoded, packed=b""),
                    replace(encoded, scales=struct.pack("<d", -1.)),
                    replace(encoded, packed=b"\x00")):
            with self.assertRaises(ValueError):
                q.dequantize(bad)

    def test_bad_matrix_rejected(self):
        for matrix in ([], [[]], [[1], [1, 2]], [[float("nan")]], [[float("inf")]]):
            with self.assertRaises(ValueError):
                q.quantize(matrix)
        with self.assertRaises(ValueError):
            q.quantize([[1]], axis=2)

    def test_output_bound_and_recent_rows(self):
        weights, kv = q.demo("weights"), q.demo("kv")
        self.assertLessEqual(weights["output_max_abs_error"], weights["output_error_upper_bound"])
        self.assertEqual(kv["serialized_payload_bytes"], 608)
        self.assertLess(kv["attention_max_abs_error"], .01)


class SpeculativeTests(unittest.TestCase):
    def test_exact_law_including_disjoint_support(self):
        for p, d in (([.2, .8], [.7, .3]), ([1., 0.], [0., 1.]),
                     ([.3, .7], [.3, .7]), ([0., .5, .5], [.9, .1, 0.])):
            for actual, expected in zip(s.first_token_law(p, d), p):
                self.assertAlmostEqual(actual, expected, places=12)

    def test_equal_draft_accepts_k_plus_bonus(self):
        output, stats = s.speculative_generate(20, 3, random.Random(3), s.TARGET, s.TARGET)
        self.assertEqual(len(output), 20)
        self.assertEqual(stats["target_validation_rounds"], 5)
        self.assertEqual(stats["rejected_rounds"], 0)

    def test_rejection_discards_suffix(self):
        # target 永远输出 0、draft 永远输出 1，所有草稿必须拒绝，不能泄漏后缀。
        target, draft = [[1., 0.], [1., 0.]], [[0., 1.], [0., 1.]]
        output, stats = s.speculative_generate(5, 3, random.Random(4), target, draft)
        self.assertEqual(output, [0] * 5)
        self.assertEqual(stats["target_validation_rounds"], 5)
        self.assertEqual(stats["accepted_draft_tokens"], 0)

    def test_joint_distribution_seeded(self):
        # 两步联合分布会抓住“拒绝后仍使用旧前缀分布”这类首 token 测试漏掉的问题。
        self.assertLess(s.demo()["seeded_joint_distribution_max_error"], .02)

    def test_zero_length_and_invalid_probabilities(self):
        self.assertEqual(s.speculative_generate(0, 2, random.Random(0))[0], [])
        for p in ([], [.2, .2], [-.1, 1.1], [float("nan"), 1.]):
            with self.assertRaises(ValueError):
                s.validate(p)
        with self.assertRaises(ValueError):
            s.residual_distribution([1., 0.], [1., 0.])
        with self.assertRaises(ValueError):
            s.speculative_generate(3, 0, random.Random(0))


class TopKTests(unittest.TestCase):
    def test_random_sorted_reference_all_k(self):
        rng = random.Random(11)
        shards = [sorted([(rng.randint(-2, 3), f"{i}:{j}") for j in range(i)], key=t.order)
                  for i in range(6)]
        for k in range(20):
            self.assertEqual(t.sharded_topk(shards, k), sorted(sum(shards, []), key=t.order)[:k])

    def test_duplicate_ids_keep_best_score_and_refill(self):
        shards = [[(9, "a"), (8, "b")], [(10, "a"), (8, "c")], []]
        self.assertEqual(t.sharded_topk(shards, 3, deduplicate=True), [(10, "a"), (8, "b"), (8, "c")])

    def test_empty_k_zero_and_large_k(self):
        self.assertEqual(t.sharded_topk([], 3), [])
        self.assertEqual(t.sharded_topk([[(1, "a")]], 0), [])
        self.assertEqual(t.sharded_topk([[(1, "a")]], 9), [(1, "a")])

    def test_unsorted_negative_k_and_nan_rejected(self):
        with self.assertRaises(ValueError):
            t.sharded_topk([[(1, "a"), (2, "b")]], 2)
        with self.assertRaises(ValueError):
            t.sharded_topk([[(1, "b"), (1, "a")]], 2)
        with self.assertRaises(ValueError):
            t.sharded_topk([], -1)
        with self.assertRaises(ValueError):
            t.sharded_topk([[(float("nan"), "a")]], 1)

    def test_insufficient_upload_counterexample(self):
        d = t.demo()
        self.assertNotEqual(d["exact_scores"], d["insufficient_upload_scores"])


if __name__ == "__main__":
    unittest.main()
