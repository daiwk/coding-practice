import copy
import math
import unittest

from interview.systems.inference.lab import Model, PagedKV, demo, dense_attention, fixture, latency_metrics, roofline


class InferenceTest(unittest.TestCase):
    """对单层分页GQA做数值/页生命周期测试；测试无入参、正常返回None。"""
    def assert_matrix_close(self, actual, expected, tolerance=1e-12):
        """对同形[Hq,D]实数列表逐元素查有限值与绝对误差≤tolerance，错形也须失败。"""
        self.assertEqual(len(actual), len(expected))
        for x, y in zip(actual, expected):
            self.assertEqual(len(x), len(y))
            for a, b in zip(x, y):
                self.assertTrue(math.isfinite(a))
                self.assertAlmostEqual(a, b, delta=tolerance)

    def test_paging_and_streaming_match_dense(self):
        """扫MHA/MQA/GQA头数、种子、页长和位置，将分页[Hq,3]输出对拍独立dense。"""
        for hq, hkv in ((1, 1), (4, 1), (4, 2), (4, 4)):
            for seed in (0, 7, 42):
                query, keys, values = fixture(seed=seed, query_heads=hq, kv_heads=hkv)
                for size in (1, 2, 3, 4, 8):
                    cache = PagedKV(size, 20, hkv, 3)
                    cache.append("A", keys[:2], values[:2])
                    cache.append("B", keys[:1], values[:1])
                    cache.append("A", keys[2:], values[2:])
                    for pos in (0, 2, 6):
                        self.assert_matrix_close(cache.attend("A", query, pos),
                                                 dense_attention(query, keys, values, pos))

    def test_chunk_append_and_causal_mask(self):
        """先缓存4项再追加极大未来V，位置3的输出必须不变，证明mask不泄漏未来。"""
        q, k, v = fixture()
        cache = PagedKV(3, 10, 2, 3)
        cache.append("A", k[:4], v[:4])
        first = cache.attend("A", q, 3)
        # 未来位置即使非常大也不能改变过去的结果。
        changed = [[[x + 10000 for x in row] for row in token] for token in v[4:]]
        cache.append("A", k[4:], changed)
        self.assert_matrix_close(first, cache.attend("A", q, 3))
        self.assert_matrix_close(first, dense_attention(q, k, v, 3))

    def test_exact_uniform_gqa_head_mapping(self):
        """零Q使三位置等权，四Q头必须得[4,4,40,40]，尾页None不应计入分母。"""
        cache = PagedKV(2, 4, 2, 1)
        cache.append("x", [[[1], [2]], [[3], [4]], [[5], [6]]],
                     [[[2], [20]], [[4], [40]], [[6], [60]]])
        self.assertEqual(cache.attend("x", [[0], [0], [0], [0]], 2), [[4], [4], [40], [40]])
        # 末页的 None 不参与分母；GQA 不能使用 q_head % kv_heads。
        self.assertEqual(cache.stats()["slack_slots"], 1)

    def test_stable_extreme_logits(self):
        """百万量级logits仍须有限；另用两块验证全局概率质量加权得7.5而非局部均值5。"""
        cache = PagedKV(1, 3, 1, 1)
        k, v = [[[1000]], [[1001]], [[-1000]]], [[[1]], [[3]], [[5]]]
        cache.append("x", k, v)
        self.assert_matrix_close(cache.attend("x", [[1000]], 2), [[3]])
        self.assert_matrix_close(cache.attend("x", [[1000]], 2), dense_attention([[1000]], k, v, 2))
        # 每块独立归一化后平均会错误得到5，正确的全局softmax为7.5。
        counterexample = PagedKV(1, 2, 1, 1)
        counterexample.append("x", [[[0]], [[math.log(3)]]], [[[0]], [[10]]])
        self.assert_matrix_close(counterexample.attend("x", [[1]], 1), [[7.5]])

    def test_oom_shape_error_atomic_and_reclaim(self):
        """两张双槽页写3项后，OOM/错形须保持整个对象状态，释放后可重用全部页。"""
        cache = PagedKV(2, 2, 1, 1)
        cache.append("A", [[[1]], [[2]], [[3]]], [[[10]], [[20]], [[30]]])
        before = copy.deepcopy(cache.__dict__)
        with self.assertRaises(MemoryError):
            cache.append("A", [[[4]], [[5]]], [[[40]], [[50]]])
        self.assertEqual(before, cache.__dict__)
        with self.assertRaises(MemoryError):
            cache.append("B", [[[4]]], [[[40]]])
        self.assertEqual(before, cache.__dict__)
        with self.assertRaises(ValueError):
            cache.append("A", [[[4, 5]]], [[[40]]])
        self.assertEqual(before, cache.__dict__)
        cache.release("A")
        self.assertEqual(cache.stats(), {"live_tokens": 0, "allocated_slots": 0,
                                         "slack_slots": 0, "free_pages": 2})
        cache.append("B", [[[0]]], [[[77]]])
        self.assertEqual(cache.attend("B", [[1]], 0), [[77]])
        with self.assertRaises(KeyError):
            cache.release("A")

    def test_input_copy_and_errors(self):
        """写入后改调用者V不应污染缓存，并拒绝空Q、错头宽/位置、非有限值与头数不整除。"""
        cache = PagedKV(2, 2, 1, 1)
        k, v = [[[1]]], [[[9]]]
        cache.append("x", k, v)
        v[0][0][0] = 1000
        self.assertEqual(cache.attend("x", [[1]], 0), [[9]])
        for q, pos in (([], 0), ([[1, 2]], 0), ([[1]], -1), ([[1]], 1), ([[math.nan]], 0)):
            with self.assertRaises(ValueError):
                cache.attend("x", q, pos)
        with self.assertRaises(ValueError):
            PagedKV(0, 1, 1, 1)
        with self.assertRaises(ValueError):
            cache.append("x", [], [])
        with self.assertRaises(ValueError):
            cache.append("x", [[[math.inf]]], [[[1]]])
        with self.assertRaises(ValueError):
            PagedKV(1, 1, 2, 1).append("x", [[[1]]], [[[1]]])
        gqa = PagedKV(1, 1, 2, 1)
        gqa.append("x", [[[1], [2]]], [[[3], [4]]])
        with self.assertRaises(ValueError):
            gqa.attend("x", [[1], [1], [1]], 0)

    def test_roofline_units_and_gqa(self):
        """核对128KiB/token和decode下界14.268566528ms；改KV头只改变预算KV项。"""
        m = Model()
        r = roofline(m)
        self.assertEqual(r["kv_bytes_per_token_all_layers"], 131072)
        self.assertEqual(r["resident_kv_bytes"], 268435456)
        self.assertEqual(r["decode"]["ideal_hbm_bytes"], 14_268_566_528)
        self.assertEqual(r["decode"]["flops"], 15_074_266_112)
        self.assertAlmostEqual(r["decode"]["lower_bound_ms"], 14.268566528)
        self.assertEqual(r["prefill"]["limiting_bound"], "compute")
        self.assertEqual(r["decode"]["limiting_bound"], "memory")
        mha = roofline(Model(kv_heads=32))
        self.assertEqual(mha["resident_kv_bytes"], 4 * r["resident_kv_bytes"])
        # 这里总参数 P 固定，故 GQA 只改 KV 流量，不改抽象 dense FLOP。
        self.assertEqual(mha["decode"]["flops"], r["decode"]["flops"])
        for kwargs in ({"batch": 0}, {"bandwidth_gbs": -1}, {"tflops": math.nan}):
            with self.assertRaises(ValueError):
                roofline(m, **kwargs)
        with self.assertRaises(ValueError):
            roofline(Model(kv_heads=3))

    def test_metrics_denominator_and_scope(self):
        """10/[35,43,55]ms须得TTFT25/TPOT10/E2E45，单输出None，非法时钟报错。"""
        self.assertEqual(latency_metrics(10, [35, 43, 55]), {"ttft_ms": 25, "tpot_ms": 10, "e2e_ms": 45})
        self.assertIsNone(latency_metrics(10, [35])["tpot_ms"])
        for arrival, emitted in ((10, []), (10, [9]), (10, [20, 19]), (math.nan, [20])):
            with self.assertRaises(ValueError):
                latency_metrics(arrival, emitted)

    def test_demo_fixture(self):
        """默认交错A页表[0,2,3]，释放B空槽4→2；更换页长仍与dense误差<1e-12。"""
        d = demo()
        self.assertEqual(d["before_release"]["tables"], {"A": [0, 2, 3], "B": [1]})
        self.assertEqual(d["before_release"]["slack_slots"], 4)
        self.assertEqual(d["after_release"]["slack_slots"], 2)
        for size in (1, 2, 4, 8):
            self.assertLess(demo(size)["max_absolute_error"], 1e-12)


if __name__ == "__main__":
    unittest.main()
