import unittest

from interview.systems.training.lab import Config, estimate, gpipe, naive_ticks, ring_sent


class TrainingTest(unittest.TestCase):
    """纯CPU账本与调度回归；各方法只断言并返回None，数值是指定假设而非设备实测。"""
    def test_state_and_comm_exact(self):
        # 默认7B/DP4/TP2/PP2逐stage核对每rank状态/发送B；PP数字是整个DP副本总量。
        config = Config()
        expected = [28e9, 12.25e9, 9.625e9, 7e9]
        communication = [5.25e9, 5.25e9, 23.625e9, 63e9]
        for stage in range(4):
            result = estimate(config, stage, 125_000_000)
            self.assertEqual(result["persistent_state_bytes_per_rank"], expected[stage])
            self.assertEqual(result["dp_sent_bytes_per_rank_per_step"], communication[stage])
            self.assertEqual(result["global_batch_sequences"], 32)
            self.assertEqual(result["tp_sent_bytes_per_rank_per_step"], 4_294_967_296)
            self.assertEqual(result["pp_sent_bytes_all_ranks_one_dp_replica_per_step"], 268_435_456)
        self.assertEqual(estimate(config, 3, 125_000_000)[
            "state_plus_full_gather_buffers_bytes"], 7.25e9)

    def test_ring_units(self):
        # 全量1024B、4rank时AR发1536B，AG/RS各768B；单rank组不需发送。
        self.assertEqual(ring_sent(1024, 4), 1536)
        self.assertEqual(ring_sent(1024, 4, "all_gather"), 768)
        self.assertEqual(ring_sent(1024, 4, "reduce_scatter"), 768)
        self.assertEqual(ring_sent(1024, 1), 0)

    def test_no_dp_no_sharding_savings(self):
        # DP=1时各ZeRO阶段都没有可均摊状态或DP流量，不能虚构分片收益。
        for stage in range(4):
            r = estimate(Config(dp=1), stage)
            self.assertEqual(r["persistent_state_bytes_per_rank"], 28e9)
            self.assertEqual(r["dp_sent_bytes_per_rank_per_step"], 0)
            self.assertEqual(r["state_plus_full_gather_buffers_bytes"], 28e9)

    def test_accumulation_scope(self):
        # stage3每微批AG/RS，累积8倍流量也8倍；stage0只末尾同步，所以不随微批变。
        a = estimate(Config(microbatches=1), 3)
        b = estimate(Config(microbatches=8), 3)
        # ZeRO-3 为保留分片梯度口径，每 microbatch RS；F/B 都重新 AG。
        self.assertEqual(8 * a["dp_sent_bytes_per_rank_per_step"], b["dp_sent_bytes_per_rank_per_step"])
        self.assertEqual(8 * a["tp_sent_bytes_per_rank_per_step"], b["tp_sent_bytes_per_rank_per_step"])
        self.assertEqual(estimate(Config(microbatches=1), 0)["dp_sent_bytes_per_rank_per_step"],
                         estimate(Config(microbatches=8), 0)["dp_sent_bytes_per_rank_per_step"])

    def test_scheduler_matches_independent_ticks_and_dependencies(self):
        # 45组P/M对拍递推与逐tick参考，并逐项查F先于B、跨stage依赖和同stage无重叠。
        key = lambda e: (e.stage, e.kind, e.microbatch)
        for p in range(1, 6):
            for m in range(1, 10):
                events = gpipe(p, m)
                self.assertEqual({key(e): e for e in events},
                                 {key(e): e for e in naive_ticks(p, m)})
                end = max(e.end for e in events)
                self.assertEqual(end, 2 * (m + p - 1))
                self.assertEqual(len(events), 2 * p * m)
                self.assertAlmostEqual(1 - len(events) / (p * end), (p - 1) / (m + p - 1))
                by_key = {key(e): e for e in events}
                for s in range(p):
                    local = sorted((e for e in events if e.stage == s), key=lambda e: e.start)
                    for left, right in zip(local, local[1:]):
                        self.assertLessEqual(left.end, right.start)
                    for j in range(m):
                        f, b = by_key[s, "F", j], by_key[s, "B", j]
                        self.assertLessEqual(f.end, b.start)
                        if s:
                            self.assertLessEqual(by_key[s-1, "F", j].end, f.start)
                        if s < p - 1:
                            self.assertLessEqual(by_key[s+1, "B", j].end, b.start)

    def test_reject_errors(self):
        # bool伪装整数、不整除、越界gather/预取、负payload及空调度都必须ValueError。
        for c in (Config(dp=0), Config(tp=3), Config(pp=3), Config(params=-1), Config(dp=True)):
            with self.assertRaises(ValueError):
                estimate(c)
        for kwargs in ({"zero_stage": 4}, {"gather_unit_params": 0},
                       {"gather_unit_params": 10**12}, {"prefetch_units": 0}):
            with self.assertRaises(ValueError):
                estimate(Config(), **kwargs)
        for ranks, payload, op in ((0, 1, "all_reduce"), (2, -1, "all_reduce"),
                                   (2, float("nan"), "all_reduce"), (2, 1, "invalid")):
            with self.assertRaises(ValueError):
                ring_sent(payload, ranks, op)
        for p, m in ((0, 2), (2, 0), (2, -1)):
            with self.assertRaises(ValueError):
                gpipe(p, m)


if __name__ == "__main__":
    unittest.main()
