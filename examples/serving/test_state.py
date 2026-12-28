"""资源与服务状态：引用、事务失败、抢占重试、预算、公平性与观测边界。"""
from dataclasses import replace
import math
import random
import unittest

from . import architecture as arch
from . import cache as c
from . import capacity as cap
from . import operations as op
from . import scheduler as sch


class PageTests(unittest.TestCase):
    def test_shared_partial_page_copy_on_write(self):
        pool = c.PagePool(4, 2)
        pool.create("a")
        pool.append("a", [1, 2, 3])
        pool.fork("a", "b")
        pool.append("b", [4])
        self.assertEqual(pool.read("a"), [1, 2, 3])
        self.assertEqual(pool.read("b"), [1, 2, 3, 4])
        self.assertEqual(sum(r > 0 for r in pool.refs), 3)
        pool.release("a")
        pool.check()
        self.assertEqual(pool.read("b"), [1, 2, 3, 4])

    def test_out_of_memory_append_is_atomic_even_with_cow(self):
        pool = c.PagePool(2, 2)
        pool.create("a")
        pool.append("a", [1, 2, 3])
        pool.fork("a", "b")
        before = pool.sequences["b"].pages.copy(), pool.read("b"), pool.refs.copy()
        with self.assertRaises(MemoryError):
            pool.append("b", [4, 5])
        self.assertEqual(before, (pool.sequences["b"].pages, pool.read("b"), pool.refs))
        pool.check()

    def test_fork_short_prefix_detaches_parent_suffix(self):
        pool = c.PagePool(5, 4)
        pool.create("a")
        pool.append("a", [1, 2, 3, 4])
        pool.fork("a", "b", 1)
        pool.append("b", [9])
        self.assertEqual(pool.read("b"), [1, 9])
        self.assertEqual(pool.read("a"), [1, 2, 3, 4])
        pool.check()

    def test_random_page_lifecycle_reference(self):
        rng, pool, reference = random.Random(19), c.PagePool(256, 3), {}
        for step in range(120):
            if not reference or rng.random() < .3:
                name = f"r{step}"
                pool.create(name)
                reference[name] = []
            name = rng.choice(list(reference))
            if rng.random() < .3:
                target = f"f{step}"
                pool.fork(name, target)
                reference[target] = reference[name].copy()
            elif rng.random() < .2:
                pool.release(name)
                del reference[name]
            else:
                values = [rng.randrange(100) for _ in range(rng.randrange(4))]
                pool.append(name, values)
                reference[name] += values
            pool.check()
            for key, expected in reference.items():
                self.assertEqual(pool.read(key), expected)

    def test_empty_append_and_bad_lifecycle(self):
        pool = c.PagePool(1, 2)
        pool.create("a")
        pool.append("a", [])
        pool.fork("a", "empty", 0)
        self.assertEqual(pool.free, [0])
        with self.assertRaises(ValueError):
            pool.create("a")
        with self.assertRaises(ValueError):
            pool.fork("a", "bad", 1)
        pool.release("a")
        with self.assertRaises(KeyError):
            pool.release("a")


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.pool = c.PagePool(10, 2)
        self.cache = c.PrefixCache(self.pool, 2)
        self.identity = c.CacheIdentity("v1", "alice")
        self.pool.create("source")
        self.pool.append("source", [10, 20, 30, 40, 50])
        self.cache.insert(self.identity, [1, 2, 3, 4, 5], "source")

    def test_shorter_prefix_and_ancestor_mismatch(self):
        self.assertEqual(self.cache.lookup(self.identity, [1, 2, 8, 9], "short"), 2)
        self.assertEqual(self.pool.read("short"), [10, 20])
        self.assertEqual(self.cache.lookup(self.identity, [9, 2, 3, 4], "miss"), 0)

    def test_namespace_isolation_all_fields(self):
        for i, kwargs in enumerate((dict(model="v2"), dict(tenant="bob"), dict(adapter="lora"),
                                   dict(dtype="int8"), dict(position_schema="different"))):
            self.assertEqual(self.cache.lookup(replace(self.identity, **kwargs), [1, 2, 3, 4], f"m{i}"), 0)

    def test_complete_blocks_only_and_active_survives_eviction(self):
        self.assertEqual(self.cache.lookup(self.identity, [1, 2, 3, 4, 5], "live"), 4)
        self.pool.release("source")
        self.cache.evict()
        self.assertEqual(self.pool.read("live"), [10, 20, 30, 40])
        self.pool.check()

    def test_lru_hit_updates_eviction_order(self):
        for name, tokens in (("two", [8, 8]), ("three", [9, 9])):
            self.pool.create(name)
            self.pool.append(name, [80, 80])
            if name == "three":
                self.cache.lookup(self.identity, [1, 2], "keep_first")
            self.cache.insert(self.identity, tokens, name)
        self.assertEqual(self.cache.lookup(self.identity, [8, 8], "evicted"), 0)
        self.assertEqual(self.cache.lookup(self.identity, [1, 2], "kept"), 2)
        self.pool.check()

    def test_resume_oom_can_retry_without_resampling(self):
        pool = c.PagePool(1, 2)
        pool.create("a")
        pool.append("a", [4, 5])
        request = c.ResumableRequest("a", [7])
        request.suspend(pool)
        pool.create("busy")
        pool.append("busy", [1])
        with self.assertRaises(MemoryError):
            request.resume(pool)
        self.assertNotIn("a", pool.sequences)
        self.assertEqual(request.snapshot, [4, 5])
        pool.release("busy")
        request.resume(pool)
        self.assertEqual(request.delivered, [7])
        self.assertEqual(pool.read("a"), [4, 5])
        pool.check()


class SchedulerTests(unittest.TestCase):
    def test_continuous_refills_before_long_request_finishes(self):
        self.assertLess(sch.demo("batching")["continuous_waiting_ttft_ms"], 6)

    def test_chunk_tradeoff_and_per_round_budget(self):
        sch.demo("chunked")
        jobs = [sch.Job(str(i), i, i + 1, i + 1) for i in range(6)]
        r = sch.simulate(jobs, token_budget=3, chunk=2, blocks=8)
        self.assertEqual(len(r["completed"]), 6)
        self.assertEqual(r["free_pages"], 8)
        for row in r["trace"]:
            self.assertLessEqual(row["prefill_tokens"] + row["decode_tokens"], 3)

    def test_kv_reservation_serializes_without_oom(self):
        jobs = [sch.Job("a", 0, 2, 3), sch.Job("b", 0, 2, 3)]
        r = sch.simulate(jobs, blocks=1, block_size=4)
        self.assertGreater(r["completed"]["b"]["times_ms"][0], r["completed"]["a"]["times_ms"][-1])
        self.assertEqual(r["free_pages"], 1)

    def test_arrivals_empty_and_single_output(self):
        self.assertEqual(sch.simulate([])["iterations"], 0)
        r = sch.simulate([sch.Job("later", 100, 1, 1)])
        self.assertAlmostEqual(r["completed"]["later"]["times_ms"][0], 101.1)

    def test_oversize_duplicate_and_invalid_jobs_rejected(self):
        for jobs in ([sch.Job("x", 0, 1, 0)], [sch.Job("x", -1, 1, 1)],
                     [sch.Job("x", math.nan, 1, 1)], [sch.Job("x", math.inf, 1, 1)],
                     [sch.Job("x", 0, 9, 9)], [sch.Job("x", 0, 1, 1)] * 2):
            with self.assertRaises(ValueError):
                sch.simulate(jobs, blocks=1, block_size=4)
        with self.assertRaises(ValueError):
            sch.simulate([], slots=3, token_budget=2)

    def test_admission_deadline_boundary_and_cancel_idempotence(self):
        gate = sch.Admission(1, 2, 4, {"a": 8})
        self.assertEqual(gate.accept(sch.Demand("x", "a", 4, 4, 20, 10), 0, 10), (True, "accepted"))
        with self.assertRaises(ValueError):
            gate.accept(sch.Demand("x", "a", 1, 1, 20, 10), 0)
        self.assertTrue(gate.release("x"))
        self.assertFalse(gate.release("x"))
        self.assertFalse(gate.accept(sch.Demand("y", "a", 1, 1, 19, 10), 0, 10)[0])

    def test_admission_separate_queue_kv_and_tenant_reasons(self):
        d = lambda n, tenant="a": sch.Demand(n, tenant, 2, 2, 100, 10)
        for capacity, pages, reason in ((1, 10, "queue_bound"), (10, 1, "kv_growth_reserve")):
            gate = sch.Admission(capacity, pages, 4, {"a": 100})
            self.assertTrue(gate.accept(d("1"), 0)[0])
            self.assertEqual(gate.accept(d("2"), 0), (False, reason))
        gate = sch.Admission(10, 10, 4, {"a": 4})
        self.assertEqual(gate.accept(d("?", "unknown"), 0), (False, "unknown_tenant"))
        gate.accept(d("1"), 0)
        self.assertEqual(gate.accept(d("2"), 0), (False, "tenant_tokens"))

    def test_drr_preserves_large_request_credit(self):
        order = sch.deficit_round_robin({"large": [13], "small": [1, 1, 1]}, {"large": 2, "small": 1})
        self.assertEqual(order[-1], ("large", 13))
        self.assertEqual(len(order), 4)
        self.assertEqual(sch.deficit_round_robin({}, {}), [])
        with self.assertRaises(ValueError):
            sch.deficit_round_robin({"a": [0]}, {"a": 1})


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.identity = c.CacheIdentity("v1", "a")
        self.state = arch.KVState(self.identity, (1, 2), (.1, .2), 2)

    def test_handoff_failure_and_commit_ownership(self):
        target, source = arch.DecodePool(self.identity, 1), {"a": self.state}
        self.assertFalse(arch.handoff(source, target, "a", fail_before_ack=True))
        self.assertIn("a", source)
        self.assertFalse(target.active or target.staged)
        self.assertTrue(arch.handoff(source, target, "a"))
        self.assertFalse(source)
        target.decode_one("a", 3, .3)
        self.assertEqual(target.active["a"].next_position, 3)

    def test_bad_identity_position_and_backpressure(self):
        pool = arch.DecodePool(self.identity, 1)
        for bad in (replace(self.state, next_position=0), replace(self.state, rows=(.1,)),
                    replace(self.state, identity=replace(self.identity, model="v2"))):
            with self.assertRaises(ValueError):
                pool.stage("a", bad)
        pool.stage("a", self.state)
        with self.assertRaises(BufferError):
            pool.stage("b", self.state)

    def test_tiered_failed_write_and_full_cold_keep_last_copy(self):
        store = arch.TieredStore(1, 1)
        store.put("a", self.state)
        self.assertFalse(store.offload("a", fail_copy=True))
        store.put("b", self.state)
        with self.assertRaises(BufferError):
            store.put("c", self.state)
        self.assertEqual(set(store.hot) | set(store.cold), {"a", "b"})
        for _ in range(3):
            self.assertEqual(store.load("a"), self.state)
            self.assertEqual(store.load("b"), self.state)
            self.assertFalse(set(store.hot) & set(store.cold))

    def test_contiguous_first_gap_and_rewritten_tail(self):
        keys = arch.prefix_keys(self.identity, list(range(8)), 1)
        self.assertEqual(arch.contiguous_lookup(keys, [set(keys[1:])])[0], 0)
        rewritten = arch.prefix_keys(self.identity, [0, 1, 2, 99, 4, 5, 6, 7], 1)
        self.assertEqual(arch.contiguous_lookup(rewritten, [set(keys)])[0], 3)
        self.assertEqual(arch.demo("core")["synthetic_saved_ms"], 8.5)

    def test_app_lower_bound_and_tail_eligibility(self):
        new = arch.APPCandidate("new", 7, True, False, 2, 0, 0)
        old = arch.APPCandidate("old", 7, True, False, 2, .1, 99)
        self.assertEqual(new.score, 2)
        self.assertEqual(old.score, 20)
        self.assertEqual(arch.app_victim([new, old]), old)
        with self.assertRaises(ValueError):
            arch.app_victim([replace(old, is_private_tail=False)])

    def test_route_accounts_queue_and_identity(self):
        keys = set(arch.prefix_keys(self.identity, [1, 2], 1))
        workers = [arch.Worker("A", 0, 1000, keys), arch.Worker("B", 1, 1000, set())]
        self.assertEqual(arch.route(workers, self.identity, [1, 2], 1)[0], "A")
        _, costs = arch.route(workers, replace(self.identity, tenant="b"), [1, 2], 1)
        self.assertEqual(costs["A"], 2)
        self.assertEqual(workers[0].queue_ms, 2)
        self.assertEqual(arch.demo("routing")["chosen"], "B")

    def test_transfer_units_and_parallel_reduction(self):
        self.assertAlmostEqual(arch.transfer_ms(2**30, 50e9), 21.47483648)
        with self.assertRaises(ValueError):
            arch.transfer_ms(1, 0)
        self.assertEqual(arch.demo("parallel")["allreduce_sum"], [7, 10])


class OperationsTests(unittest.TestCase):
    def test_single_token_no_token_and_nonmonotonic(self):
        self.assertIsNone(op.stream_metrics(op.Stream(0, (10,)))["tpot_ms"])
        self.assertIsNone(op.stream_metrics(op.Stream(0, (), False))["ttft_ms"])
        for stream in (op.Stream(10, (9,)), op.Stream(0, (10, 9)), op.Stream(0, (math.nan,))):
            with self.assertRaises(ValueError):
                op.stream_metrics(stream)

    def test_goodput_includes_failures_in_offered_count(self):
        d = op.demo("metrics")
        self.assertEqual((d["offered_requests"], d["slo_passed_requests"]), (4, 1))
        self.assertEqual(d["p99_itl_ms_nearest_rank"], 200)
        self.assertIsNone(op.percentile([], .99))

    def test_interval_overlap_empty_and_negative(self):
        self.assertEqual(op.interval_union_ms([]), 0)
        self.assertEqual(op.interval_union_ms([(0, 10), (3, 8), (10, 12)]), 12)
        with self.assertRaises(ValueError):
            op.interval_union_ms([(2, 1)])
        self.assertEqual(op.demo("trace")["largest_stage"], "queue")

    def test_graph_buffer_shrink_clears_stale_padding(self):
        replay = op.BucketReplay([8])
        identity = id(replay.buffers[8])
        replay.replay([100] * 8)
        output, bucket, total = replay.replay([1])
        self.assertEqual((output, bucket, total), ([3], 8, 3))
        self.assertEqual(replay.buffers[8][1:], [0] * 7)
        self.assertEqual(id(replay.buffers[8]), identity)
        self.assertEqual(replay.replay([1] * 9)[1], None)
        self.assertEqual(replay.replay([1] * 9)[2], 27)

    def test_autoscale_ready_not_command_and_no_drain_at_equality(self):
        d = op.demo("autoscale")
        self.assertEqual(d["queue_at_ready_requests"], 3000)
        self.assertEqual(d["queue_if_new_capacity_only_matches_arrivals"], 3000)
        self.assertEqual(op.fluid_autoscale(10, 20, 20, 10, 20)[-1]["queued_requests"], 0)

    def test_rollout_waits_for_slice_and_keeps_rollback(self):
        self.assertEqual(op.demo("rollout")["after_long_slo_regression"], "ROLLED_BACK")
        gate = op.RolloutGate({"long"}, 1)
        with self.assertRaises(ValueError):
            gate.ready(False)
        gate.ready(True)
        gate.observe("long", 1, True)
        self.assertEqual(gate.decide(), "PROMOTED")
        self.assertTrue(gate.old_ready)

    def test_rollout_cannot_promise_missing_rollback_capacity(self):
        gate = op.RolloutGate({"long"}, 1, old_ready=False)
        gate.ready(True)
        gate.observe("long", 0, False)
        with self.assertRaises(RuntimeError):
            gate.decide()

    def test_capacity_rounds_each_request_and_failure_reserve(self):
        layout = cap.KVLayout()
        self.assertEqual(layout.resident_bytes([1, 1], 16), layout.bytes_per_token() * 32)
        # 不能将 token 数转 float 后 ceil，超过 2**53 会把整数舍入掉。
        self.assertEqual(layout.resident_bytes([2**53 + 1], 1), (2**53 + 1) * layout.bytes_per_token())
        self.assertEqual(layout.resident_bytes([], 16), 0)
        self.assertEqual(cap.demo("capacity")["replicas_with_one_failure_reserve"], 4)
        with self.assertRaises(ValueError):
            layout.resident_bytes([-1])

    def test_queue_instability_and_shared_pair_counts(self):
        self.assertEqual(cap.serial_queue([0, 10, 20], 15), [0, 5, 10])
        self.assertEqual(cap.demo("cost")["causal_pairs_saved_per_layer_head"], 919296)
        with self.assertRaises(ValueError):
            cap.serial_queue([1, 0], 1)


if __name__ == "__main__":
    unittest.main()
