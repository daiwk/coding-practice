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
    """独立页池用例核对引用/COW/失败原子性；方法只操作局部状态，成功返回 None。"""
    def test_shared_partial_page_copy_on_write(self):
        """父存[1,2,3]后分叉追加4，核对仅尾页复制、共占3页且释放父不损子。"""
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
        """两页已满时子分支追加[4,5]须报OOM，页表、有效行和引用数都不变。"""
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
        """父页[1,2,3,4]只共享首项给子，追加9后子读[1,9]且父后缀保持原值。"""
        pool = c.PagePool(5, 4)
        pool.create("a")
        pool.append("a", [1, 2, 3, 4])
        pool.fork("a", "b", 1)
        pool.append("b", [9])
        self.assertEqual(pool.read("b"), [1, 9])
        self.assertEqual(pool.read("a"), [1, 2, 3, 4])
        pool.check()

    def test_random_page_lifecycle_reference(self):
        """seed=19随机执行120轮创建/分叉/释放/追加，逐轮对拍整数列表并对账引用。"""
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
        """空追加/零长分叉不占页，重名、越界分叉和重复释放须明确报错。"""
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
    """每例重建 self.pool/cache/identity，核对整块复用、命名空间与暂停恢复。"""
    def setUp(self):
        """建10张双槽页、2项LRU和alice身份；5行[10..50]只缓存前4行，返回None。"""
        self.pool = c.PagePool(10, 2)
        self.cache = c.PrefixCache(self.pool, 2)
        self.identity = c.CacheIdentity("v1", "alice")
        self.pool.create("source")
        self.pool.append("source", [10, 20, 30, 40, 50])
        self.cache.insert(self.identity, [1, 2, 3, 4, 5], "source")

    def test_shorter_prefix_and_ancestor_mismatch(self):
        """提示[1,2,8,9]复用2项得[10,20]；首祖先改成9后不能命中后面相同片段。"""
        self.assertEqual(self.cache.lookup(self.identity, [1, 2, 8, 9], "short"), 2)
        self.assertEqual(self.pool.read("short"), [10, 20])
        self.assertEqual(self.cache.lookup(self.identity, [9, 2, 3, 4], "miss"), 0)

    def test_namespace_isolation_all_fields(self):
        """逐个改模型/租户/adapter/dtype/位置协议，全部要求零复用而非串读旧KV。"""
        for i, kwargs in enumerate((dict(model="v2"), dict(tenant="bob"), dict(adapter="lora"),
                                   dict(dtype="int8"), dict(position_schema="different"))):
            self.assertEqual(self.cache.lookup(replace(self.identity, **kwargs), [1, 2, 3, 4], f"m{i}"), 0)

    def test_complete_blocks_only_and_active_survives_eviction(self):
        """5项提示仅命中4项；释放源和LRU引用后，活跃请求仍持有两页并能读取。"""
        self.assertEqual(self.cache.lookup(self.identity, [1, 2, 3, 4, 5], "live"), 4)
        self.pool.release("source")
        self.cache.evict()
        self.assertEqual(self.pool.read("live"), [10, 20, 30, 40])
        self.pool.check()

    def test_lru_hit_updates_eviction_order(self):
        """插入第二/第三前缀前访问首前缀，核对淘汰的是未访问的[8,8]条目。"""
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
        """单页被busy占用时恢复失败仍保留快照[4,5]，重试成功且已交付[7]不变。"""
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
    """用固定Job/Demand验证合成调度预算、KV预约和准入公平性，测试成功返回None。"""
    def test_continuous_refills_before_long_request_finishes(self):
        """三请求固定负载的连续批应让等待者在6 ms内获首字；数值来自合成成本。"""
        self.assertLess(sch.demo("batching")["continuous_waiting_ttft_ms"], 6)

    def test_chunk_tradeoff_and_per_round_budget(self):
        """复核块长取舍，并用6个异长请求检查每轮至多3 token及结束归还8页。"""
        sch.demo("chunked")
        jobs = [sch.Job(str(i), i, i + 1, i + 1) for i in range(6)]
        r = sch.simulate(jobs, token_budget=3, chunk=2, blocks=8)
        self.assertEqual(len(r["completed"]), 6)
        self.assertEqual(r["free_pages"], 8)
        for row in r["trace"]:
            self.assertLessEqual(row["prefill_tokens"] + row["decode_tokens"], 3)

    def test_kv_reservation_serializes_without_oom(self):
        """单张四槽页让两个峰值4-token请求串行，第二首字须晚于第一结束且最终归页。"""
        jobs = [sch.Job("a", 0, 2, 3), sch.Job("b", 0, 2, 3)]
        r = sch.simulate(jobs, blocks=1, block_size=4)
        self.assertGreater(r["completed"]["b"]["times_ms"][0], r["completed"]["a"]["times_ms"][-1])
        self.assertEqual(r["free_pages"], 1)

    def test_arrivals_empty_and_single_output(self):
        """空负载零迭代；100 ms到达的单入单出请求按1.1 ms合成prefill在101.1交付。"""
        self.assertEqual(sch.simulate([])["iterations"], 0)
        r = sch.simulate([sch.Job("later", 100, 1, 1)])
        self.assertAlmostEqual(r["completed"]["later"]["times_ms"][0], 101.1)

    def test_oversize_duplicate_and_invalid_jobs_rejected(self):
        """零输出、负/非有限到达、超池请求、重复ID和不足decode槽预算均须拒绝。"""
        for jobs in ([sch.Job("x", 0, 1, 0)], [sch.Job("x", -1, 1, 1)],
                     [sch.Job("x", math.nan, 1, 1)], [sch.Job("x", math.inf, 1, 1)],
                     [sch.Job("x", 0, 9, 9)], [sch.Job("x", 0, 1, 1)] * 2):
            with self.assertRaises(ValueError):
                sch.simulate(jobs, blocks=1, block_size=4)
        with self.assertRaises(ValueError):
            sch.simulate([], slots=3, token_budget=2)

    def test_admission_deadline_boundary_and_cancel_idempotence(self):
        """预计20 ms恰好截止可准入，19 ms则拒绝；重复ID报错，重复释放只成功一次。"""
        gate = sch.Admission(1, 2, 4, {"a": 8})
        self.assertEqual(gate.accept(sch.Demand("x", "a", 4, 4, 20, 10), 0, 10), (True, "accepted"))
        with self.assertRaises(ValueError):
            gate.accept(sch.Demand("x", "a", 1, 1, 20, 10), 0)
        self.assertTrue(gate.release("x"))
        self.assertFalse(gate.release("x"))
        self.assertFalse(gate.accept(sch.Demand("y", "a", 1, 1, 19, 10), 0, 10)[0])

    def test_admission_separate_queue_kv_and_tenant_reasons(self):
        """用固定2入2出需求分别耗尽请求数、KV页和租户配额，核对不同拒绝原因。"""
        # d(名字,租户="a")造2入2出需求，绝对截止100 ms、预计服务10 ms。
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
        """13-token请求以每轮2额度最终完成，不能清零致饥饿；空队列允许，零成本拒绝。"""
        order = sch.deficit_round_robin({"large": [13], "small": [1, 1, 1]}, {"large": 2, "small": 1})
        self.assertEqual(order[-1], ("large", 13))
        self.assertEqual(len(order), 4)
        self.assertEqual(sch.deficit_round_robin({}, {}), [])
        with self.assertRaises(ValueError):
            sch.deficit_round_robin({"a": [0]}, {"a": 1})


class ArchitectureTests(unittest.TestCase):
    """setUp重建self.identity/state，核对跨池交接、分层副本与目录路由，测试返回None。"""
    def setUp(self):
        """建立租户a的v1身份和两项token/KV元组，next_position=2；返回None。"""
        self.identity = c.CacheIdentity("v1", "a")
        self.state = arch.KVState(self.identity, (1, 2), (.1, .2), 2)

    def test_handoff_failure_and_commit_ownership(self):
        """ACK前失败保留源且撤销staged；成功后仅target持有，追加使逻辑位置2→3。"""
        target, source = arch.DecodePool(self.identity, 1), {"a": self.state}
        self.assertFalse(arch.handoff(source, target, "a", fail_before_ack=True))
        self.assertIn("a", source)
        self.assertFalse(target.active or target.staged)
        self.assertTrue(arch.handoff(source, target, "a"))
        self.assertFalse(source)
        target.decode_one("a", 3, .3)
        self.assertEqual(target.active["a"].next_position, 3)

    def test_bad_identity_position_and_backpressure(self):
        """位置/行数/身份错误不能stage；一槽接收池已占位时须回压第二请求。"""
        pool = arch.DecodePool(self.identity, 1)
        for bad in (replace(self.state, next_position=0), replace(self.state, rows=(.1,)),
                    replace(self.state, identity=replace(self.identity, model="v2"))):
            with self.assertRaises(ValueError):
                pool.stage("a", bad)
        pool.stage("a", self.state)
        with self.assertRaises(BufferError):
            pool.stage("b", self.state)

    def test_tiered_failed_write_and_full_cold_keep_last_copy(self):
        """hot/cold各一项，失败写及双层满不能丢a/b；反复提升要保持两层名字互斥。"""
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
        """缺首块零命中，改写位置3使后续全失配；核对CoRE小例节省8.5合成ms。"""
        keys = arch.prefix_keys(self.identity, list(range(8)), 1)
        self.assertEqual(arch.contiguous_lookup(keys, [set(keys[1:])])[0], 0)
        rewritten = arch.prefix_keys(self.identity, [0, 1, 2, 99, 4, 5, 6, 7], 1)
        self.assertEqual(arch.contiguous_lookup(rewritten, [set(keys)])[0], 3)
        self.assertEqual(arch.demo("core")["synthetic_saved_ms"], 8.5)

    def test_app_lower_bound_and_tail_eligibility(self):
        """相同W=2的新/老会话分数应为2/20，优先淘汰老私有尾，非尾块无资格。"""
        new = arch.APPCandidate("new", 7, True, False, 2, 0, 0)
        old = arch.APPCandidate("old", 7, True, False, 2, .1, 99)
        self.assertEqual(new.score, 2)
        self.assertEqual(old.score, 20)
        self.assertEqual(arch.app_victim([new, old]), old)
        with self.assertRaises(ValueError):
            arch.app_victim([replace(old, is_private_tail=False)])

    def test_route_accounts_queue_and_identity(self):
        """同身份全命中选A；换租户需重算2 token并给A预约2 ms，避免虚假命中。"""
        keys = set(arch.prefix_keys(self.identity, [1, 2], 1))
        workers = [arch.Worker("A", 0, 1000, keys), arch.Worker("B", 1, 1000, set())]
        self.assertEqual(arch.route(workers, self.identity, [1, 2], 1)[0], "A")
        _, costs = arch.route(workers, replace(self.identity, tenant="b"), [1, 2], 1)
        self.assertEqual(costs["A"], 2)
        self.assertEqual(workers[0].queue_ms, 2)
        self.assertEqual(arch.demo("routing")["chosen"], "B")

    def test_transfer_units_and_parallel_reduction(self):
        """1 GiB经50 GB/s应为21.47483648 ms，零带宽拒绝；两片输出部分和归约[7,10]。"""
        self.assertAlmostEqual(arch.transfer_ms(2**30, 50e9), 21.47483648)
        with self.assertRaises(ValueError):
            arch.transfer_ms(1, 0)
        self.assertEqual(arch.demo("parallel")["allreduce_sum"], [7, 10])


class OperationsTests(unittest.TestCase):
    """构造本地时间戳和控制状态验证指标/灰度/容量边界，各方法成功返回None。"""
    def test_single_token_no_token_and_nonmonotonic(self):
        """单输出TPOT和空输出TTFT均为None；输出早于到达、倒序或NaN须报错。"""
        self.assertIsNone(op.stream_metrics(op.Stream(0, (10,)))["tpot_ms"])
        self.assertIsNone(op.stream_metrics(op.Stream(0, (), False))["ttft_ms"])
        for stream in (op.Stream(10, (9,)), op.Stream(0, (10, 9)), op.Stream(0, (math.nan,))):
            with self.assertRaises(ValueError):
                op.stream_metrics(stream)

    def test_goodput_includes_failures_in_offered_count(self):
        """四条含失败记录仅一条达标且P99 ITL=200 ms；空样本分位数为None。"""
        d = op.demo("metrics")
        self.assertEqual((d["offered_requests"], d["slo_passed_requests"]), (4, 1))
        self.assertEqual(d["p99_itl_ms_nearest_rank"], 200)
        self.assertIsNone(op.percentile([], .99))

    def test_interval_overlap_empty_and_negative(self):
        """重叠/相邻区间并集是12 ms，空集为0、反序报错；900 ms示例最大段为排队。"""
        self.assertEqual(op.interval_union_ms([]), 0)
        self.assertEqual(op.interval_union_ms([(0, 10), (3, 8), (10, 12)]), 12)
        with self.assertRaises(ValueError):
            op.interval_union_ms([(2, 1)])
        self.assertEqual(op.demo("trace")["largest_stage"], "queue")

    def test_graph_buffer_shrink_clears_stale_padding(self):
        """8项缩到1项仍用原缓冲并清7个尾槽，归约只得3；9项溢桶退回eager得27。"""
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
        """60秒冷启动积压3000请求，容量仅追平到达率时不消队；富余容量不记负队列。"""
        d = op.demo("autoscale")
        self.assertEqual(d["queue_at_ready_requests"], 3000)
        self.assertEqual(d["queue_if_new_capacity_only_matches_arrivals"], 3000)
        self.assertEqual(op.fluid_autoscale(10, 20, 20, 10, 20)[-1]["queued_requests"], 0)

    def test_rollout_waits_for_slice_and_keeps_rollback(self):
        """长切片SLO失败应回滚；readiness失败不接流量，全通过可提升且保留旧容量。"""
        self.assertEqual(op.demo("rollout")["after_long_slo_regression"], "ROLLED_BACK")
        gate = op.RolloutGate({"long"}, 1)
        with self.assertRaises(ValueError):
            gate.ready(False)
        gate.ready(True)
        gate.observe("long", 1, True)
        self.assertEqual(gate.decide(), "PROMOTED")
        self.assertTrue(gate.old_ready)

    def test_rollout_cannot_promise_missing_rollback_capacity(self):
        """无旧版容量的CANARY遇坏样本须抛RuntimeError，不能宣称回滚完成。"""
        gate = op.RolloutGate({"long"}, 1, old_ready=False)
        gate.ready(True)
        gate.observe("long", 0, False)
        with self.assertRaises(RuntimeError):
            gate.decide()

    def test_capacity_rounds_each_request_and_failure_reserve(self):
        """[1,1]逐请求取整占32槽，超过2**53仍保整数精度；负长度拒绝并核对4副本。"""
        layout = cap.KVLayout()
        self.assertEqual(layout.resident_bytes([1, 1], 16), layout.bytes_per_token() * 32)
        # 不能将 token 数转 float 后 ceil，超过 2**53 会把整数舍入掉。
        self.assertEqual(layout.resident_bytes([2**53 + 1], 1), (2**53 + 1) * layout.bytes_per_token())
        self.assertEqual(layout.resident_bytes([], 16), 0)
        self.assertEqual(cap.demo("capacity")["replicas_with_one_failure_reserve"], 4)
        with self.assertRaises(ValueError):
            layout.resident_bytes([-1])

    def test_queue_instability_and_shared_pair_counts(self):
        """15 ms服务遇[0,10,20]到达应等待[0,5,10]；核对共享省919296对，逆序拒绝。"""
        self.assertEqual(cap.serial_queue([0, 10, 20], 15), [0, 5, 10])
        self.assertEqual(cap.demo("cost")["causal_pairs_saved_per_layer_head"], 919296)
        with self.assertRaises(ValueError):
            cap.serial_queue([1, 0], 1)


if __name__ == "__main__":
    unittest.main()
