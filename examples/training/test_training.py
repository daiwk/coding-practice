"""从仓库根：python -m unittest discover -s examples/training -p 'test_*.py' -v。"""
import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from examples.training import distributed, kernels, resources, restart, rl_systems, schedules


ROOT = Path(__file__).resolve().parents[2]


class KernelTests(unittest.TestCase):
    """CPU小张量/布局正反例；每个测试用断言报告失败，成功返回None，不返回计算结果。"""
    @classmethod
    def setUpClass(cls):
        # 本类测试前限制CPU线程为1，避免小张量启动过多线程；不分配共享GPU。
        torch.set_num_threads(1)

    def test_roofline_compute_and_bandwidth_bound(self):
        # 分别命中150/600 TFLOP/s带宽/算力上界，并拒绝0、负数、NaN和Inf工作量。
        for traffic, expected in [(20e9, 150e12), (1e9, 600e12)]:
            self.assertAlmostEqual(kernels.roofline(1e12, traffic, 600e12, 3e12)["upper_bound_flops_s"], expected)
        for value in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                kernels.roofline(value, 1, 1, 1)

    def test_occupancy_warp_rounding_and_resource_limits(self):
        # 33线程须占两个warp；共享内存超SM容量返回零驻留，零线程必须报错。
        self.assertEqual(kernels.occupancy(33, 1, 0, sm_warps=2), (1, 1.))
        self.assertEqual(kernels.occupancy(256, 128, 8192), (2, .25))
        self.assertEqual(kernels.occupancy(256, 64, 65537), (0, 0.))
        with self.assertRaises(ValueError):
            kernels.occupancy(0, 32, 0)

    def test_sector_alignment_padding_and_broadcast(self):
        # 比较4/5个sector的对齐差异、同址广播，以及stride32冲突被padding33消除。
        self.assertEqual(kernels.access_layout(list(range(32))), (4, 1))
        self.assertEqual(kernels.access_layout(list(range(1, 33))), (5, 1))
        self.assertEqual(kernels.access_layout([0] * 32), (1, 1))
        self.assertEqual(kernels.access_layout([32*i for i in range(32)]), (32, 32))
        self.assertEqual(kernels.access_layout([33*i for i in range(32)])[1], 1)

    def test_gemm_irregular_shapes(self):
        # [7,9]@[9,5]不整除tile3，仍须与dense一致；另测tile1/32与非法归约维。
        g = torch.Generator().manual_seed(101)
        a, b = torch.randn(7, 9, generator=g), torch.randn(9, 5, generator=g)
        for tile in (1, 3, 32):
            actual, _ = kernels.tiled_gemm(a, b, tile)
            torch.testing.assert_close(actual, a @ b)
        with self.assertRaises(ValueError):
            kernels.tiled_gemm(a, b, 0)
        with self.assertRaises(ValueError):
            kernels.tiled_gemm(a, a)

    def test_fusion_values_and_byte_accounting(self):
        # 输入[-2,-1,0,1]输出[1,0,1,4]，四个FP32元素三步/融合读写96/32B。
        output, stats = kernels.fusion_reference(torch.tensor([-2., -1., 0., 1.]))
        torch.testing.assert_close(output, torch.tensor([1., 0., 1., 4.]))
        self.assertEqual(stats, {"separate_model_bytes": 96, "fused_model_bytes": 32})

    def test_attention_mask_order_and_block_edges(self):
        # 三份FP64[7,3]对拍因果/非因果、正常/延迟缩放及逆序KV块，含尾块与全mask块。
        g = torch.Generator().manual_seed(103)
        q, k, v = [torch.randn(7, 3, generator=g, dtype=torch.float64) for _ in range(3)]
        for block in (1, 3, 20):
            for causal in (True, False):
                for threshold in (0, 8):
                    order = list(reversed(range(0, len(k), block)))
                    # 逆序会让早期 query 先收到全 mask 块，必须保持有限且正确。
                    actual, _ = kernels.online_attention(q, k, v, block, causal=causal,
                                                         threshold_bits=threshold, block_order=order)
                    torch.testing.assert_close(actual, kernels.dense_attention(q, k, v, causal), atol=1e-12, rtol=1e-12)

    def test_fa4_threshold_uses_retained_base_not_adjacent_max(self):
        # exp2 分数依次0,3,6,9，邻块只差3，但相对保留基准0累计到9时必须修正。
        q = torch.ones(1, 1, dtype=torch.float64)
        k = torch.tensor([[0.], [3.], [6.], [9.]], dtype=torch.float64) / math.log2(math.e)
        v = torch.tensor([[1.], [-2.], [4.], [8.]], dtype=torch.float64)
        lazy, changes = kernels.online_attention(q, k, v, block=1, threshold_bits=8)
        eager, eager_changes = kernels.online_attention(q, k, v, block=1)
        torch.testing.assert_close(lazy, eager, atol=1e-12, rtol=1e-12)
        self.assertEqual((changes, eager_changes), (1, 3))
        self.assertFalse(torch.allclose(lazy, torch.exp2((q @ k.T)).softmax(-1) @ v))

    def test_online_attention_rejects_incomplete_blocks(self):
        # KV块重复[0,0]相当于漏读/重读；10000bit阈值超范围，两种都必须显式拒绝。
        q = torch.ones(2, 2)
        with self.assertRaises(ValueError):
            kernels.online_attention(q, q, q, block=1, block_order=[0, 0])
        with self.assertRaises(ValueError):
            kernels.online_attention(q, q, q, threshold_bits=10000)


class ScheduleTests(unittest.TestCase):
    """离散事件依赖、资源和单位检查；测试仅断言/返回None，假设tick不代表硬件时间。"""
    def test_pipeline_edges_and_gradients(self):
        # 覆盖单段/单微批/4段8微批；2PM个事件无同stage冲突，真实dW误差<1e-12。
        for p, m in [(1, 1), (4, 1), (2, 2), (4, 8)]:
            events = schedules.one_f_one_b(p, m)
            self.assertEqual(len(events), 2*p*m)
            self.assertEqual(max(e.end for e in events), 2*(m+p-1))
            for s in range(p):
                times = [e.start for e in events if e.stage == s]
                self.assertEqual(len(times), len(set(times)))
            self.assertLess(schedules.verify_pipeline_gradients(events, p, m), 1e-12)
        with self.assertRaises(ValueError):
            schedules.one_f_one_b(0, 3)

    def test_gpipe_and_onef1b_activation_difference(self):
        # 相同4段8微批工作量，GPipe保留8份，而1F1B各段峰值4/3/2/1。
        self.assertEqual(schedules.activation_peaks(schedules.gpipe(4, 8), 4), [8]*4)
        self.assertEqual(schedules.activation_peaks(schedules.one_f_one_b(4, 8), 4), [4, 3, 2, 1])

    def test_bucket_partition_and_start(self):
        # 两桶只在就绪后启动，尾部1ms；重复梯度号和空桶不能被当成合法分区。
        events, tail = schedules.bucket_schedule([1, 10], [10, 10], [[0], [1]], 0, 10)
        self.assertEqual((events, tail), ([[1, 2], [10, 11]], 1))
        with self.assertRaises(ValueError):
            schedules.bucket_schedule([1, 2], [10, 10], [[0], [0]])
        with self.assertRaises(ValueError):
            schedules.bucket_schedule([1], [1], [[]])

    def test_time_union_does_not_add_overlap(self):
        # 空/嵌套/重叠和分离区间共同检查并集12；结束早于开始的区间应报错。
        self.assertEqual(schedules.interval_union([]), 0)
        self.assertEqual(schedules.interval_union([(5, 10), (0, 8), (12, 14), (2, 3)]), 12)
        with self.assertRaises(ValueError):
            schedules.interval_union([(3, 1)])

    def test_waiting_is_not_network_service(self):
        # 到达[110,160]、服务20ms时观测[70,20]，前50ms只等慢rank；单rank不等待。
        result = schedules.collective_arrival([110, 160], 20)
        self.assertEqual(result["observed_collective_ms"], [70, 20])
        self.assertEqual(result["wait_ms"], [50, 0])
        self.assertEqual(schedules.collective_arrival([160], 20)["wait_ms"], [0])

    def test_async_slots_are_not_overwritten(self):
        # 1/2/3槽均须先搬完再算，复用同槽须等前次消费结束；单块总耗时12us。
        for buffers in (1, 2, 3):
            events, _ = schedules.buffer_pipeline(9, buffers=buffers)
            for i, event in enumerate(events):
                self.assertGreaterEqual(event["compute"][0], event["load"][1])
                if i >= buffers:
                    self.assertGreaterEqual(event["load"][0], events[i-buffers]["compute"][1])
        self.assertEqual(schedules.buffer_pipeline(1)[1], 12)

    def test_topology_requires_permutation(self):
        # 相同逻辑TP组在连续/交错物理编号下跨节点数0/2；重复设备号不能构成映射。
        self.assertEqual(schedules.topology_groups()[1], 0)
        self.assertEqual(schedules.topology_groups(physical=[0,4,1,5,2,6,3,7])[1], 2)
        with self.assertRaises(ValueError):
            schedules.topology_groups(physical=[0]*8)


class ResourceTests(unittest.TestCase):
    """账本、真实autograd和标量预算的回归断言；成功返回None，不将估计值冒充GPU测量。"""
    def test_memory_state_is_not_total_peak(self):
        # ZeRO3常驻14GB但重叠峰值24GB；另留1GB余量时不能宣称24GB卡放得下。
        result = resources.memory_ledger()
        self.assertEqual(result["zero_stage_state_GB"], [112, 38.5, 26.25, 14])
        self.assertEqual(result["modeled_peak_GB"], 24)
        self.assertFalse(result["fits_24_decimal_GB_with_1GB_headroom"])

    def test_lifetime_release_before_allocate(self):
        # [0,1)/[1,2)不重叠峰值20B，[0,2)/[1,3)重叠峰值30B，并拒绝逆序区间。
        self.assertEqual(resources.live_peak([("a", 0, 1, 10), ("b", 1, 2, 20)]), 20)
        self.assertEqual(resources.live_peak([("a", 0, 2, 10), ("b", 1, 3, 20)]), 30)
        with self.assertRaises(ValueError):
            resources.live_peak([("a", 1, 0, 10)])

    def test_recompute_gradients_and_extra_forward(self):
        # 同输入的checkpoint路径须少保存张量、额外回放一次，同时保持loss/dX/dW一致。
        result = resources.recompute_experiment()
        self.assertTrue(result["gradient_match"])
        self.assertLess(result["checkpoint_saved_tensor_bytes"], result["normal_saved_tensor_bytes"])
        self.assertEqual(result["forward_invocations"], [1, 2])

    def test_precision_clipping_and_nonfinite_skip(self):
        # 检查FP16缩放与正确裁剪；任一NaN须整步跳过并保留[1,2]，scale=0应拒绝。
        result = resources.mixed_precision_experiment()
        self.assertTrue(result["overflow_skipped"])
        weight = torch.tensor([1., 2.])
        actual, updated = resources.low_precision_step(weight, torch.tensor([float("nan"), 1.]), 1)
        self.assertFalse(updated)
        torch.testing.assert_close(actual, weight)
        with self.assertRaises(ValueError):
            resources.low_precision_step(weight, weight, 0)

    def test_budget_availability_applied_once(self):
        # 可用率从1改.8，墙钟应只乘1/.8一次；MFU=2不是合法有效利用比例。
        a = resources.training_budget(10, 10, 1, 100, .5, 1)
        b = resources.training_budget(10, 10, 1, 100, .5, .8)
        self.assertAlmostEqual(b["wall_days"] / a["wall_days"], 1/.8)
        with self.assertRaises(ValueError):
            resources.training_budget(1, 1, 1, 1, 2)

    def test_input_prefetch_and_padding_loss(self):
        # 11/15有效位置正确归一化；4批6ms准备+10ms计算预取46ms，单批无重叠收益。
        result = resources.input_experiment()
        self.assertEqual((result["serial_ms"], result["prefetch_ms"]), (64, 46))
        self.assertEqual(result["valid_tokens"], 11)
        for prefetch in (True, False):
            self.assertEqual(resources.input_pipeline([30], 10, prefetch)[1], 40)
        self.assertEqual(resources.input_pipeline([30]*3, 10, True)[1], 100)


class RLTests(unittest.TestCase):
    """固定概率表/轨迹记录的诊断测试，断言通过只说明实现口径一致，方法返回None。"""
    def test_three_probability_tables_and_useful_throughput(self):
        # 同权重首步更新比为[1,1]；吞吐变高但因过旧筛选，可用轨迹反而减少。
        result = rl_systems.evaluation_experiment()
        self.assertEqual(result["first_step_update_ratios"], [1, 1])
        self.assertLess(result["async_useful_per_minute"], result["sync_useful_per_minute"])

    def test_unsupported_actions_are_not_clamped(self):
        # 行为概率[1,0]却声称采到动作1必须报错，不能clamp分母伪造重要性比值。
        raw = torch.tensor([[.4, .6]])
        with self.assertRaises(ValueError):
            rl_systems.sampled_ratios(raw, torch.tensor([[1., 0.]]), raw, torch.tensor([1]))
        with self.assertRaises(ValueError):
            rl_systems.probability_tables(raw, temperature=0)

    def test_pass_k_boundaries(self):
        # 全错/全对/选完所有候选三种边界为0/1/1；成功数大于采样数应拒绝。
        self.assertEqual(rl_systems.pass_at_k(4, 0, 2), 0)
        self.assertEqual(rl_systems.pass_at_k(4, 4, 4), 1)
        self.assertEqual(rl_systems.pass_at_k(4, 1, 4), 1)
        with self.assertRaises(ValueError):
            rl_systems.pass_at_k(4, 5, 2)

    def test_updates_and_bf16_visibility(self):
        # 四坐标中仅两处BF16副本可见变化，正负步长抵消使净位移为0。
        result = rl_systems.updates_experiment()
        self.assertEqual(result["counts"]["changed_bf16_copy"], 2)
        self.assertEqual(result["net_displacement"], 0)

    def test_batching_flushes_last_partial_group(self):
        # 5轮按4合批须发送尾部[4]，不能丢最后一轮；低分摊服务不保证低响应。
        result = rl_systems.batched_exchange(5, 4)
        self.assertEqual(result["completed_rounds"], 5)
        self.assertEqual(result["groups"][-1]["rounds"], [4])
        result = rl_systems.communication_experiment()
        self.assertGreater(result["four_rounds"]["mean_response_us"], result["one_round"]["mean_response_us"])


class RestartTests(unittest.TestCase):
    """真实CPU训练快照/恢复演练；临时文件由案例清理，各测试仅断言并返回None。"""
    def test_real_resume_and_incomplete_corrupt_rejection(self):
        # 恢复后7步须逐位一致，未完整发布和摘要不匹配的分片均不得加载。
        result = restart.experiment()
        self.assertEqual(result["resumed_steps_bitwise_equal"], 7)
        self.assertTrue(result["partial_rejected"] and result["corrupt_rejected"])

    def test_snapshot_does_not_alias_live_model(self):
        # 原模型weight[2,3]原地加100后快照不变，证明deepcopy未保留可变参数别名。
        model, opt, sched = restart.make_training()
        state = restart.snapshot(model, opt, sched, {"position": 0})
        before = state["model"]["weight"].clone()
        with torch.no_grad():
            model.weight.add_(100)
        torch.testing.assert_close(state["model"]["weight"], before)

    def test_checkpoint_interval_optimum(self):
        # 120s保存/36000s作业MTBF下sqrt(2CM)优于半倍/双倍间隔，零间隔应拒绝。
        best = math.sqrt(2 * 120 * 36000)
        f = lambda i: restart.checkpoint_overhead(i, 120, 36000, 60)
        self.assertLess(f(best), f(best / 2))
        self.assertLess(f(best), f(best * 2))
        with self.assertRaises(ValueError):
            f(0)


class DistributedTests(unittest.TestCase):
    """依次启动真实两rank Gloo案例，六个子用例失败任何一个都报错；成功返回None。"""
    def test_real_two_rank_gloo_semantics_and_numerical_references(self):
        # 每个用例独立进程组，超时后抛错，不能静默 skip 为“通过”。
        for case in distributed.CASES:
            with self.subTest(case=case):
                results = distributed.run(case)
                self.assertEqual(len(results), 2)


class CatalogTests(unittest.TestCase):
    """只读索引与导入安全性测试，不重生成目录；正常返回None，检查失败交给unittest报告。"""
    def test_exact_routes_and_executable_contract(self):
        # 30条文章恰好映射，argv模块路径须等于file，focus须在源码AST中真实存在。
        rows = json.loads((ROOT / "examples/training/catalog.json").read_text())
        expected_ids = set("""gpu-roofline fsdp-zero-sharding diagnose-gpu-step rl-systems-and-experiments
            rl-training-evaluation gpu-warp-occupancy gpu-memory-coalescing gpu-gemm-tiling gpu-kernel-fusion
            training-flashattention-io gpu-profile-timeline ddp-gradient-buckets distributed-training-memory
            training-collectives tensor-parallel-linear pipeline-parallel-schedule sequence-parallel-activations
            context-parallel-ring expert-parallel-routing training-rank-topology training-memory-budget
            activation-recompute training-mixed-precision training-compute-mfu training-input-pipeline
            training-checkpoint-restart training-flashattention3-pipeline training-deepep-communication
            training-flashattention4 design-training-budget""".split())
        self.assertEqual(len(rows), 30)
        self.assertEqual({r["id"] for r in rows}, expected_ids)
        self.assertEqual(len({r["source"] for r in rows}), 30)
        required = {"id", "source", "title", "kind", "file", "argv", "focus", "expect", "note"}
        for row in rows:
            with self.subTest(source=row["source"]):
                self.assertEqual(set(row), required)
                self.assertEqual(Path(row["source"]).stem, row["id"])
                self.assertIn(row["kind"], ("runnable", "shared", "reading"))
                if row["kind"] == "reading":
                    self.assertEqual((row["file"], row["focus"], row["argv"], row["expect"]), ("", "", [], ""))
                else:
                    source = ROOT / row["file"]
                    self.assertTrue(source.is_file())
                    self.assertEqual(row["argv"][:2], ["python", "-m"])
                    self.assertEqual(row["argv"][2].replace(".", "/") + ".py", row["file"])
                    functions = {node.name for node in ast.walk(ast.parse(source.read_text())) if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
                    self.assertIn(row["focus"], functions)
                    self.assertTrue(row["expect"] and row["note"])
        counts = {}
        for row in rows:
            key = tuple(row["argv"])
            counts[key] = counts.get(key, 0) + 1
        for row in rows:
            self.assertEqual(row["kind"] == "shared", counts[tuple(row["argv"])] > 1)

    def test_imports_have_no_process_or_gpu_side_effects(self):
        # 新解释器把CUDA初始化替换成抛错，导入后stdout为空且子进程数不变才算无副作用。
        script = """
import contextlib, io, importlib, torch, torch.multiprocessing as mp
before = len(mp.active_children())
torch.cuda.init = lambda: (_ for _ in ()).throw(AssertionError('unexpected CUDA init'))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    for name in ['kernels','distributed','schedules','resources','restart','rl_systems']:
        importlib.import_module('examples.training.' + name)
assert not buf.getvalue()
assert len(mp.active_children()) == before
"""
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True, timeout=30)


if __name__ == "__main__":
    unittest.main()
