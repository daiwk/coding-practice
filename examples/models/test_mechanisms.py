"""从仓库根：python -m unittest examples.models.test_mechanisms -v。"""

import contextlib
import importlib
import io
import json
import math
from pathlib import Path
import unittest

import torch

from .attention import WindowCache, indexed_attention, latent_attention, window_case
from .decoding import (Trie, best_of_n_exact, constrained_beam, inverse_cdf,
                       sampling_distribution)
from .diffusion import MASK, corrupt, toy_predictor, unmask
from .resources import CacheTerm, attention_budget, cache_breakdown
from .state import chunked_scan, scan, structured_scan
from .training import aggregate_policy_terms, mixed_group_probability, mtp_loss
from .workflows import (Task, audio_buffer, budget_curve, generation_budget,
                        sample_video, schedule)


class SamplingTests(unittest.TestCase):
    """无共享模型状态的采样回归；各test仅接收self，断言成功返回None。"""

    def test_nucleus_boundary_and_order(self):
        """用四项概率核验p=.8跨阈值项保留，以及先k后p会改变支持集。"""
        logits = [math.log(p) for p in [.5, .3, .15, .05]]
        self.assertEqual(sampling_distribution(logits, top_p=.8)[2:], [0, 0])
        self.assertAlmostEqual(sampling_distribution(logits, top_p=.8)[0], .625)
        self.assertEqual(sampling_distribution(logits, top_k=2, top_p=.6), [1, 0, 0, 0])
        self.assertGreater(sampling_distribution(logits, top_p=.6)[1], 0)

    def test_temperature_and_stable_ties(self):
        """用同分和极端logit核验ID平局顺序、温度平滑及非法参数拒绝。"""
        self.assertEqual(sampling_distribution([1., 1., 1.], top_k=1), [1., 0., 0.])
        self.assertLess(sampling_distribution([10000., 9999.], 2)[0],
                        sampling_distribution([10000., 9999.], .5)[0])
        self.assertEqual(sampling_distribution([1e308, -1e308], 1e-308), [1., 0.])
        for kwargs in [{"temperature": 0}, {"top_p": 0}, {"top_k": 0}, {"top_p": float("nan")}]:
            with self.assertRaises(ValueError):
                sampling_distribution([1., 2.], **kwargs)

    def test_inverse_cdf_half_open_and_zero_mass(self):
        """在U=0、.625及紧邻1处核验半开CDF、零质量跳过和分布校验。"""
        self.assertEqual(inverse_cdf([0, .625, .375, 0], 0), 1)
        self.assertEqual(inverse_cdf([0, .625, .375, 0], .625), 2)
        self.assertEqual(inverse_cdf([0, .625, .375, 0], math.nextafter(1., 0.)), 2)
        with self.assertRaises(ValueError):
            inverse_cdf([.4, .4], .5)


class ConstraintTests(unittest.TestCase):
    """固定小Trie的评分/搜索/EOS回归；不保存缓存，各test无返回值或外部副作用。"""

    @staticmethod
    def example(pa=.6):
        """给首词概率pa返回三个前缀对应的全词表概率dict，B下合法质量固定.1。"""
        return {(): {"A": pa, "B": 1-pa}, ("A",): {"1": .6, "2": .4},
                ("B",): {"1": .1, "2": .9}}

    def test_same_leaves_different_objectives(self):
        """固定A1/A2/B1三叶，核验两种评分的赢家和总概率质量.64/1。"""
        trie = Trie([("A", "1"), ("A", "2"), ("B", "1")])
        raw = constrained_beam(trie, self.example().__getitem__, 3)
        local = constrained_beam(trie, self.example().__getitem__, 3, True)
        self.assertEqual(raw[0][0], ("A", "1"))
        self.assertEqual(local[0][0], ("B", "1"))
        self.assertEqual({p for p, _ in raw}, {p for p, _ in local})
        self.assertAlmostEqual(sum(math.exp(s) for _, s in raw), .64)
        self.assertAlmostEqual(sum(math.exp(s) for _, s in local), 1)

    def test_search_loss_not_score_definition(self):
        """令首位P(A)=.45，核验束宽1先选B并错过全搜索最优A1。"""
        trie = Trie([("A", "1"), ("A", "2"), ("B", "1")])
        full = constrained_beam(trie, self.example(.45).__getitem__, 3)
        narrow = constrained_beam(trie, self.example(.45).__getitem__, 1)
        self.assertEqual(full[0][0], ("A", "1"))
        self.assertEqual(narrow[0][0], ("B", "1"))

    def test_terminal_prefix_and_zero_legal_mass(self):
        """用前缀冲突及显式EOS树检查终止概率.5计分、零合法质量不展开。"""
        with self.assertRaises(ValueError):
            Trie([("A",), ("A", "B")])
        trie = Trie([("A", "EOS"), ("A", "B", "EOS")])
        probs = {(): {"A": 1.}, ("A",): {"B": .2, "EOS": .8},
                 ("A", "B"): {"EOS": .5, "X": .5}}
        found = constrained_beam(trie, probs.__getitem__, 2)
        self.assertEqual([p for p, _ in found], [("A", "EOS"), ("A", "B", "EOS")])
        self.assertAlmostEqual(math.exp(found[1][1]), .1)  # 显式包含EOS的.5，而非默认为1。
        self.assertEqual(constrained_beam(Trie([("A",)]), lambda _: {"A": 0., "X": 1.}, 1), [])


class BestOfNTests(unittest.TestCase):
    """只枚举离散事件、不调用模型的验证器回归；test断言成功均返回None。"""

    def test_perfect_blind_and_anti_verifier(self):
        """固定p=.4、N=4枚举三类验证器，核验交付率与候选覆盖率的差别。"""
        ideal = best_of_n_exact(4, [.4], 1, 0)
        blind = best_of_n_exact(4, [.4], .5, .5)
        anti = best_of_n_exact(4, [.4], 0, 1)
        self.assertAlmostEqual(ideal["selected"], .8704)
        self.assertAlmostEqual(blind["selected"], .4)
        self.assertLess(anti["selected"], .4)
        for result in [ideal, blind, anti]:
            self.assertLessEqual(result["selected"], result["oracle"] + 1e-12)

    def test_correlation_and_extremes(self):
        """用共享难度0/.8及全对、全错、单候选边界核验Best-of-N概率。"""
        correlated = best_of_n_exact(4, [0, .8], 1, 0)
        self.assertLess(correlated["oracle"], correlated["iid_marginal_oracle"])
        self.assertEqual(best_of_n_exact(4, [0], 1, 0)["selected"], 0)
        self.assertEqual(best_of_n_exact(4, [1], 0, 1)["selected"], 1)
        self.assertAlmostEqual(best_of_n_exact(1, [.4], .7, .2)["selected"], .4)


class ResourceTests(unittest.TestCase):
    """纯整数资源分类账回归，无张量状态；每项测试只断言、不打印并返回None。"""

    def test_round_up_window_and_shared_copies(self):
        """用压缩、窗口、共享三项手算450字节，核验空历史仍计固定状态。"""
        terms = [CacheTerm("compressed", 2, 10, compression=4),
                 CacheTerm("window", 5, 10, window=3),
                 CacheTerm("shared", 12, 7, shared=True)]
        result = cache_breakdown(5, 2, terms)
        self.assertEqual(result["bytes_by_type"], {"compressed": 80, "window": 300, "shared": 70})
        self.assertEqual(result["total_bytes"], 450)
        zero = cache_breakdown(0, 1, [CacheTerm("fixed", 3, fixed_bytes=8)])
        self.assertEqual(zero["total_bytes"], 24)

    def test_memory_counterexamples(self):
        """检查短历史和零层共享的字节账，拒绝零压缩率及重复类别名。"""
        self.assertEqual(cache_breakdown(2, 1, [CacheTerm("local", 5, 1, window=3)])["total_bytes"], 10)
        # 层间共享不等于并发请求共享；零层也不应凭shared造出一个副本。
        self.assertEqual(cache_breakdown(10, 1, [CacheTerm("none", 0, 99, shared=True)])["total_bytes"], 0)
        with self.assertRaises(ValueError):
            cache_breakdown(10, 1, [CacheTerm("bad", 1, 1, compression=0)])
        with self.assertRaises(ValueError):
            cache_breakdown(10, 1, [CacheTerm("duplicate", 1), CacheTerm("duplicate", 2)])

    def test_fixed_token_budget_and_tail(self):
        """核验固定token预算的长度成本比例，按4/4/2精算10-token尾块。"""
        self.assertEqual(attention_budget(2**20, 8192, 4096)["forward_flops"],
                         8 * attention_budget(2**20, 1024, 4096)["forward_flops"])
        tail = attention_budget(10, 4, 2)
        self.assertEqual(tail["full_sequences"], 2)
        self.assertEqual(tail["tail_tokens"], 2)
        self.assertEqual(tail["forward_flops"], 4 * 2 * (2 * 16 + 4))
        self.assertLess(tail["forward_flops"], tail["approx_4DSH"])


class AttentionTests(unittest.TestCase):
    """CPU浮点注意力/缓存回归，张量在各test内构造；成功返回None，不持久化模型。"""

    def test_latent_forward_and_gradients(self):
        """用seed19的float64矩阵对照MLA内容输出[2,5]及四项梯度。

        Q/latent/Uk/Uv分别为[2,6]/[7,3]/[3,6]/[3,5]，另证sqrt(3)误缩放不等价。
        """
        generator = torch.Generator().manual_seed(19)
        q, c, uk, uv = [torch.randn(*s, generator=generator, dtype=torch.float64, requires_grad=True)
                        for s in [(2, 6), (7, 3), (3, 6), (3, 5)]]
        direct = ((q @ (c @ uk).T / math.sqrt(6)).softmax(-1) @ (c @ uv))
        absorbed = latent_attention(q, c, uk, uv)
        torch.testing.assert_close(direct, absorbed)
        # 两条图对同一个平方和标量求导，四个梯度依次与q/c/uk/uv形状一致。
        # retain_graph只为共享叶张量的第二次求导保留图，不是在累积参数更新。
        g1 = torch.autograd.grad(direct.square().sum(), (q, c, uk, uv), retain_graph=True)
        g2 = torch.autograd.grad(absorbed.square().sum(), (q, c, uk, uv))
        for left, right in zip(g1, g2):
            torch.testing.assert_close(left, right)
        # 若误按潜维C缩放，softmax温度改变，结合律本身不能修复它。
        wrong = ((q @ uk.T @ c.T / math.sqrt(3)).softmax(-1) @ c) @ uv
        self.assertFalse(torch.allclose(wrong, direct))

    def test_sparse_causal_and_all_positions_reference(self):
        """以单维查询和3行KV核验未来高分不可见、选满2个位置等于dense。"""
        q = torch.tensor([1.], dtype=torch.float64)
        keys = torch.tensor([[1.], [2.], [100.]], dtype=torch.float64)
        values = keys.clone()
        result, positions = indexed_attention(q, keys, values, torch.tensor([1., 2., 999.]), 2, 2)
        expected = (keys[:2, 0].softmax(0) * values[:2, 0]).sum()
        torch.testing.assert_close(result[0], expected)
        self.assertNotIn(2, positions.tolist())
        with self.assertRaises(ValueError):
            indexed_attention(q, keys, values, torch.ones(3), 3, 2)

    def test_ring_buffer_real_reuse(self):
        """用容量1的单维缓存写入8次，核验位置7的KV和底层地址真实复用。"""
        self.assertEqual(window_case()["final_positions"], [6, 7, 8])
        cache = WindowCache(1, 1, 1)
        with self.assertRaises(ValueError):
            cache.read()
        pointer = cache.keys.data_ptr()
        for i in range(8):
            cache.append(torch.tensor([float(i)]), torch.tensor([-float(i)]))
        keys, values, positions = cache.read()
        self.assertEqual((keys.item(), values.item(), positions.item()), (7, -7, 7))
        self.assertEqual(cache.keys.data_ptr(), pointer)


class TrainingTests(unittest.TestCase):
    """监督边界与损失计权回归；无共享参数，各test只断言和求局部梯度、返回None。"""

    def test_mtp_documents_padding_and_gradient_mask(self):
        """构造含两文档和padding的[1,5]序列，核验三头计数[2,0,0]及梯度屏蔽。"""
        tokens = torch.tensor([[0, 1, 0, 1, -100]])
        docs = torch.tensor([[0, 0, 1, 1, -1]])
        heads = [torch.zeros(1, 5, 2, dtype=torch.float64, requires_grad=True) for _ in range(3)]
        total, _, counts = mtp_loss(heads, tokens, docs)
        self.assertEqual(counts, [2, 0, 0])
        self.assertAlmostEqual(total.item(), math.log(2))
        total.backward()
        self.assertTrue(torch.equal(heads[0].grad[0, 1], torch.zeros(2, dtype=torch.float64)))
        self.assertTrue(torch.equal(heads[0].grad[0, 3:], torch.zeros(2, 2, dtype=torch.float64)))

    def test_mtp_no_crossing_repeated_document_ids(self):
        """用文档ID序列0/0/1/0/0核验不可跨段配对，拒绝无主任务标签的批次。"""
        tokens = torch.tensor([[0, 1, 0, 1, 0]])
        docs = torch.tensor([[0, 0, 1, 0, 0]])
        _, _, counts = mtp_loss([torch.zeros(1, 5, 2)] * 4, tokens, docs)
        self.assertEqual(counts, [2, 0, 0, 0])
        with self.assertRaises(ValueError):
            mtp_loss([torch.zeros(1, 1, 2)], torch.zeros(1, 1, dtype=torch.long),
                     torch.zeros(1, 1, dtype=torch.long))

    def test_mtp_auxiliary_weight_changes_only_auxiliary_gradients(self):
        """对[1,4,2]两头logits设辅助权重0，核验计数3/2且仅主头梯度非零。"""
        tokens = torch.tensor([[0, 1, 0, 1]])
        docs = torch.zeros_like(tokens)
        heads = [torch.zeros(1, 4, 2, requires_grad=True) for _ in range(2)]
        total, _, counts = mtp_loss(heads, tokens, docs, 0)
        self.assertEqual(counts, [3, 2])
        total.backward()
        self.assertGreater(heads[0].grad.abs().sum().item(), 0)
        self.assertEqual(heads[1].grad.abs().sum().item(), 0)

    def test_mixed_groups(self):
        """手算p=.5、组大小4的混合概率.875，核验全对/全错/单候选边界。"""
        self.assertEqual(mixed_group_probability(.5, 4), .875)
        for p, size in [(0, 4), (1, 4), (.3, 1)]:
            self.assertAlmostEqual(mixed_group_probability(p, size), 0)

    def test_dapo_mask_denominator_and_local_mean_counterexample(self):
        """在[2,3]贡献张量中分别留1和3项，核验分母差异及NaN/inf屏蔽梯度。"""
        mask = torch.tensor([[True, False, False], [True, True, True]])
        terms = torch.tensor([[1., float("nan"), float("inf")], [3., 3., 3.]], requires_grad=True)
        response = aggregate_policy_terms(terms, mask, "response")
        token = aggregate_policy_terms(terms, mask, "token")
        self.assertEqual(response.item(), 2)
        self.assertEqual(token.item(), 2.5)
        token.backward()
        self.assertEqual(terms.grad[0, 1].item(), 0)
        self.assertEqual(terms.grad[0, 0].item(), .25)
        with self.assertRaises(ValueError):
            aggregate_policy_terms(terms, torch.zeros_like(mask), "token")


class StateTests(unittest.TestCase):
    """状态序列的数值/梯度回归，无跨测试缓存；test断言通过后返回None。"""

    def test_zero_one_and_nonzero_initial(self):
        """用[3,2]输入、非零[2]初态核验保留率0/1/混合及块长1/2/5的等价性。"""
        x = torch.tensor([[1., -2.], [0., 1.], [2., 1.]], dtype=torch.float64)
        initial = torch.tensor([2., 3.], dtype=torch.float64)
        for a in [torch.zeros(3), torch.ones(3), torch.tensor([.8, 0., 1.])]:
            a = a.double()
            sequential = scan(x, a, initial)
            for chunk in [1, 2, 5]:
                torch.testing.assert_close(sequential, chunked_scan(x, a, initial, chunk))
            torch.testing.assert_close(sequential, structured_scan(x, a, initial))
        torch.testing.assert_close(scan(x, torch.zeros(3).double(), initial), x)
        torch.testing.assert_close(scan(x, torch.ones(3).double(), initial), x.cumsum(0) + initial)

    def test_chunk_gradients_and_empty_stream(self):
        """以seed7的float64流[7,2]分3/3/1块，对照三项梯度并检查空流[0,2]。"""
        generator = torch.Generator().manual_seed(7)
        x = torch.randn(7, 2, generator=generator, dtype=torch.float64, requires_grad=True)
        a = torch.full((7,), .8, dtype=torch.float64, requires_grad=True)
        initial = torch.tensor([.5, -.3], dtype=torch.float64, requires_grad=True)
        left = scan(x, a, initial)
        right = chunked_scan(x, a, initial, 3)
        grad1 = torch.autograd.grad(left.square().sum(), (x, a, initial), retain_graph=True)
        grad2 = torch.autograd.grad(right.square().sum(), (x, a, initial))
        for actual, expected in zip(grad1, grad2):
            torch.testing.assert_close(actual, expected)
        self.assertEqual(chunked_scan(x[:0], a[:0], initial, 3).shape, (0, 2))


class DiffusionTests(unittest.TestCase):
    """脚本预测器的离散掩码状态机回归，非语言质量评测；test均无返回值。"""

    def test_schedule_confidence_and_nondivisible(self):
        """从12和24个掩码核验4轮/5轮日程，首轮按置信度确认位置1/3/5。"""
        output = unmask([MASK] * 12, 4, toy_predictor)
        self.assertEqual([r["remaining_masks"] for r in output["trace"]], [9, 6, 3, 0])
        self.assertEqual(output["trace"][0]["confirmed_positions"], [1, 3, 5])
        tail = unmask([MASK] * 24, 5, toy_predictor)
        self.assertEqual([r["remaining_masks"] for r in tail["trace"]], [20, 15, 10, 5, 0])
        self.assertEqual(tail["processed_positions"], 120)

    def test_known_tokens_and_excess_rounds(self):
        """用[9,MASK,MASK]检查5轮还原保护prompt，无掩码不调用且负ID被拒绝。"""
        initial = [9, MASK, MASK]
        result = unmask(initial, 5, toy_predictor)
        self.assertEqual(initial, [9, MASK, MASK])
        self.assertEqual(result["tokens"], [9, 1, 0])
        self.assertEqual(unmask([4], 4, lambda _: self.fail("无掩码不应调用预测器"))["predictor_calls"], 0)
        with self.assertRaises(ValueError):
            unmask([MASK], 1, lambda _: [(MASK, .9)])

    def test_corruption_boundaries_and_seed(self):
        """用ID列表[0,1,2,3]核验掩码概率0/1边界及同种子.5破坏可复现。"""
        tokens = [0, 1, 2, 3]
        self.assertEqual(corrupt(tokens, 0), tokens)
        self.assertEqual(corrupt(tokens, 1), [MASK] * 4)
        self.assertEqual(corrupt(tokens, .5), corrupt(tokens, .5))


class WorkflowTests(unittest.TestCase):
    """预算、视频、缓冲、DAG的确定性回归；各test构造本地数据并返回None。"""

    def test_budget_curve_diminishing_returns(self):
        """比较0/500/1000-token预算边际收益，区分超预算、显式结束和流耗尽。"""
        first, middle, last = [budget_curve(n) for n in [0, 500, 1000]]
        self.assertEqual(first["assumed_success"], .3)
        self.assertEqual(middle["think_seconds"], 10)
        self.assertGreater(middle["assumed_success"] - first["assumed_success"],
                           last["assumed_success"] - middle["assumed_success"])
        self.assertEqual(generation_budget(["unit", "unit", "end"], 1)["finish_reason"], "length")
        self.assertEqual(generation_budget(["unit", "end"], 1)["finish_reason"], "end")
        self.assertEqual(generation_budget([], 1)["finish_reason"], "stream_exhausted")

    def test_video_half_open_and_invisible_short_event(self):
        """用10秒视频和.5秒间隔核验20帧、空视频、短尾及.21到.29秒事件漏采。"""
        output = sample_video(10, .5, 256)
        self.assertEqual(output["frames"], 20)
        self.assertEqual(output["timestamps_seconds"][-1], 9.5)
        self.assertEqual(output["visual_tokens_without_timestamps"], 5120)
        self.assertEqual(sample_video(0, .5, 256)["frames"], 0)
        self.assertEqual(sample_video(1.1, .5, 256)["frames"], 3)
        self.assertFalse(any(.21 <= t < .29 for t in output["timestamps_seconds"]))

    def test_buffer_starvation_and_jitter(self):
        """用供给比.8及抖动到达序列区分持续欠载与延迟卡顿，拒绝倒序时间。"""
        slow = audio_buffer([(i * .5, .4) for i in range(1, 21)], .5)
        more_buffer = audio_buffer([(i * .5, .4) for i in range(1, 21)], 1.)
        self.assertGreater(slow["stall_seconds_before_last_arrival"], 0)
        self.assertGreater(more_buffer["first_underrun_seconds"], slow["first_underrun_seconds"])
        # 总产出够多但第二块来得晚，平均供给>=1仍会有中途欠载。
        jitter = audio_buffer([(0., .2), (1., 1.8)], .1)
        self.assertGreater(jitter["stall_seconds_before_last_arrival"], 0)
        self.assertEqual(audio_buffer([(.5, .5), (1., .5)], .5)["stall_seconds_before_last_arrival"], 0)
        with self.assertRaises(ValueError):
            audio_buffer([(1., .5), (.5, .5)], 0)

    def test_dag_dependencies_parallelism_and_cycles(self):
        """构造5节点DAG核验1/3槽工期29/15秒及依赖顺序，另检查串行链、空图、环。"""
        tasks = [Task("plan", 2), Task("a", 6, ("plan",)), Task("b", 8, ("plan",)),
                 Task("c", 10, ("plan",)), Task("merge", 3, ("a", "b", "c"))]
        self.assertEqual(schedule(tasks, 1)["makespan_seconds"], 29)
        parallel = schedule(tasks, 3)
        self.assertEqual(parallel["makespan_seconds"], 15)
        times = {r["task"]: r for r in parallel["schedule"]}
        for task in tasks:
            for dep in task.dependencies:
                self.assertGreaterEqual(times[task.name]["start"], times[dep]["end"])
        chain = [Task("a", 2), Task("b", 3, ("a",)), Task("c", 4, ("b",))]
        self.assertEqual(schedule(chain, 8)["makespan_seconds"], 9)
        self.assertEqual(schedule([], 1)["makespan_seconds"], 0)
        with self.assertRaises(ValueError):
            schedule([Task("a", 1, ("b",)), Task("b", 1, ("a",))], 2)


class CatalogTests(unittest.TestCase):
    """目录映射与导入副作用检查；不更新catalog或生成索引，test成功返回None。"""

    def test_contract_and_imports_have_no_output_or_rng_effect(self):
        """读取19条catalog核验字段与入口，重载模块时断言无输出且CPU RNG不变。"""
        root = Path(__file__).resolve().parents[2]
        catalog = json.loads(Path(__file__).with_name("catalog.json").read_text())
        self.assertEqual(len(catalog), 19)
        expected_ids = {"decoding-sampling", "constrained-beam-search", "test-time-best-of-n",
                        "model-deepseek-v2", "model-deepseek-v3", "model-deepseek-r1",
                        "model-deepseek-v32", "model-deepseek-v4", "model-deepseek-v41",
                        "model-qwen3", "model-qwen3-next", "model-qwen3-vl", "model-qwen35-omni",
                        "model-kimi-k25", "model-dapo", "model-mamba2", "model-gemma3",
                        "model-llada", "model-llama3"}
        self.assertEqual({row["id"] for row in catalog}, expected_ids)
        self.assertEqual(len({row["source"] for row in catalog}), 19)
        for row in catalog:
            self.assertEqual(set(row), {"id", "source", "title", "kind", "file", "argv",
                                        "focus", "expect", "note"})
            self.assertEqual(row["id"], Path(row["source"]).stem)
            self.assertIn(row["kind"], ["runnable", "shared", "reading"])
            self.assertTrue(row["note"])
            if row["kind"] == "reading":
                self.assertEqual((row["file"], row["focus"], row["argv"], row["expect"]), ("", "", [], ""))
                continue
            self.assertTrue((root / row["file"]).is_file())
            self.assertEqual(row["argv"][:2], ["python", "-m"])
            self.assertTrue(all(isinstance(arg, str) and ";" not in arg for arg in row["argv"]))
            state = torch.random.get_rng_state()
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                module = importlib.import_module(row["argv"][2])
                importlib.reload(module)
            self.assertEqual(output.getvalue(), "")
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            self.assertTrue(callable(getattr(module, row["focus"])))
            self.assertEqual(Path(module.__file__).resolve(), (root / row["file"]).resolve())
            self.assertTrue(row["expect"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
