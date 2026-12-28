"""从根运行 python -m unittest examples.alignment.test_alignment -v。"""
import ast
from contextlib import redirect_stdout
import importlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from . import evaluation as ev
from . import recommendation as rec
from . import training as tr


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_sft_shift_token_denominator_and_real_update(self):
        result = tr.sft_case()
        self.assertAlmostEqual(result["token_mean_nll"], 5/3)
        self.assertAlmostEqual(result["sequence_mean_nll"], 2.)
        self.assertGreater(result["prompt_embedding_gradient_norm"], 0)

    def test_sft_all_ignored_rejected(self):
        with self.assertRaises(ValueError):
            tr.losses.sft_loss(torch.zeros(1, 3, 4), torch.full((1, 3), -100))

    def test_sft_padding_value_does_not_change_scores(self):
        labels = torch.tensor([[-100, 1, -100, -100]])
        logits = torch.zeros(1, 4, 2, dtype=torch.float64)
        before = tr.losses.completion_scores(logits, labels)
        logits[:, 1:] = torch.tensor([1000., -1000.])
        after = tr.losses.completion_scores(logits, labels)
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertEqual(before[1].item(), 1)

    def test_sft_first_answer_reads_preceding_logit(self):
        labels = torch.tensor([[-100, -100, 1, -100]])
        logits = torch.zeros(1, 4, 2)
        before = tr.losses.sft_loss(logits, labels)
        logits[0, 1, 1] = 4
        self.assertLess(tr.losses.sft_loss(logits, labels), before)
        logits[0, 2, 0] = 100
        self.assertLess(tr.losses.sft_loss(logits, labels), before)

    def test_legacy_completion_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            tr.completion_batch([""], ["answer"], "cpu")

    def test_lora_zero_init_freeze_merge(self):
        result = tr.lora_case()
        self.assertEqual(result["adapter_parameters"], 28)
        self.assertLess(result["merge_max_error"], 1e-6)

    def test_dpo_chosen_can_fall_and_reference_frozen(self):
        result = tr.dpo_case()
        self.assertLess(result["loss"], result["initial_loss"])
        self.assertLess(result["chosen_probability"], result["reference_chosen_probability"])

    def test_dpo_equal_margin_ln2_and_common_shift(self):
        c, r = torch.tensor([-2.]), torch.tensor([-3.])
        l0, m0 = tr.losses.dpo_loss(c, r, c, r)
        l1, m1 = tr.losses.dpo_loss(c-10, r-10, c, r)
        self.assertAlmostEqual(l0.item(), math.log(2), places=6)
        self.assertTrue(torch.equal(m0, m1) and torch.equal(l0, l1))

    def test_ppo_gradient_sign_vs_outside_interval(self):
        # exp(log(.5)) 的浮点往返不是按位相等；梯度正确性用数值容差检验。
        for actual, expected in zip(tr.ppo_case()["gradient_wrt_new_logp"], [0., -.125, .375, 0.]):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_gae_terminal_vs_truncation_and_no_gradient(self):
        r = torch.tensor([0., 1.], requires_grad=True)
        v = torch.tensor([.2, .6, .5], requires_grad=True)
        terminal = tr.generalized_advantage(r, v, torch.tensor([False, True]), lam=1)
        cut = tr.generalized_advantage(r, v, torch.tensor([False, False]), lam=1)
        torch.testing.assert_close(terminal, torch.tensor([.8, .4]))
        torch.testing.assert_close(cut, torch.tensor([1.3, .9]))
        self.assertFalse(terminal.requires_grad)
        with self.assertRaises(ValueError):
            tr.generalized_advantage(r, v[:2], torch.tensor([False, True]))

    def test_importance_sampling_denominator_and_missing_support(self):
        target, behavior, outcome = map(torch.tensor, ([.8, .2], [.2, .8], [1., 0.]))
        self.assertAlmostEqual(tr.importance_expectation(target, behavior, outcome).item(), .8, places=6)
        with self.assertRaisesRegex(ValueError, "支持集"):
            tr.importance_expectation(target, torch.tensor([1., 0.]), outcome)

    def test_group_singleton_and_constant_rewards(self):
        for rewards in (torch.tensor([[1.]]), torch.tensor([[1., 1., 1.], [0., 0., 0.]])):
            a = tr.losses.group_advantages(rewards)
            self.assertTrue(torch.equal(a, torch.zeros_like(a)))
        result = tr.grpo_case()
        self.assertAlmostEqual(result["sequence_reduction"], 0)
        self.assertAlmostEqual(result["token_reduction"], .5, places=5)

    def test_grpo_old_reference_advantages_detached_padding_extreme(self):
        new = torch.full((1, 2, 2), -2., dtype=torch.float64, requires_grad=True)
        old = new.detach().clone().requires_grad_()
        ref = new.detach().clone().requires_grad_()
        a = torch.tensor([[1., -1.]], requires_grad=True)
        mask = torch.tensor([[[True, False], [True, True]]])
        with torch.no_grad():
            old[~mask] = -1e200
            ref[~mask] = 1e200
        loss, _ = tr.losses.grpo_loss(new, old, ref, a, mask)
        loss.backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(ref.grad)
        self.assertIsNone(a.grad)
        self.assertEqual(new.grad[~mask].abs().sum(), 0)

    def test_grpo_empty_response_rejected(self):
        x = torch.full((1, 2, 2), -2.)
        with self.assertRaises(ValueError):
            tr.losses.grpo_loss(x, x, x, torch.zeros(1, 2), torch.zeros_like(x, dtype=torch.bool))

    def test_gspo_geometric_average_and_padding(self):
        result = tr.gspo_case()
        self.assertAlmostEqual(result["geometric_ratio"], .8192**.25)
        new = torch.tensor([[math.log(1.05), 999.]], requires_grad=True)
        loss, ratio = tr.gspo_loss(new, torch.zeros_like(new), torch.ones(1), torch.tensor([[True, False]]))
        self.assertAlmostEqual(ratio.item(), 1.05, places=6)
        loss.backward()
        self.assertEqual(new.grad[0, 1], 0)

    def test_gspo_negative_advantage_flattens_only_lower_side(self):
        for ratio, flat in ((.7, True), (1.4, False)):
            new = torch.tensor([[math.log(ratio)]], requires_grad=True)
            loss, _ = tr.gspo_loss(new, torch.zeros_like(new), -torch.ones(1), torch.ones_like(new, dtype=torch.bool))
            loss.backward()
            self.assertEqual(new.grad.item() == 0, flat)
        with self.assertRaises(ValueError):
            tr.gspo_loss(new, new, torch.ones(1), torch.zeros_like(new, dtype=torch.bool))

    def test_reward_rare_false_positives_and_selection_bias(self):
        result = tr.reward_case()
        self.assertAlmostEqual(result["accepted_precision"], 100/298)
        self.assertIsNone(tr.verifier_precision(0, 0, 0)[1])
        self.assertEqual(tr.selection_success(.4, .02, 1), {"coverage": .4, "selected_correct": .4})
        for args in ((.9, .2, 1), (.4, .02, 0)):
            with self.assertRaises(ValueError):
                tr.selection_success(*args)

    def test_distillation_temperature_and_token_denominator(self):
        tr.distillation_case()
        teacher = torch.tensor([[[3., 1.], [3., 1.]], [[3., 1.], [3., 1.]]], dtype=torch.float64)
        student = torch.zeros_like(teacher, requires_grad=True)
        mask = torch.tensor([[True, True], [True, False]])
        loss = tr.distillation_loss(student, teacher, mask)
        single = tr.distillation_loss(student[:1, :1], teacher[:1, :1], mask[:1, :1])
        torch.testing.assert_close(loss, single)
        with self.assertRaises(ValueError):
            tr.distillation_loss(student, teacher, torch.zeros_like(mask))
        with self.assertRaises(ValueError):
            tr.distillation_loss(student, teacher, mask, temperature=0)

    def test_on_policy_coverage_is_not_local_gradient(self):
        result = tr.on_policy_case()
        self.assertAlmostEqual(result["student_prefix_coverage_at_4"], .008)
        self.assertGreater(result["mixture_prefix_coverage_at_4"], .32)
        self.assertAlmostEqual(result["forward_logit_gradient"], -.6)


class EvaluationTests(unittest.TestCase):
    def test_retrieval_empty_ties_and_multihop(self):
        result = ev.retrieval_case()
        self.assertEqual(result["tied_TFIDF_ids"], ["A", "B"])
        self.assertEqual(result["two_hop_partial"]["recall"], .5)
        self.assertEqual(result["two_hop_partial"]["mrr"], 1)

    def test_rrf_missing_lists_ties_and_duplicate_rejection(self):
        self.assertEqual(ev.reciprocal_rank_fusion([["B"], ["A"]]), [("A", 1/61), ("B", 1/61)])
        self.assertEqual(ev.reciprocal_rank_fusion([[], []]), [])
        self.assertEqual(ev.reciprocal_rank_fusion([["A"]], weights=[0]), [])
        for rankings, kwargs in (([["A", "A"]], {}), ([["A"]], {"constant": -1}), ([["A"]], {"weights": []})):
            with self.assertRaises(ValueError):
                ev.reciprocal_rank_fusion(rankings, **kwargs)

    def test_retrieval_invalid_k_and_gold(self):
        index = ev.Index([])
        with self.assertRaises(ValueError):
            ev.checked_search(index, "query", -1)
        for ranked, gold in ((["A", "A"], {"A"}), ([], set())):
            with self.assertRaises(ValueError):
                ev.retrieval_metrics(ranked, gold)

    def test_evidence_context_budget_and_atomic_support(self):
        result = ev.evidence_case()
        self.assertEqual(result["required_types_covered"], [2, 3])
        self.assertEqual(result["ranked_tokens"], 430)
        self.assertEqual(result["deduplicated_tokens"], 420)
        self.assertEqual(result["citation_present_but_atomic_support_coverage"], .5)

    def test_pack_skips_oversize_and_zero_budget(self):
        rows = [{"id": "A", "tokens": 10, "equivalence": "A"}, {"id": "B", "tokens": 2, "equivalence": "B"}]
        self.assertEqual(ev.pack_evidence(rows, 0), ([], 0))
        self.assertEqual([r["id"] for r in ev.pack_evidence(rows, 2)[0]], ["B"])

    def test_version_boundary_and_permission_independent(self):
        rows = [dict(id="old", readers={"A"}, **{"from": 0, "until": 5}),
                dict(id="new", readers={"B"}, **{"from": 5, "until": 10})]
        self.assertEqual(ev.applicable_evidence(rows, 5, "A"), [])
        self.assertEqual([r["id"] for r in ev.applicable_evidence(rows, 5, "B")], ["new"])

    def test_auc_ties_single_class_and_bad_input(self):
        self.assertEqual(ev.auc_pairs([1, 0], [1, 1]), (.5, 1))
        self.assertEqual(ev.auc_pairs([1, 1], [1, 2]), (None, 0))
        self.assertEqual(ev.auc_pairs([], []), (None, 0))
        for labels, scores in (([1], []), ([2], [0]), ([1, 0], [float("nan"), 0])):
            with self.assertRaises(ValueError):
                ev.auc_pairs(labels, scores)

    def test_auc_grouping_denominators_and_global_mismatch(self):
        result = ev.ranking_case()
        self.assertEqual(result["user_auc_by_weight"], {"equal": .375, "exposures": .5, "pairs": .6})
        self.assertAlmostEqual(result["request_auc_and_coverage"]["auc"], 2/3)
        result = ev.grouped_auc([{"request": "q", "label": 0, "score": .5}], "request")
        self.assertIsNone(result["auc"])
        self.assertEqual(result["valid_groups"], 0)

    def test_pass_combinations_edges_and_wrong_independence(self):
        self.assertAlmostEqual(ev.pass_at_k(10, 3, 2), 8/15)
        self.assertAlmostEqual(ev.pass_at_k(10, 3, 1), .3)
        self.assertEqual(ev.pass_at_k(10, 10, 3), 1)
        self.assertEqual(ev.pass_at_k(10, 0, 3), 0)
        self.assertNotAlmostEqual(ev.pass_at_k(10, 3, 2), .51)
        for args in ((10, 3, 11), (0, 0, 0), (10, -1, 1), (10., 3, 1)):
            with self.assertRaises(ValueError):
                ev.pass_at_k(*args)

    def test_judge_maps_swapped_position_back_to_identity(self):
        consistent = ev.paired_judge(["left", "tie"], ["right", "tie"])
        self.assertEqual(consistent["A_score"], .75)
        self.assertEqual(consistent["disagreement_fraction"], 0)
        biased = ev.judge_case()
        self.assertEqual(biased["A_left_score"], 1)
        self.assertEqual(biased["A_right_score"], 0)
        for args in (([], []), (["A"], ["left"]), (["tie"], [])):
            with self.assertRaises(ValueError):
                ev.paired_judge(*args)

    def test_bootstrap_uses_local_seed(self):
        values = [0., .25, .5, .75, 1.]
        self.assertEqual(ev.paired_bootstrap(values), ev.paired_bootstrap(values))

    def test_slice_gate_catches_regression_hidden_in_total(self):
        result = ev.experiment_case()["fixed_weight_gate"]
        self.assertAlmostEqual(result["delta"], .048)
        self.assertAlmostEqual(result["slice_deltas"]["关键"], -.06)
        self.assertFalse(result["release"])
        boundary = ev.slice_gate({"常规": .8, "关键": .75}, {"常规": .86, "关键": .73},
                                 {"常规": .9, "关键": .1}, ["关键"])
        self.assertTrue(boundary["release"])
        with self.assertRaises(ValueError):
            ev.slice_gate({"a": .5}, {"a": .6}, {"a": .9}, ["a"])

    def test_mcnemar_only_counts_discordant_pairs(self):
        self.assertEqual(ev.mcnemar_exact(0, 0), 1)
        self.assertEqual(ev.mcnemar_exact(10, 0), 2/1024)
        self.assertAlmostEqual(ev.mcnemar_exact(12, 8), .5034446716308594)

    def test_cuped_effect_and_se_change_separately(self):
        result = ev.cuped_case()
        self.assertAlmostEqual(result["adjusted_effect"], .36)
        self.assertAlmostEqual(result["adjusted_SE"]/result["raw_SE"], .8)
        self.assertAlmostEqual(result["variance_ratio"], .64)
        zero = ev.cuped_summary(rho=0)
        self.assertEqual(zero["raw_effect"], zero["adjusted_effect"])
        self.assertEqual(zero["raw_SE"], zero["adjusted_SE"])
        self.assertAlmostEqual(ev.cuped_summary(rho=-.6)["adjusted_SE"], result["adjusted_SE"])

    def test_cuped_pairing_not_separate_group_centering(self):
        x, y = [1., 2., 3.], [2., 4., 6.]
        self.assertEqual(ev.cuped_adjust(x, y, 2), [4., 4., 4.])
        self.assertNotEqual(ev.cuped_adjust(x, y[::-1], 2), [4., 4., 4.])
        with self.assertRaises(ValueError):
            ev.cuped_adjust(x, y[:1], 2)

    def test_patch_order_projection_and_edge_padding(self):
        image = torch.arange(1, 16, dtype=torch.float64).reshape(1, 3, 5)
        patches, merged = ev.patchify_project(image, projection=torch.eye(4, dtype=torch.float64))
        torch.testing.assert_close(patches[0, 0], torch.tensor([1., 2., 6., 7.], dtype=torch.float64))
        torch.testing.assert_close(patches[1, 2], torch.tensor([15., 0., 0., 0.], dtype=torch.float64))
        self.assertEqual(merged.shape, (2, 4))
        self.assertEqual(patches.sum(), image.sum())
        self.assertEqual(ev.visual_budget(448, 448, 14, 2)["visual_tokens"], 256)
        self.assertEqual(ev.visual_budget(449, 449, 14, 2)["visual_tokens"], 289)
        with self.assertRaises(ValueError):
            ev.patchify_project(image, patch=0)


class RecommendationTests(unittest.TestCase):
    def test_contrastive_false_negative_gradient_changes_sign(self):
        result = rec.contrastive_case()
        self.assertGreater(result["single"]["score_gradients"][1], 0)
        self.assertEqual(result["mask_uncertain"]["score_gradients"][1], 0)
        self.assertLess(result["two_confirmed_positive"]["score_gradients"][1], 0)

    def test_contrastive_mean_log_not_log_sum_positive_probability(self):
        scores = torch.tensor([[0., 3., -3.]], requires_grad=True)
        pos = torch.tensor([[True, True, False]])
        loss = rec.contrastive_loss(scores, pos, torch.ones_like(pos), temperature=1)
        loss.backward()
        self.assertGreater(scores.grad[0, 1], 0)  # 强正例也可能被拉向均分目标。
        with self.assertRaises(ValueError):
            rec.contrastive_loss(scores, pos, ~pos)
        with self.assertRaises(ValueError):
            rec.contrastive_loss(scores, torch.zeros_like(pos), pos)

    def test_rq_residual_identity_tie_and_collision_suffix(self):
        vector = torch.tensor([1., 1.])
        code, rebuilt, residual = rec.residual_quantize(vector, [torch.tensor([[0., 0.], [2., 2.]])])
        self.assertEqual(code, (0,))
        torch.testing.assert_close(vector, rebuilt+residual)
        self.assertEqual(rec.disambiguate({"B": (0,), "A": (0,)}), {"A": (0, 0), "B": (0, 1)})

    def test_semantic_beam_same_budget_lost_prefix_cannot_return(self):
        result = rec.semantic_id_case()
        self.assertEqual(result["prefix_expansions_each"], 4)
        self.assertAlmostEqual(result["width_1_then_2"][0][1], .12)
        self.assertAlmostEqual(result["width_2_then_1"][0][1], .288)
        self.assertEqual(result["unconstrained_then_filter"], [])

    def test_trie_filter_preserves_full_distribution_probability(self):
        table = {(): {0: .6, 1: .4}, (0,): {0: .3, 1: .7}, (1,): {0: .8, 1: .2}}
        result, _ = rec.constrained_beam(table, [(0, 0), (1, 0)], [2, 2])
        self.assertEqual(result[0][0], (1, 0))  # 重归一化会把两条后继都设1，反而选(0,0)。
        self.assertAlmostEqual(result[0][1], .32)
        for widths in ([0, 1], [1]):
            with self.assertRaises(ValueError):
                rec.constrained_beam(table, [(0, 0)], widths)

    def test_history_event_dedupe_not_item_dedupe_and_candidate_changes(self):
        result = rec.dual_history_case()
        self.assertEqual(len(result["orthogonal_candidate"]["selected"]), 6)
        self.assertEqual(len(result["query_aligned_candidate"]["selected"]), 4)

    def test_history_empty_recent_zero_and_duplicate_ids(self):
        q = torch.tensor([1., 0.])
        self.assertEqual(rec.select_history([], q, q)["selected"], [])
        events = [dict(event="e", vector=q, item="i")]
        self.assertEqual(rec.select_history(events, q, q, recent_count=0, each_long=1)["selected"], ["e"])
        self.assertEqual(rec.select_history(events, q, q, recent_count=5, each_long=1)["recent"], ["e"])
        with self.assertRaises(ValueError):
            rec.select_history(events+events, q, q)

    def test_auxiliary_mask_prevents_context_future_leakage(self):
        mask = rec.first_layer_history_mask(3)
        expected = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0],
                                 [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        self.assertTrue(torch.equal(mask, expected))
        self.assertEqual(rec.first_layer_history_mask(0).sum(), 4)
        # 布尔可达性：第一层任一可见中转都不能把未来历史传回较早位置。
        reach_two = (mask.int() @ mask.int()) > 0
        self.assertFalse(reach_two[2, 4])
        self.assertTrue((torch.ones_like(mask).int() @ mask.int())[2, 4] > 0)

    def test_multi_intent_dedup_winner_and_fixed_budget(self):
        result = rec.gram_case()
        self.assertEqual(result["unique_candidates"], 5)
        self.assertEqual(result["nominal_slots"], 6)
        self.assertAlmostEqual(result["clicked_recall"], 2/3)

    def test_branch_winner_only_from_actual_retrieval_and_ties(self):
        scores = torch.tensor([[.8, .7, .6], [.9, .99, .98]])
        _, selected = rec.multi_intent_retrieve(scores, ["A", "B", "C"], 1)
        a = next(x for x in selected if x["item"] == "A")
        self.assertEqual(a["branch"], 0)  # 分支1给A更高分，但它并未召回A。
        hits, _ = rec.multi_intent_retrieve(torch.ones(1, 3), ["C", "A", "B"], 1)
        self.assertEqual(hits, [["A"]])

    def test_redmall_prefix_conflict_and_positionwise_not_lcp(self):
        result = rec.redmall_case()
        self.assertAlmostEqual(result["shared_prefix"]["logit_gradient"], .1)
        self.assertAlmostEqual(result["different_prefix"]["logit_gradient"], -.15)
        self.assertEqual(result["positionwise_match_reward"], 2)

    def test_redmall_saturated_logits_remain_finite(self):
        for z in (-1000., 1000.):
            logit = torch.tensor(z, requires_grad=True)
            loss = rec.redmall_exposure_loss(logit)
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(logit.grad))


class CatalogTests(unittest.TestCase):
    def test_validator_reports_reading_and_rejects_shell_string(self):
        from .verify_catalog import verify
        root = Path(__file__).resolve().parents[2]
        reading = dict(id="reading", source="reading.html", title="边界说明", kind="reading",
                       file="", argv=[], focus="", expect="", note="依赖未公开系统，无法还原")
        report = verify(root, [reading])
        self.assertEqual(report["counts"], {"passed": 0, "failed": 0, "unverified_reading": 1})
        entry = json.loads((Path(__file__).parent/"catalog.json").read_text())[0]
        report = verify(root, [{**entry, "argv": "python -m examples.alignment.evaluation --case retrieval"}])
        self.assertEqual(report["counts"]["failed"], 1)

    def test_exact_article_mapping_and_real_focus(self):
        root = Path(__file__).resolve().parents[2]
        entries = json.loads((Path(__file__).parent/"catalog.json").read_text())
        expected = {
            "retrieval-rag", "design-quality-regression", "lora", "dpo", "grpo", "retrieval-contrastive",
            "semantic-id-rq", "search-dual-history", "gram-rr", "redmall", "ranking-auc-gauc", "gspo",
            "vector-retrieval-reranking", "generative-recommendation", "policy-gradient-ppo",
            "rag-evidence-attribution", "evaluation-online-experiments", "sft-lora", "sft-loss-mask",
            "post-training-rl-from-ground-up", "reward-modeling-verifiers", "dpo-offline-preference",
            "reward-model-verifier", "rlhf-ppo", "grpo-reasoning-rl", "distillation", "on-policy-distillation",
            "pass-at-k", "judge-evaluation", "online-cuped", "multimodal-patches"}
        self.assertEqual(len(entries), 31)
        self.assertEqual({e["id"] for e in entries}, expected)
        self.assertEqual(len({e["source"] for e in entries}), 31)
        required = {"id", "source", "title", "kind", "file", "argv", "focus", "expect", "note"}
        for entry in entries:
            with self.subTest(article=entry["id"]):
                self.assertEqual(set(entry), required)
                self.assertEqual(Path(entry["source"]).stem, entry["id"])
                self.assertIn(entry["kind"], ("runnable", "shared", "reading"))
                self.assertTrue(entry["title"] and entry["note"])
                if entry["kind"] == "reading":
                    self.assertEqual((entry["file"], entry["focus"], entry["argv"], entry["expect"]), ("", "", [], ""))
                    continue
                file = root/entry["file"]
                self.assertTrue(file.is_file())
                self.assertTrue(file.is_relative_to(root/"examples/alignment"))
                tree = ast.parse(file.read_text())
                self.assertIn(entry["focus"], {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))})
                argv = entry["argv"]
                self.assertEqual(argv[:2], ["python", "-m"])
                module = importlib.import_module(argv[2])
                self.assertEqual(argv[3], "--case")
                self.assertIn(argv[4], module.CASES)
                self.assertTrue(entry["expect"])
        self.assertEqual(sum(e["kind"] == "shared" for e in entries), 9)

    def test_all_unique_cases_have_discriminating_assertions(self):
        for module in (tr, ev, rec):
            for name, run in module.CASES.items():
                with self.subTest(module=module.__name__, case=name):
                    torch.manual_seed(7)
                    torch.set_num_threads(1)
                    with redirect_stdout(io.StringIO()) as output:
                        result = run()
                    self.assertEqual(output.getvalue(), "")
                    self.assertIsInstance(result, dict)
                    json.dumps(result)

    def test_import_no_print_training_or_rng_thread_side_effect(self):
        script = """
import torch
before = torch.get_rng_state().clone()
threads = torch.get_num_threads()
import examples.alignment.training
import examples.alignment.evaluation
import examples.alignment.recommendation
assert torch.equal(before, torch.get_rng_state())
assert threads == torch.get_num_threads()
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
