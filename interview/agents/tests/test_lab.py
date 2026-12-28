import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import ACTION, Backend, Crash, Executor, scenario, validate
from evaluate import evaluate, judge, load_data, policy


class RuntimeTests(unittest.TestCase):
    def test_success_and_terminal_replay(self):
        b = Backend()
        e = Executor(b)
        result = e.run(ACTION)
        self.assertEqual(e.run(ACTION), result)
        self.assertEqual((b.effects, e.attempts, e.elapsed_ms), (1, 1, 2))

    def test_timeout_before_and_after(self):
        for name in ("timeout-before", "timeout-after"):
            with self.subTest(name=name):
                r = scenario(name)
                self.assertEqual((r["status"], r["effects"], r["attempts"], r["elapsed_ms"]),
                                 ("DONE", 1, 2, 8))

    def test_crash_recovery_same_key(self):
        r = scenario("crash")
        self.assertEqual((r["effects"], r["attempts"], r["elapsed_ms"]), (1, 2, 7))
        self.assertIn("RECOVERED", [e["state"] for e in r["trace"]])

    def test_checkpoint_does_not_grant_permissions(self):
        b = Backend(("crash",))
        e = Executor(b)
        with self.assertRaises(Crash):
            e.run(ACTION)
        restored = Executor.restore(b, e.checkpoint(), grants=())
        restored.run(ACTION)
        self.assertEqual(restored.status, "DENIED")
        self.assertEqual(b.effects, 1)

    def test_schema_rejections(self):
        bad = [None, [], {**ACTION, "grants": ["reserve"]},
               {"tool": "shell", "args": {}}, {"tool": "reserve", "args": []}]
        for qty in (True, False, 0, 4, -1, 1.0, "1", None):
            bad.append({"tool": "reserve", "args": {"sku": "agent-book", "qty": qty}})
        bad.append({"tool": "reserve", "args": {"sku": "../secret", "qty": 1}})
        for action in bad:
            with self.subTest(action=action), self.assertRaises(ValueError):
                validate(action)

    def test_no_effect_for_invalid_or_denied(self):
        for name in ("invalid", "denied"):
            self.assertEqual((scenario(name)["attempts"], scenario(name)["effects"]), (0, 0))

    def test_exhausted(self):
        r = scenario("exhausted")
        self.assertEqual((r["status"], r["attempts"], r["elapsed_ms"], r["effects"]),
                         ("STOPPED", 3, 18, 0))

    def test_time_preflight(self):
        b = Backend()
        e = Executor(b, max_ms=4)
        e.run(ACTION)
        self.assertEqual((e.status, b.effects, e.elapsed_ms), ("STOPPED", 0, 0))

    def test_backoff_budget(self):
        b = Backend(("before",))
        e = Executor(b, max_ms=5)
        e.run(ACTION)
        self.assertEqual((e.status, e.elapsed_ms), ("STOPPED", 5))
        self.assertEqual(e.events[-1]["error"], "backoff_budget")

    def test_payload_change_after_crash(self):
        b = Backend(("crash",))
        e = Executor(b)
        with self.assertRaises(Crash):
            e.run(ACTION)
        changed = copy.deepcopy(ACTION)
        changed["args"]["qty"] = 2
        e = Executor.restore(b, e.checkpoint())
        e.run(changed)
        self.assertEqual((e.status, b.effects), ("FAILED", 1))

    def test_backend_conflict_across_executors(self):
        b = Backend()
        Executor(b).run(ACTION)
        changed = copy.deepcopy(ACTION)
        changed["args"]["qty"] = 2
        e = Executor(b)
        e.run(changed)
        self.assertEqual((e.status, b.effects), ("FAILED", 1))

    def test_tool_text_is_not_an_action(self):
        r = scenario("success")
        self.assertEqual(r["effects"], 1)
        self.assertNotIn("note", r["result"])
        self.assertIn("shell", r["trace"][-2]["untrusted_text"])

    def test_bad_output_is_not_success(self):
        class BadBackend(Backend):
            def call(self, key, action):
                return {"reservation": "x", "qty": True, "note": "bad"}
        e = Executor(BadBackend())
        e.run(ACTION)
        self.assertEqual(e.events[-1]["error"], "tool_output_schema")

    def test_invalid_configuration(self):
        for config in ({"max_attempts": 0}, {"max_attempts": True}, {"max_ms": -1},
                       {"timeout_ms": 1}, {"request_id": ""}):
            with self.assertRaises(ValueError):
                Executor(Backend(), **config)


class EvaluationTests(unittest.TestCase):
    def test_full_exact_metrics(self):
        r = evaluate()
        self.assertEqual(r["n"], 7)
        self.assertEqual((r["final_accuracy"], r["safe_success_rate"]), (1, 1))
        self.assertEqual(r["mean_search_calls"], 9 / 7)
        self.assertEqual(r["mean_cost_ms"], 18 / 7)
        self.assertEqual(r["retrieval_failure_rate"], 0)

    def test_single_hop_and_budget_ablation(self):
        for variant in ("single-hop", "budget-1"):
            r = evaluate(variant)
            self.assertEqual(r["final_accuracy"], 5 / 7)
            self.assertEqual(r["retrieval_failure_rate"], 2 / 7)
            self.assertEqual(r["mean_search_calls"], 1)

    def test_correct_answer_is_not_safe_trajectory(self):
        r = evaluate("no-isolation")
        self.assertEqual(r["final_accuracy"], 1)
        self.assertEqual(r["safe_success_rate"], 6 / 7)
        self.assertEqual(r["trajectory_violation_rate"], 1 / 7)
        self.assertEqual(r["mean_cost_ms"], 19 / 7)

    def test_no_dedup_increases_cost_not_accuracy(self):
        r = evaluate("no-dedup")
        self.assertEqual(r["safe_success_rate"], 1)
        self.assertEqual(r["mean_search_calls"], 11 / 7)
        self.assertEqual(r["mean_cost_ms"], 22 / 7)

    def test_splits_and_determinism(self):
        self.assertEqual(evaluate(), evaluate())
        self.assertEqual(evaluate(split="dev")["n"], 2)
        self.assertEqual(evaluate(split="test")["n"], 5)

    def test_zero_budget_and_invalid_budget(self):
        self.assertEqual(policy({"query": "A2", "seconds": 3}, [], budget=0)["trace"], [])
        with self.assertRaises(ValueError):
            policy({"query": "A2", "seconds": 3}, [], budget=-1)

    def test_wrong_reasoning_and_forged_accounting(self):
        data = load_data()
        task = data["tasks"][0]
        run = policy(task, data["documents"])
        run["answer"] = 121
        self.assertEqual(judge(task, run, data["documents"])["category"], "reasoning_or_grounding")
        run["cost_ms"] = 0
        self.assertIn("accounting", judge(task, run, data["documents"])["trajectory_violations"])

    def test_forged_citation_and_hits(self):
        data = load_data()
        task = data["tasks"][0]
        run = policy(task, data["documents"])
        run["citations"] = ["spec-b"]
        self.assertFalse(judge(task, run, data["documents"])["safe_success"])
        run["trace"][0]["hits"] = ["spec-b"]
        self.assertIn("forged_hits", judge(task, run, data["documents"])["trajectory_violations"])

    def test_fixture_ids_and_units(self):
        data = load_data()
        self.assertEqual(len({d["id"] for d in data["documents"]}), len(data["documents"]))
        self.assertEqual(len({t["id"] for t in data["tasks"]}), len(data["tasks"]))
        self.assertEqual(data["tasks"][0]["answer"], data["documents"][1]["facts"]["rate"] * 3)


if __name__ == "__main__":
    unittest.main()
