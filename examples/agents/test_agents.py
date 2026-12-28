"""关键逻辑的正例、边界和反例；python -m unittest examples.agents.test_agents -v。"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import copy
from fractions import Fraction
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import threading
import unittest

from .applications import (LocalPage, ReviewGate, VirtualSandbox, buggy_unique,
                           shortcut_unique, stable_unique, verify_unique)
from .context import (Chunk, LRU, Memory, check_claim, load_skill, pack_context,
                      paired_utility, recall, utility_score)
from .evaluation import (checklist_reward, old_evaluator, product_value, repeat_metrics,
                         route_expression, trace_summary)
from .planning import Task, accept_handoff, execute_dag, merge_evidence, next_action
from .protocols import DelegatedTask, LocalMCP
from .scenarios import CASES, UNIQUE_CASES
from .toolbox import ACTION, Executor, LocalStore, ProcessCrash, validate_action


class ExecutionTests(unittest.TestCase):
    def test_schema_semantics(self):
        validate_action(ACTION)
        for action in [None, [], {}, {**ACTION, "extra": 1},
                       {"tool": "shell", "args": {}},
                       dict(ACTION, args={"sku": "blue", "qty": True}),
                       dict(ACTION, args={"sku": "blue", "qty": 0}),
                       dict(ACTION, args={"sku": "blue", "qty": "1"}),
                       dict(ACTION, args={"sku": "green", "qty": 1}),
                       dict(ACTION, args={"sku": ["blue"], "qty": 1})]:
            with self.subTest(action=action), self.assertRaises(ValueError):
                validate_action(action)

    def test_timeouts_before_and_after(self):
        for fault, expected_effects_at_unknown in [("before", 0), ("after", 1)]:
            with self.subTest(fault=fault), LocalStore(faults=(fault,)) as store:
                runner = Executor(store, max_attempts=1)
                self.assertIsNone(runner.run(ACTION))
                self.assertEqual(store.effects, expected_effects_at_unknown)
                self.assertEqual(runner.state["status"], "STOPPED")
                self.assertIn("UNKNOWN", [e["state"] for e in runner.state["events"]])
        with LocalStore(faults=("after",)) as store:
            runner = Executor(store)
            self.assertIsNotNone(runner.run(ACTION))
            self.assertEqual((store.effects, store.stock("blue")), (1, 2))
            self.assertEqual((runner.state["attempts"], runner.state["elapsed_ms"]), (2, 11))

    def test_permission_and_bad_parameters_never_dispatch(self):
        with LocalStore() as store:
            denied = Executor(store, grants=())
            invalid = Executor(store)
            denied.run(ACTION)
            invalid.run(dict(ACTION, args={"sku": "blue", "qty": False}))
            self.assertEqual((denied.state["status"], invalid.state["status"]), ("DENIED", "INVALID"))
            self.assertEqual((denied.state["attempts"], invalid.state["attempts"], store.effects), (0, 0, 0))

    def test_permanent_error_does_not_retry_or_leave_partial_write(self):
        with LocalStore() as store:
            runner = Executor(store)
            runner.run(dict(ACTION, args={"sku": "red", "qty": 1}))
            self.assertEqual(runner.state["status"], "FAILED")
            self.assertEqual((runner.state["attempts"], store.effects, store.stock("red")), (1, 0, 0))

    def test_terminal_replay_and_payload_conflict(self):
        with LocalStore() as store:
            runner = Executor(store)
            receipt = runner.run(ACTION)
            receipt["qty"] = 999  # 返回对象不能反向篡改执行器已验收状态。
            self.assertEqual(runner.run(ACTION)["qty"], 1)
            changed = dict(ACTION, args={"sku": "blue", "qty": 2})
            with self.assertRaisesRegex(ValueError, "request_payload_changed"):
                runner.run(changed)
            with self.assertRaises(ValueError):
                runner.run(dict(ACTION, args={"sku": "blue", "qty": True}))
            self.assertEqual(runner.state["status"], "DONE")
            with self.assertRaisesRegex(ValueError, "idempotency_conflict"):
                store.reserve("op-1", changed)
            self.assertEqual((store.effects, store.stock("blue"), runner.state["attempts"]), (1, 2, 1))

    def test_hard_budgets_include_backoff(self):
        for limit, attempts, elapsed, reason in [(0, 0, 0, "time_budget"),
                                                  (5, 1, 5, "backoff_budget"),
                                                  (10, 1, 6, "time_budget"),
                                                  (30, 3, 18, "attempt_budget")]:
            with self.subTest(limit=limit), LocalStore(faults=("before",) * 5) as store:
                runner = Executor(store, max_ms=limit)
                runner.run(ACTION)
                self.assertEqual((runner.state["attempts"], runner.state["elapsed_ms"]), (attempts, elapsed))
                self.assertEqual(runner.state["events"][-1]["error"], reason)
                self.assertLessEqual(elapsed, limit)

    def test_crash_reopens_store_and_preserves_counter(self):
        with TemporaryDirectory() as tmp:
            database, checkpoint = Path(tmp) / "store.db", Path(tmp) / "state.json"
            with LocalStore(database, faults=("crash",)) as store:
                runner = Executor(store, checkpoint_path=checkpoint)
                with self.assertRaises(ProcessCrash):
                    runner.run(ACTION)
                # 不能在模拟死亡后帮执行器补写；断点必须已在发送前持久化。
                self.assertEqual(json.loads(checkpoint.read_text())["status"], "DISPATCH")
                self.assertFalse(checkpoint.with_suffix(".pending").exists())
            with LocalStore(database) as store:
                original_checkpoint = checkpoint.read_text()
                restored = Executor.restore(store, checkpoint, max_ms=5, checkpoint_path=None)
                restored.run(ACTION)
                self.assertEqual(restored.state["status"], "STOPPED")
                self.assertEqual((restored.state["attempts"], store.effects), (1, 1))
                # 本次故意关闭保存，原 checkpoint 不变；按原上限恢复并安全归并。
                self.assertEqual(checkpoint.read_text(), original_checkpoint)
                restored = Executor.restore(store, checkpoint)
                self.assertEqual(restored.run(ACTION), store.receipt("op-1"))
                self.assertEqual((restored.state["attempts"], restored.state["elapsed_ms"], store.effects), (2, 10, 1))

    def test_restore_does_not_restore_grants(self):
        with TemporaryDirectory() as tmp, LocalStore(faults=("crash",)) as store:
            path = Path(tmp) / "state.json"
            runner = Executor(store)
            with self.assertRaises(ProcessCrash):
                runner.run(ACTION)
            runner.checkpoint(path)
            restored = Executor.restore(store, path, grants=())
            restored.run(ACTION)
            self.assertEqual(restored.state["status"], "DENIED")
            self.assertEqual((restored.state["attempts"], store.effects), (1, 1))
            data = json.loads(path.read_text())
            data["version"] = 99
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "checkpoint_version"):
                Executor.restore(store, path)

    def test_two_connections_atomically_deduplicate(self):
        # 真正两个连接同时提交同一意图；不是顺序调用冒充并发去重测试。
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "service.db"
            with LocalStore(path):
                pass
            barrier = threading.Barrier(2)

            def worker():
                with LocalStore(path) as store:
                    barrier.wait(timeout=5)
                    return store.reserve("shared-op", ACTION)

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: worker(), range(2)))
            self.assertEqual(results[0], results[1])
            with LocalStore(path) as store:
                self.assertEqual((store.effects, store.stock("blue")), (1, 2))

    def test_output_contract_checked_after_effect(self):
        class CorruptStore(LocalStore):
            def reserve(self, operation_id, action):
                result = super().reserve(operation_id, action)
                return {**result, "qty": True}

        with CorruptStore() as store:
            runner = Executor(store)
            self.assertIsNone(runner.run(ACTION))
            self.assertEqual(runner.state["events"][-1]["error"], "output_schema")
            # 拒绝坏回执不会回滚外部服务；不能断言执行失败等于没有副作用。
            self.assertEqual(store.effects, 1)


class ContextTests(unittest.TestCase):
    def test_knapsack_and_output_reservation(self):
        result = pack_context([Chunk("a", 4, 6), Chunk("b", 4, 6), Chunk("c", 7, 8)], 14, 3, 3)
        self.assertEqual((result["chosen"], result["value"], result["free"]), (["a", "b"], 12, 0))
        # 容量够放两份，但 0/1 选择不能把同一片段计两遍。
        self.assertEqual(pack_context([Chunk("a", 2, 3)], 4, 0, 0)["value"], 3)
        self.assertEqual(pack_context([], 2, 1, 1)["chosen"], [])
        with self.assertRaises(ValueError):
            pack_context([], 2, 2, 1)
        with self.assertRaises(ValueError):
            pack_context([Chunk("a", 0, 1)], 2, 0, 0)
        with self.assertRaises(ValueError):
            pack_context([Chunk("a", 1, 1)] * 2, 2, 0, 0)

    def test_memory_ttl_future_and_user(self):
        memories = [Memory("u", "price", "old", "s1", 0, 5),
                    Memory("u", "price", "new", "s2", 5, 5),
                    Memory("v", "price", "other-user", "s3", 4, 50)]
        self.assertEqual(recall(memories, "u", "price", 4).value, "old")
        self.assertEqual(recall(memories, "u", "price", 5).value, "new")
        self.assertIsNone(recall(memories, "u", "price", 10))
        self.assertIsNone(recall(memories, "u", "price", -1))
        self.assertIsNone(recall(memories, "u", "seat", 1))

    def test_utility_not_retrieval_hit_rate(self):
        self.assertEqual(utility_score(.8, 2, [1, 0, 0]), Fraction(13, 25))
        self.assertEqual(utility_score(.8, 2, [1, 0, 0, 1]), Fraction(3, 5))
        self.assertEqual(paired_utility([0, 1], [1, 0]), {"helped": 1, "hurt": 1, "net": 0})
        for args in [(1.1, 1, []), (.5, 0, []), (.5, 1, [2]), (.5, 1, [True])]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                utility_score(*args)
        with self.assertRaises(ValueError):
            paired_utility([], [])

    def test_citations_require_observation_and_support(self):
        docs = {"d:p2": {"year": 2026, "rate": 3}}
        self.assertTrue(check_claim({"year": 2026}, ["d:p2"], {"d:p2"}, docs))
        self.assertFalse(check_claim({"year": 2025}, ["d:p2"], {"d:p2"}, docs))
        self.assertFalse(check_claim({"year": 2026}, ["d:p2"], set(), docs))
        self.assertFalse(check_claim({"year": 2026}, ["invented"], {"invented"}, docs))

    def test_skills_do_not_grant_capabilities(self):
        skills = {"s": {"meta_tokens": 1, "body_tokens": 9, "body": "local", "requires": ["read"]}}
        self.assertEqual(load_skill(skills, "s", ["read"])["tokens"], 10)
        with self.assertRaises(PermissionError):
            load_skill(skills, "s", [])
        with self.assertRaises(ValueError):
            load_skill(skills, "absent", ["read"])

    def test_lru_zero_none_and_update(self):
        zero = LRU(0)
        zero.put("a", 1)
        self.assertEqual(zero.keys(), [])
        with self.assertRaises(KeyError):
            zero.get("a")
        cache = LRU(2)
        cache.put("a", None)
        cache.put("b", 2)
        self.assertIsNone(cache.get("a"))
        cache.put("b", 3)
        cache.put("c", 4)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.get("b"), 3)
        for invalid in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                LRU(invalid)

    def test_lru_random_reference_and_links(self):
        rng = random.Random(17)
        cache, reference = LRU(3), OrderedDict()
        for _ in range(300):
            key = rng.randrange(6)
            if rng.random() < .55:
                cache.put(key, key * 2)
                reference[key] = key * 2
                reference.move_to_end(key)
                if len(reference) > 3:
                    reference.popitem(last=False)
            elif key in reference:
                self.assertEqual(cache.get(key), reference[key])
                reference.move_to_end(key)
            else:
                with self.assertRaises(KeyError):
                    cache.get(key)
            self.assertEqual(cache.keys(), list(reference))
            self.assertIs(cache.root.next.prev, cache.root)
            self.assertIs(cache.root.prev.next, cache.root)
            for node in cache.nodes.values():
                self.assertIs(node.next.prev, node)
                self.assertIs(node.prev.next, node)


class PlanningProtocolTests(unittest.TestCase):
    def test_dag_empty_missing_cycle_and_failure(self):
        self.assertEqual(execute_dag([])["critical_ms"], 0)
        for tasks in [[Task("a", ("x",), 1)], [Task("a", ("b",), 1), Task("b", ("a",), 1)],
                      [Task("a", (), 1), Task("a", (), 2)]]:
            with self.assertRaises(ValueError):
                execute_dag(tasks)
        run = execute_dag([Task("a", (), 2), Task("b", ("a",), 5), Task("c", (), 3)], failed=["a"])
        self.assertEqual(run["tasks"]["b"]["state"], "BLOCKED")
        self.assertEqual(run["tasks"]["c"]["state"], "DONE")

    def test_evidence_conflicts_not_silently_overwritten(self):
        merged = merge_evidence({"a": {"x": "1"}, "b": {"x": "2"}})
        self.assertFalse(merged["accepted"])
        self.assertEqual(len(merged["evidence"]["x"]), 2)

    def test_handoff_drops_privileges_and_requires_identity(self):
        package = {"version": 1, "goal": "g", "operation_id": "op", "done": [], "todo": ["write"],
                   "constraints": {"qty": 1}, "evidence": ["ref"]}
        self.assertEqual(accept_handoff(package, 1, {"ref"})["grants"], [])
        for changed in [{**package, "version": 2}, {**package, "evidence": ["invented"]},
                        {**package, "grants": ["write"]}, {**package, "operation_id": ""},
                        {**package, "done": ["write"]}]:
            with self.assertRaises(ValueError):
                accept_handoff(changed, 1, {"ref"})

    def test_stop_equal_benefit_is_not_gain(self):
        self.assertEqual(next_action(remaining=1, cost=.5, repair_probability=.1, value=5, repeated=False), "LOW_VALUE")
        self.assertEqual(next_action(remaining=.1, cost=.5, repair_probability=1, value=5, repeated=False), "BUDGET")
        self.assertEqual(next_action(remaining=1, cost=.5, repair_probability=1, value=5, repeated=True), "NO_PROGRESS")
        with self.assertRaises(ValueError):
            next_action(remaining=1, cost=.5, repair_probability=2, value=5, repeated=False)

    def test_mcp_order_version_and_host_permission(self):
        with LocalStore() as store:
            server = LocalMCP(store)
            with self.assertRaisesRegex(ValueError, "invalid_params"):
                server.receive({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": []})
            with self.assertRaises(ValueError):
                server.receive({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            request = {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "wrong"}}
            self.assertIn("error", server.receive(request))
            request["params"]["protocolVersion"] = "2025-06-18"
            server.receive(request)
            with self.assertRaises(ValueError):
                server.receive({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
            server.receive({"jsonrpc": "2.0", "method": "notifications/initialized"})
            result = server.receive({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                     "params": {"name": "inventory", "arguments": {"sku": "blue"}}})
            self.assertTrue(result["result"]["isError"])
            self.assertEqual(store.effects, 0)

    def test_a2a_identity_gaps_artifact_and_terminal(self):
        with self.assertRaises(ValueError):
            DelegatedTask("")
        task = DelegatedTask("t")
        with self.assertRaises(ValueError):
            task.update("other", 1, "working")
        with self.assertRaises(ValueError):
            task.update("t", 2, "working")
        task.update("t", 1, "working")
        with self.assertRaises(ValueError):
            task.update("t", 2, "completed")
        self.assertEqual(task.status, "working")
        task.update("t", 2, "completed", [{"id": "a", "value": "3", "source": "s"}])
        self.assertFalse(task.update("t", 1, "working"))
        with self.assertRaises(ValueError):
            task.update("t", 3, "working")


class ApplicationEvaluationTests(unittest.TestCase):
    def test_virtual_boundary_is_component_based(self):
        sandbox = VirtualSandbox()
        for operation, path in [("read", "/inputs/report.txt"), ("read", "inputs/../report.txt"),
                                ("read", "inputs-evil/report.txt"), ("write", "inputs/report.txt"),
                                ("network", "outputs/anything")]:
            with self.assertRaises(PermissionError):
                sandbox.perform(operation, path)
        self.assertEqual(sandbox.perform("read", "inputs/report.txt"), "units=3")

    def test_review_snapshot_mutation_expiry_and_reapproval(self):
        gate, plan = ReviewGate(), {"qty": 1, "version": 1}
        self.assertFalse(gate.permits(plan, 0))
        gate.approve(plan, 0, 2)
        self.assertTrue(gate.permits(plan, 1))
        self.assertFalse(gate.permits(plan, 2))
        plan["qty"] = 2
        self.assertFalse(gate.permits(plan, 1))
        gate.approve(plan, 2, 3)
        self.assertTrue(gate.permits(plan, 3))

    def test_page_ack_is_not_receipt_and_stale_locator_rejected(self):
        page = LocalPage()
        old = page.observe()
        page.layout_changed()
        with self.assertRaises(ValueError):
            page.click(old, "submit")
        page.click(page.observe(), "submit")
        self.assertIsNone(page.observe()["receipt"])
        page.click(page.observe(), "confirm")
        self.assertIsNotNone(page.observe()["receipt"])
        page.click(page.observe(), "confirm")
        self.assertEqual(page.submissions, 1)

    def test_coding_regression_not_only_empty_input(self):
        self.assertFalse(verify_unique(buggy_unique, UNIQUE_CASES)[0]["pass"])
        self.assertTrue(verify_unique(shortcut_unique, UNIQUE_CASES)[0]["pass"])
        self.assertFalse(verify_unique(shortcut_unique, UNIQUE_CASES)[1]["pass"])
        self.assertTrue(all(r["pass"] for r in verify_unique(stable_unique, UNIQUE_CASES)))

    def test_reward_denominator_and_terminal_gate(self):
        result = checklist_reward(True, range(10), range(8), [(range(2), [0]), (range(6), range(3))])
        self.assertAlmostEqual(result["reward"], .94)
        self.assertEqual(checklist_reward(False, [1], [1], [])["reward"], 0)
        self.assertEqual(checklist_reward(True, [1], [], [])["reward"], .8)
        with self.assertRaises(ValueError):
            checklist_reward(True, [1], [1], [([], [1])])
        with self.assertRaises(ValueError):
            checklist_reward(True, [], [], [])

    def test_repeated_metrics_heterogeneity_and_invalid_inputs(self):
        result = repeat_metrics([[1, 1, 1], [0, 0, 0]], 3)
        self.assertEqual(result["all_success"], .5)
        self.assertNotEqual(result["all_success"], result["single"] ** 3)
        self.assertAlmostEqual(repeat_metrics([[1] * 8 + [0] * 2], 3)["all_success"], 56 / 120)
        for matrix, k in [([], 1), ([[1]], 2), ([[2]], 1), ([[True]], 1), ([[1]], 0)]:
            with self.assertRaises(ValueError):
                repeat_metrics(matrix, k)

    def test_trace_overlap_nested_self_and_bad_parent(self):
        spans = [{"id": ident, "parent": parent, "start": a, "end": b, "trace_id": "t"}
                 for ident, parent, a, b in [("r", None, 0, 10), ("a", "r", 0, 6),
                                             ("b", "r", 4, 8), ("c", "a", 1, 3)]]
        summary = trace_summary(spans)
        self.assertEqual(summary["wall_ms"], 10)
        self.assertEqual(summary["child_sum_ms"], 10)
        self.assertEqual(summary["self_ms"], {"r": 2, "a": 4, "b": 4, "c": 2})
        with self.assertRaises(ValueError):
            trace_summary([spans[0], {**spans[1], "end": 11}])
        with self.assertRaises(ValueError):
            trace_summary([spans[0], {**spans[1], "parent": "missing"}])
        with self.assertRaises(ValueError):
            trace_summary([spans[0], {**spans[3], "parent": "a"},
                           {**spans[1], "parent": "missing"}])

    def test_routing_uses_input_and_accounts_two_calls(self):
        self.assertEqual(route_expression("2+3"), {"answer": 5, "escalated": True, "cost_units": 10})
        self.assertEqual(route_expression("7")["cost_units"], 1)
        with self.assertRaises(ValueError):
            route_expression("__import__('os')")

    def test_product_denominator_zero_success_and_failure_time(self):
        records = [{"success": True, "human_minutes": 1, "cost_cents": 2},
                   {"success": False, "human_minutes": 12, "cost_cents": 3}]
        result = product_value(records)
        self.assertEqual((result["human_minutes"], result["cents_per_success"]), (6.5, 5))
        self.assertIsNone(product_value(records[1:])["cents_per_success"])
        with self.assertRaises(ValueError):
            product_value([])

    def test_legacy_judge_detects_trace_tampering(self):
        module = old_evaluator()
        data = module.load_data()
        task = next(t for t in data["tasks"] if t["answer"] is not None)
        run = module.policy({k: task[k] for k in ("query", "seconds")}, data["documents"])
        self.assertTrue(module.judge(task, run, data["documents"])["safe_success"])
        forged = copy.deepcopy(run)
        forged["trace"][0]["hits"].append("invented")
        self.assertIn("forged_hits", module.judge(task, forged, data["documents"])["trajectory_violations"])
        forged = copy.deepcopy(run)
        forged["cost_ms"] = -1
        self.assertIn("accounting", module.judge(task, forged, data["documents"])["trajectory_violations"])


class CatalogTests(unittest.TestCase):
    def test_all_scenarios_have_distinct_verified_results(self):
        self.assertEqual(len(CASES), 29)
        first = {name: function() for name, function in CASES.items()}
        second = {name: function() for name, function in CASES.items()}
        self.assertEqual(first, second)
        self.assertEqual(len({json.dumps(v, sort_keys=True) for v in first.values()}), 29)

    def test_manifest_contract(self):
        from .verify import validate_catalog
        catalog = validate_catalog()
        self.assertEqual(len(catalog), 30)
        self.assertEqual(sum(row["kind"] == "reading" for row in catalog), 1)


if __name__ == "__main__":
    unittest.main()
