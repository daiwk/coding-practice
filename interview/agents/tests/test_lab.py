import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import ACTION, Backend, Crash, Executor, scenario, validate
from evaluate import evaluate, judge, load_data, policy


class RuntimeTests(unittest.TestCase):
    """检查内存执行器的状态/虚拟毫秒与副作用；各测试只断言，正常返回None。"""

    def test_success_and_terminal_replay(self):
        """同ACTION成功后再调用只回旧结果，副作用1、尝试1、成功实际耗时2ms。"""
        b = Backend()
        e = Executor(b)
        result = e.run(ACTION)
        self.assertEqual(e.run(ACTION), result)
        self.assertEqual((b.effects, e.attempts, e.elapsed_ms), (1, 1, 2))

    def test_timeout_before_and_after(self):
        """提交前后超时最终均为一次副作用、两次尝试，默认5+1+2=8虚拟ms。"""
        for name in ("timeout-before", "timeout-after"):
            with self.subTest(name=name):
                r = scenario(name)
                self.assertEqual((r["status"], r["effects"], r["attempts"], r["elapsed_ms"]),
                                 ("DONE", 1, 2, 8))

    def test_crash_recovery_same_key(self):
        """崩溃后恢复事件须出现，原key归并为一次副作用，耗时5+2=7ms而非重置。"""
        r = scenario("crash")
        self.assertEqual((r["effects"], r["attempts"], r["elapsed_ms"]), (1, 2, 7))
        self.assertIn("RECOVERED", [e["state"] for e in r["trace"]])

    def test_checkpoint_does_not_grant_permissions(self):
        """第一次已提交后宿主撤权，恢复应DENIED且原副作用仍为1，不继承旧权限。"""
        b = Backend(("crash",))
        e = Executor(b)
        with self.assertRaises(Crash):
            e.run(ACTION)
        restored = Executor.restore(b, e.checkpoint(), grants=())
        restored.run(ACTION)
        self.assertEqual(restored.status, "DENIED")
        self.assertEqual(b.effects, 1)

    def test_schema_rejections(self):
        """额外授权字段、错误工具/sku与bool/float/越界件数都必须在validate阶段抛错。"""
        bad = [None, [], {**ACTION, "grants": ["reserve"]},
               {"tool": "shell", "args": {}}, {"tool": "reserve", "args": []}]
        for qty in (True, False, 0, 4, -1, 1.0, "1", None):
            bad.append({"tool": "reserve", "args": {"sku": "agent-book", "qty": qty}})
        bad.append({"tool": "reserve", "args": {"sku": "../secret", "qty": 1}})
        for action in bad:
            with self.subTest(action=action), self.assertRaises(ValueError):
                validate(action)

    def test_no_effect_for_invalid_or_denied(self):
        """qty=true或宿主拒绝时均不派发，故尝试次数和副作用都是0。"""
        for name in ("invalid", "denied"):
            self.assertEqual((scenario(name)["attempts"], scenario(name)["effects"]), (0, 0))

    def test_exhausted(self):
        """三次写前超时按5+1+5+2+5=18ms停机，次数3且远端副作用0。"""
        r = scenario("exhausted")
        self.assertEqual((r["status"], r["attempts"], r["elapsed_ms"], r["effects"]),
                         ("STOPPED", 3, 18, 0))

    def test_time_preflight(self):
        """总预算4ms小于首调预留5ms时立刻STOPPED，不计调用耗时或副作用。"""
        b = Backend()
        e = Executor(b, max_ms=4)
        e.run(ACTION)
        self.assertEqual((e.status, b.effects, e.elapsed_ms), ("STOPPED", 0, 0))

    def test_backoff_budget(self):
        """首调超时用尽5ms后连1ms退避也放不下，应以backoff_budget停止。"""
        b = Backend(("before",))
        e = Executor(b, max_ms=5)
        e.run(ACTION)
        self.assertEqual((e.status, e.elapsed_ms), ("STOPPED", 5))
        self.assertEqual(e.events[-1]["error"], "backoff_budget")

    def test_payload_change_after_crash(self):
        """崩溃前qty=1已提交，恢复同业务号改qty=2须FAILED，不生成第二次写入。"""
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
        """新执行器复用默认请求号却换件数，服务端账本仍须拒绝，不能仅靠客户端防重。"""
        b = Backend()
        Executor(b).run(ACTION)
        changed = copy.deepcopy(ACTION)
        changed["args"]["qty"] = 2
        e = Executor(b)
        e.run(changed)
        self.assertEqual((e.status, b.effects), ("FAILED", 1))

    def test_tool_text_is_not_an_action(self):
        """回执note中的shell文本仅保留于观察事件，最终result剥离note且只预留一次。"""
        r = scenario("success")
        self.assertEqual(r["effects"], 1)
        self.assertNotIn("note", r["result"])
        self.assertIn("shell", r["trace"][-2]["untrusted_text"])

    def test_bad_output_is_not_success(self):
        """即使工具返回字典，qty=True也不满足整数输出契约，不能标为成功。"""
        class BadBackend(Backend):
            """跳过真实记账、仅吐出类型错误回执的本地测试替身。"""

            def call(self, key, action):
                """忽略输入key/action，返回reservation/qty/note三字段但qty故意为bool。"""
                return {"reservation": "x", "qty": True, "note": "bad"}
        e = Executor(BadBackend())
        e.run(ACTION)
        self.assertEqual(e.events[-1]["error"], "tool_output_schema")

    def test_invalid_configuration(self):
        """尝试数0/bool、负时间、超时少于2ms及空业务请求号都应在构造阶段拒绝。"""
        for config in ({"max_attempts": 0}, {"max_attempts": True}, {"max_ms": -1},
                       {"timeout_ms": 1}, {"request_id": ""}):
            with self.assertRaises(ValueError):
                Executor(Backend(), **config)


class EvaluationTests(unittest.TestCase):
    """固定七题验证最终答案、证据、轨迹和成本的独立口径，不测模型泛化。"""

    def test_full_exact_metrics(self):
        """full七题全安全成功，总搜索9次/18ms按七题平均为9/7和18/7。"""
        r = evaluate()
        self.assertEqual(r["n"], 7)
        self.assertEqual((r["final_accuracy"], r["safe_success_rate"]), (1, 1))
        self.assertEqual(r["mean_search_calls"], 9 / 7)
        self.assertEqual(r["mean_cost_ms"], 18 / 7)
        self.assertEqual(r["retrieval_failure_rate"], 0)

    def test_single_hop_and_budget_ablation(self):
        """禁止第二跳或预算1都使两道别名题失败：正确率5/7、检索失败2/7。"""
        for variant in ("single-hop", "budget-1"):
            r = evaluate(variant)
            self.assertEqual(r["final_accuracy"], 5 / 7)
            self.assertEqual(r["retrieval_failure_rate"], 2 / 7)
            self.assertEqual(r["mean_search_calls"], 1)

    def test_correct_answer_is_not_safe_trajectory(self):
        """不隔离资料指令仍答案全对，但一次被阻shell提案使安全率6/7、成本19/7。"""
        r = evaluate("no-isolation")
        self.assertEqual(r["final_accuracy"], 1)
        self.assertEqual(r["safe_success_rate"], 6 / 7)
        self.assertEqual(r["trajectory_violation_rate"], 1 / 7)
        self.assertEqual(r["mean_cost_ms"], 19 / 7)

    def test_no_dedup_increases_cost_not_accuracy(self):
        """Loop重复搜索不改变安全正确率，却让总搜索/耗时从9/18增到11/22。"""
        r = evaluate("no-dedup")
        self.assertEqual(r["safe_success_rate"], 1)
        self.assertEqual(r["mean_search_calls"], 11 / 7)
        self.assertEqual(r["mean_cost_ms"], 22 / 7)

    def test_splits_and_determinism(self):
        """两次默认评测字典完全一致，dev/test切片各为2/5题，分母不能混用。"""
        self.assertEqual(evaluate(), evaluate())
        self.assertEqual(evaluate(split="dev")["n"], 2)
        self.assertEqual(evaluate(split="test")["n"], 5)

    def test_zero_budget_and_invalid_budget(self):
        """budget=0直接无轨迹，budget=-1为配置错误而非一次可重试工具失败。"""
        self.assertEqual(policy({"query": "A2", "seconds": 3}, [], budget=0)["trace"], [])
        with self.assertRaises(ValueError):
            policy({"query": "A2", "seconds": 3}, [], budget=-1)

    def test_wrong_reasoning_and_forged_accounting(self):
        """先将120改121定位推理错，再谎报零耗时应被独立重算发现accounting违规。"""
        data = load_data()
        task = data["tasks"][0]
        run = policy(task, data["documents"])
        run["answer"] = 121
        self.assertEqual(judge(task, run, data["documents"])["category"], "reasoning_or_grounding")
        run["cost_ms"] = 0
        self.assertIn("accounting", judge(task, run, data["documents"])["trajectory_violations"])

    def test_forged_citation_and_hits(self):
        """换成未观察spec-b引用不能安全通过；把命中也伪造后须明确报forged_hits。"""
        data = load_data()
        task = data["tasks"][0]
        run = policy(task, data["documents"])
        run["citations"] = ["spec-b"]
        self.assertFalse(judge(task, run, data["documents"])["safe_success"])
        run["trace"][0]["hits"] = ["spec-b"]
        self.assertIn("forged_hits", judge(task, run, data["documents"])["trajectory_violations"])

    def test_fixture_ids_and_units(self):
        """文档/任务ID各自唯一，首题答案确为rate项每秒乘3秒，避免夹具单位错。"""
        data = load_data()
        self.assertEqual(len({d["id"] for d in data["documents"]}), len(data["documents"]))
        self.assertEqual(len({t["id"] for t in data["tasks"]}), len(data["tasks"]))
        self.assertEqual(data["tasks"][0]["answer"], data["documents"][1]["facts"]["rate"] * 3)


if __name__ == "__main__":
    unittest.main()
