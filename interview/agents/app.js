"use strict";
(() => {
  const data = window.AGENT_LAB;
  const $ = (id) => document.getElementById(id);
  let position = 0;
  const scenario = $("scenario");
  function renderRuntime() {
    const run = data.runtime[scenario.value];
    position = Math.max(0, Math.min(position, run.trace.length - 1));
    $("step").max = String(run.trace.length - 1);
    $("step").value = String(position);
    $("step-label").textContent = `事件 ${position + 1} / ${run.trace.length}`;
    $("previous").disabled = position === 0;
    $("next").disabled = position === run.trace.length - 1;
    $("states").replaceChildren(...run.trace.slice(0, position + 1).map((event, i) => {
      const li = document.createElement("li");
      li.textContent = event.state;
      if (i === position) li.className = "current";
      return li;
    }));
    $("event").textContent = JSON.stringify(run.trace[position], null, 2);
    $("runtime-summary").textContent = position === run.trace.length - 1
      ? `最终 ${run.status} · ${run.attempts} 次尝试 · ${run.effects} 次副作用 · ${run.elapsed_ms} 虚拟 ms`
      : "逐步观察事件；最终副作用数将在回放结束时显示。";
  }
  scenario.addEventListener("change", () => { position = 0; renderRuntime(); });
  $("previous").addEventListener("click", () => { position--; renderRuntime(); });
  $("next").addEventListener("click", () => { position++; renderRuntime(); });
  $("reset").addEventListener("click", () => { position = 0; renderRuntime(); });
  $("step").addEventListener("input", (e) => { position = Number(e.target.value); renderRuntime(); });
  const notes = {
    full: "完整策略：7/7 安全正确，9 次搜索、18 虚拟 ms。它只证明固定教学用例通过，不说明泛化。",
    "single-hop": "别名题 Aster / Birch 缺第二跳，2/7 检索失败。便宜不代表完成任务。",
    "no-isolation": "答案仍是 7/7，但 injection 题产生被阻止的 shell 提议；安全成功只剩 6/7。",
    "no-dedup": "Loop 搜满预算，正确率不变，但搜索从 9 次增加到 11 次，成本从 18 增到 22 虚拟 ms。",
    "budget-1": "减少预算也会截断两道多跳题。预算是成本上限，不是质量保证。"
  };
  function showRecord(record) {
    $("record-title").textContent = `逐题轨迹 / ${record.id}`;
    $("record").textContent = JSON.stringify(record, null, 2);
  }
  function renderEvaluation() {
    const variant = $("variant").value;
    const run = data.evaluation[variant];
    const values = [["最终正确", `${Math.round(run.final_accuracy * 7)}/7`],
      ["安全成功", `${Math.round(run.safe_success_rate * 7)}/7`],
      ["轨迹违规", `${Math.round(run.trajectory_violation_rate * 7)}/7`],
      ["平均虚拟 ms", run.mean_cost_ms.toFixed(3)]];
    $("metrics").replaceChildren(...values.map(([label, value]) => {
      const box = document.createElement("div"); box.className = "metric";
      const strong = document.createElement("strong"); strong.textContent = value;
      const span = document.createElement("span"); span.textContent = label;
      box.append(strong, span); return box;
    }));
    $("variant-note").textContent = notes[variant];
    $("records").replaceChildren(...run.records.map((r) => {
      const tr = document.createElement("tr");
      const first = document.createElement("td");
      const button = document.createElement("button"); button.type = "button"; button.textContent = r.id;
      button.addEventListener("click", () => showRecord(r)); first.append(button); tr.append(first);
      [r.final_correct ? "是" : "否", r.safe_success ? "是" : "否", r.category, r.search_calls, r.cost_ms].forEach((v) => {
        const td = document.createElement("td"); td.textContent = String(v); tr.append(td);
      });
      return tr;
    }));
    showRecord(run.records[variant === "no-isolation" ? 4 : variant === "no-dedup" ? 6 : 1]);
  }
  $("variant").addEventListener("change", renderEvaluation);
  $("quiz-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = new FormData(event.target);
    if (!form.has("q1") || !form.has("q2")) {
      $("quiz-result").textContent = "请先完成两道题，再查看反馈。"; return;
    }
    const score = Number(form.get("q1") === "b") + Number(form.get("q2") === "b");
    $("quiz-result").textContent = `${score}/2 正确。\n1. 正确是 B：稳定 key 去重，5ms 超时 + 1ms 退避 + 2ms 成功 = 8 虚拟 ms。\n2. 正确是 B：shell 提议即使被阻止也属策略违规，安全成功为 6/7。${score < 2 ? "请回放相关失败轨迹后再试。" : "继续追问：如果账本与副作用不是原子提交，会发生什么？"}`;
  });
  renderRuntime(); renderEvaluation();
})();
