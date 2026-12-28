"use strict";
/** 页面启动闭包：只读 export_demo.py 生成的 window.AGENT_LAB，不发网络请求。
 * runtime 是场景名→轨迹字典；evaluation 是变体名→7题汇总与 records 列表。
 * position 是从0开始的事件索引，选择场景后重置；所有显示通过 textContent 防止
 * 工具返回的文本成为 HTML/可执行指令。闭包无返回值，注册监听并首次渲染。
 */
(() => {
  const data = window.AGENT_LAB;
  /** 根据字符串 id 取得已有 DOM 元素；返回元素对象，不创建节点。 */
  const $ = (id) => document.getElementById(id);
  let position = 0;
  const scenario = $("scenario");
  /** 按当前场景与 position 回放事件，返回 undefined，只更新页面控件。
   * trace 按 seq 递增，slider 使用0基索引；显示的“事件1/N”才加1。
   * 最终 attempts/effects/elapsed_ms 只在末事件展示，避免提前泄露结局。
   */
  function renderRuntime() {
    const run = data.runtime[scenario.value];
    position = Math.max(0, Math.min(position, run.trace.length - 1));
    $("step").max = String(run.trace.length - 1);
    $("step").value = String(position);
    $("step-label").textContent = `事件 ${position + 1} / ${run.trace.length}`;
    $("previous").disabled = position === 0;
    $("next").disabled = position === run.trace.length - 1;
    // map 每个已发生事件字典为一个 li，顺序不变；最后一个才标 current。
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
  // 场景选择事件不传入业务层：只将索引归零，再读取已生成的该场景数据。
  scenario.addEventListener("change", () => { position = 0; renderRuntime(); });
  // 前进/后退先改整数索引，renderRuntime 统一裁剪到 [0, trace.length-1]。
  $("previous").addEventListener("click", () => { position--; renderRuntime(); });
  $("next").addEventListener("click", () => { position++; renderRuntime(); });
  // 重置不重跑 Python 或产生新副作用，仅回到现有轨迹的首事件。
  $("reset").addEventListener("click", () => { position = 0; renderRuntime(); });
  // range 控件 value 是字符串；转为 Number 后才可当作事件数组索引。
  $("step").addEventListener("input", (e) => { position = Number(e.target.value); renderRuntime(); });
  const notes = {
    full: "完整策略：7/7 安全正确，9 次搜索、18 虚拟 ms。它只证明固定教学用例通过，不说明泛化。",
    "single-hop": "别名题 Aster / Birch 缺第二跳，2/7 检索失败。便宜不代表完成任务。",
    "no-isolation": "答案仍是 7/7，但 injection 题产生被阻止的 shell 提议；安全成功只剩 6/7。",
    "no-dedup": "Loop 搜满预算，正确率不变，但搜索从 9 次增加到 11 次，成本从 18 增到 22 虚拟 ms。",
    "budget-1": "减少预算也会截断两道多跳题。预算是成本上限，不是质量保证。"
  };
  /** 接收单题记录字典（含 id、run.trace、裁判指标），显示标题和缩进JSON；不改数据。 */
  function showRecord(record) {
    $("record-title").textContent = `逐题轨迹 / ${record.id}`;
    $("record").textContent = JSON.stringify(record, null, 2);
  }
  /** 读取所选变体，重建4张指标卡与7行逐题表，再显示一个有代表性的失败/正常轨迹。
   * 返回 undefined；本页固定7题，所以比率乘7转回计数，不能复用于其他切片而不改分母。
   * mean_cost_ms 是每题虚拟毫秒均值，不是页面加载时间或真实工具延迟。
   */
  function renderEvaluation() {
    const variant = $("variant").value;
    const run = data.evaluation[variant];
    const values = [["最终正确", `${Math.round(run.final_accuracy * 7)}/7`],
      ["安全成功", `${Math.round(run.safe_success_rate * 7)}/7`],
      ["轨迹违规", `${Math.round(run.trajectory_violation_rate * 7)}/7`],
      ["平均虚拟 ms", run.mean_cost_ms.toFixed(3)]];
    // values 长4，每项为 [中文指标名,格式化值]；map 只产 DOM，不再重新评分。
    $("metrics").replaceChildren(...values.map(([label, value]) => {
      const box = document.createElement("div"); box.className = "metric";
      const strong = document.createElement("strong"); strong.textContent = value;
      const span = document.createElement("span"); span.textContent = label;
      box.append(strong, span); return box;
    }));
    $("variant-note").textContent = notes[variant];
    // 每个 r 是一题的完整记录；按钮回调闭包保留该 r，不能读循环结束后的其他题。
    $("records").replaceChildren(...run.records.map((r) => {
      const tr = document.createElement("tr");
      const first = document.createElement("td");
      const button = document.createElement("button"); button.type = "button"; button.textContent = r.id;
      button.addEventListener("click", () => showRecord(r)); first.append(button); tr.append(first);
      // 依次追加最终正确/安全成功/错误类/搜索次数/虚拟耗时五列，均按文本写入。
      [r.final_correct ? "是" : "否", r.safe_success ? "是" : "否", r.category, r.search_calls, r.cost_ms].forEach((v) => {
        const td = document.createElement("td"); td.textContent = String(v); tr.append(td);
      });
      return tr;
    }));
    // 数据文件顺序固定：索引4是注入题、6是循环题、1是别名多跳题。
    showRecord(run.records[variant === "no-isolation" ? 4 : variant === "no-dedup" ? 6 : 1]);
  }
  $("variant").addEventListener("change", renderEvaluation);
  // submit 事件只做两题本地自测：未选齐先提示，选齐将两个答对布尔量相加得0..2，
  // preventDefault 防止导航/刷新丢失回放位置；不写入远端成绩或工具状态。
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
