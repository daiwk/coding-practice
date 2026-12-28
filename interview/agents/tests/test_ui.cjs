// Minimal deterministic DOM harness: interaction logic only, not browser rendering.
// Run: node interview/agents/tests/test_ui.cjs
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const root = path.resolve(__dirname, "..");
const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
/** 内存DOM替身：children保留节点插入顺序，listeners按事件名存一个回调。
 * value/textContent是字符串；不实现布局、HTML解析或浏览器安全隔离。
 */
class Element {
  /** 无参数建空节点，不关联真实document或屏幕。 */
  constructor() { this.children = []; this.listeners = {}; this.value = ""; this.textContent = ""; }
  /** 保存(type字符串→handler函数)；本测试每种事件仅一个监听器，无返回值。 */
  addEventListener(type, handler) { this.listeners[type] = handler; }
  /** 按参数顺序将节点对象追加到children，模拟页面建表与指标卡。 */
  append(...nodes) { this.children.push(...nodes); }
  /** 以节点参数列表整体替换children，验证重渲染不会追加重复行。 */
  replaceChildren(...nodes) { this.children = nodes; }
  /** 同步触发已注册type，target为自身；空preventDefault仅供submit回调调用。 */
  fire(type) { this.listeners[type]({ target: this, preventDefault() {} }); }
}
const ids = {};
for (const m of html.matchAll(/\bid="([^"]+)"/g)) {
  assert(!ids[m[1]], `duplicate id ${m[1]}`);
  ids[m[1]] = new Element();
}
ids.scenario.value = "timeout-after";
ids.variant.value = "full";
let answers = new Map();
// vm上下文只暴露本地节点与答案替身；getElementById必须命中HTML收集到的id，
// createElement返回空Element。FormData每次读可替换的answers，模拟各次表单选择。
const context = { window: {}, document: {
  /** 验证字符串id确实在HTML中，并返回同一节点对象，未知id立即断言失败。 */
  getElementById: (id) => { assert(ids[id], `unknown id ${id}`); return ids[id]; },
  /** 忽略标签名，仅创建用于验证children和文本的节点，不渲染。 */
  createElement: () => new Element()
}, FormData: class {
  /** 按题目名k返回当前答案Map是否已选择的bool。 */
  has(k) { return answers.has(k); }
  /** 按题目名k取所选字符串，如q1→b；未选时为undefined。 */
  get(k) { return answers.get(k); }
} };
vm.createContext(context);
for (const file of ["demo-data.js", "app.js"]) {
  vm.runInContext(fs.readFileSync(path.join(root, file), "utf8"), context, { filename: file });
}
// 默认提交后超时轨迹：首事件VALIDATED，滑到索引6后显示2次尝试、1次写入、8ms。
assert.equal(ids.previous.disabled, true);
assert.match(ids.event.textContent, /VALIDATED/);
ids.next.fire("click");
assert.match(ids.event.textContent, /DISPATCH/);
ids.step.value = "6"; ids.step.fire("input");
assert.match(ids["runtime-summary"].textContent, /2 次尝试 · 1 次副作用 · 8 虚拟 ms/);
assert.equal(ids.next.disabled, true);
ids.reset.fire("click");
assert.equal(ids.step.value, "0");
for (const [name, run] of Object.entries(context.window.AGENT_LAB.runtime)) {
  ids.scenario.value = name; ids.scenario.fire("change");
  ids.step.value = String(run.trace.length - 1); ids.step.fire("input");
  assert.match(ids["runtime-summary"].textContent, new RegExp(run.status));
  assert.equal(JSON.parse(ids.event.textContent).state, run.trace.at(-1).state);
}
// 所有变体均固定7题/4指标，逐个点击记录按钮后JSON的id必须等于按钮题目id。
for (const variant of Object.keys(context.window.AGENT_LAB.evaluation)) {
  ids.variant.value = variant; ids.variant.fire("change");
  assert.equal(ids.records.children.length, 7);
  assert.equal(ids.metrics.children.length, 4);
  for (const row of ids.records.children) {
    const button = row.children[0].children[0]; button.fire("click");
    assert.equal(JSON.parse(ids.record.textContent).id, button.textContent);
  }
}
ids.variant.value = "no-isolation"; ids.variant.fire("change");
assert.match(ids.record.textContent, /trajectory_violation/);
assert.match(ids.record.textContent, /shell/);
// 分别检验未答齐、全错、全对的三种submit反馈，而不是只检查事件处理器没有抛错。
ids["quiz-form"].fire("submit");
assert.match(ids["quiz-result"].textContent, /先完成/);
answers = new Map([["q1", "a"], ["q2", "a"]]); ids["quiz-form"].fire("submit");
assert.match(ids["quiz-result"].textContent, /0\/2/);
answers = new Map([["q1", "b"], ["q2", "b"]]); ids["quiz-form"].fire("submit");
assert.match(ids["quiz-result"].textContent, /2\/2/);
console.log("PASS: all scenarios, five variants, record replay, slider, buttons, and quiz feedback (DOM harness; no visual browser)");
