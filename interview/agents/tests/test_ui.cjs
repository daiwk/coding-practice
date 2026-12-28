// Minimal deterministic DOM harness: interaction logic only, not browser rendering.
// Run: node interview/agents/tests/test_ui.cjs
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const root = path.resolve(__dirname, "..");
const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
class Element {
  constructor() { this.children = []; this.listeners = {}; this.value = ""; this.textContent = ""; }
  addEventListener(type, handler) { this.listeners[type] = handler; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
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
const context = { window: {}, document: {
  getElementById: (id) => { assert(ids[id], `unknown id ${id}`); return ids[id]; },
  createElement: () => new Element()
}, FormData: class { has(k) { return answers.has(k); } get(k) { return answers.get(k); } } };
vm.createContext(context);
for (const file of ["demo-data.js", "app.js"]) {
  vm.runInContext(fs.readFileSync(path.join(root, file), "utf8"), context, { filename: file });
}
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
ids["quiz-form"].fire("submit");
assert.match(ids["quiz-result"].textContent, /先完成/);
answers = new Map([["q1", "a"], ["q2", "a"]]); ids["quiz-form"].fire("submit");
assert.match(ids["quiz-result"].textContent, /0\/2/);
answers = new Map([["q1", "b"], ["q2", "b"]]); ids["quiz-form"].fire("submit");
assert.match(ids["quiz-result"].textContent, /2\/2/);
console.log("PASS: all scenarios, five variants, record replay, slider, buttons, and quiz feedback (DOM harness; no visual browser)");
