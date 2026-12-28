'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {dpo,grpo,mount} = require('./demo.js');
const near = (a,b) => assert.ok(Math.abs(a-b)<1e-10,`${a} != ${b}`);
const a = dpo(-2,-3,0,.2);
near(a.loss,.5981388693815918);near(a.chosenGrad,-.09003320053750442);
near(dpo(-12,-13,0,.2).loss,a.loss);
assert.ok(Number.isFinite(dpo(-1000,0,0,100).loss));
assert.throws(()=>dpo(-2,-3,0,NaN));
const b = grpo(1,0,1.5,.5,0);
near(b.pgLoss,-.09999980000039996);near(b.sampledK3,.07518606149828616);
near(b.clipFraction,.5);assert.deepEqual(b.plateau,[true,true]);
near(grpo(1,1,1.5,.5,0).pgLoss,0);
assert.ok(grpo(1,1,1.5,.5,.04).totalLoss>0);
assert.throws(()=>grpo(1,0,0,.5,0));
// 无需浏览器依赖的 DOM 接线烟测：元素 ID 来自实际 HTML，而不是手工另造列表。
const html = fs.readFileSync(path.join(__dirname,'index.html'),'utf8');
const nodes = {};
for (const match of html.matchAll(/\bid="([^"]+)"[^>]*>/g)) {
  const value = match[0].match(/\bvalue="([^"]*)"/);
  nodes[match[1]] = {value:value?value[1]:'',textContent:'',handlers:{},
    addEventListener(type,fn){this.handlers[type]=fn;}};
}
let answer = 'a';
mount({getElementById:id=>{assert.ok(nodes[id],`missing #${id}`);return nodes[id];},
  querySelector:()=>({value:answer})});
assert.ok(nodes['dpo-output'].textContent.includes('0.5981388694'));
assert.ok(nodes['grpo-output'].textContent.includes('-0.0999998000'));
nodes.tie.handlers.click();assert.ok(nodes['grpo-output'].textContent.includes('[0.000000, 0.000000]'));
nodes.restore.handlers.click();assert.ok(nodes['grpo-output'].textContent.includes('[0.999998, -0.999998]'));
nodes.chosen.value='';nodes['dpo-form'].handlers.input();
assert.ok(nodes['dpo-output'].textContent.startsWith('输入错误'));
nodes.quiz.handlers.change();assert.ok(nodes.feedback.textContent.startsWith('再想一步'));
answer='b';nodes.quiz.handlers.change();assert.ok(nodes.feedback.textContent.startsWith('正确'));
console.log('PASS: browser math, default fixture, invalid inputs, DOM controls and quiz (Node smoke; not a real browser layout test)');
