const test = require('node:test');
const assert = require('node:assert/strict');
const D = require('./demo.js');

// Node测试回调没有参数/返回值；断言失败交给node:test记失败，不修改页面DOM。
// C=3,T=2时可见数4/5，V_j=j的均值1.5/2；同时证明忽略offset会少看前缀。
test('offset=3 chunk=2 matches Python example and uniform-value readout', () => {
  const mask = D.causalMask(3,2);
  assert.deepEqual(mask.map(row=>row.map(Number)),[[1,1,1,1,0],[1,1,1,1,1]]);
  assert.deepEqual(mask.map(row=>row.reduce((s,v,j)=>s+(v?j:0),0)/row.filter(Boolean).length),[1.5,2]);
  assert.deepEqual(D.causalMask(3,2,true).map(r=>r.filter(Boolean).length),[1,2]);
});
// 直接核对巨大分数概率、空行全0，以及非法数值/掩码被拒绝。
test('stable probabilities and all-masked convention',()=>{
  const p = D.softmax([10000,10001],[true,true]);
  assert.ok(Math.abs(p[0]-0.2689414213699951)<1e-12);
  assert.ok(Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-12);
  assert.deepEqual(D.softmax([10000,10001],[false,false]),[0,0]);
  assert.throws(()=>D.softmax([Infinity],[true]));
  assert.throws(()=>D.softmax([1],[1]));
});
// 与Python同一8格数据逐字段对拍，防止UI例子与真实装箱规则各说各话。
test('packing targets, positions and visibility match Python example',()=>{
  const p=D.packing();
  assert.deepEqual(p.tokens,[5,6,2,7,2,0,0,0]);
  assert.deepEqual(p.labels,[6,2,-100,2,-100,-100,-100,-100]);
  assert.deepEqual(p.positions,[0,1,2,0,1,0,0,0]);
  assert.deepEqual(p.mask.map(row=>row.filter(Boolean).length),[1,2,3,1,2,0,0,0]);
  assert.equal(p.count,3);
});
// 两个开关分别注入上下文泄漏和EOS_A→7监督，验证没有一个开关暗中替代另一个。
test('context and target fault switches are independent',()=>{
  const context=D.packing(false,true), target=D.packing(true,false);
  assert.equal(context.mask[3][2],true); assert.equal(context.labels[2],-100);
  assert.equal(target.mask[3][2],false); assert.equal(target.labels[2],7);
  assert.equal(target.count,4); // 不监督末尾 pad 边界，只注入 A→B 这一处错误。
});
// 目标数1/3时正确梯度-.25不等于.5，3/3时碰巧相等不是普适证明。
test('weighted gradient differs unless counts are equal',()=>{
  assert.deepEqual(D.gradientMeans(1,3),{correct:-0.25,wrong:0.5});
  assert.deepEqual(D.gradientMeans(3,3),{correct:0.5,wrong:0.5});
});
// UI通常阻止非法值，纯函数仍必须拒绝负长度、空行、零目标数。
test('reject invalid UI function boundaries',()=>{
  assert.throws(()=>D.causalMask(-1,2)); assert.throws(()=>D.causalMask(1,0));
  assert.throws(()=>D.gradientMeans(0,3)); assert.throws(()=>D.softmax([],[]));
});
