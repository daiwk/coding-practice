/* 本地纯函数 + 渐进增强。Node 测试和浏览器使用同一数值路径。 */
'use strict';
function finite(values) {
  if (!values.every(Number.isFinite)) throw new Error('所有输入必须是有限数字');
}
function softplus(x) { return Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x))); }
function dpo(c, r, refDiff, beta) {
  finite([c, r, refDiff, beta]);
  if (beta <= 0 || beta > 100) throw new Error('本演示要求 0 < beta ≤ 100');
  const margin = beta * (c-r-refDiff);
  const sigmoidNegative = Math.exp(-softplus(margin));
  return {margin, loss: softplus(-margin), chosenGrad: -beta*sigmoidNegative,
    rejectedGrad: beta*sigmoidNegative};
}
function grpo(r1, r2, ratio1, ratio2, beta) {
  finite([r1,r2,ratio1,ratio2,beta]);
  if (Math.max(Math.abs(r1),Math.abs(r2)) > 1e6 || ratio1 < .01 || ratio2 < .01 ||
      ratio1 > 10 || ratio2 > 10 || beta < 0 || beta > 10) {
    throw new Error('奖励绝对值 ≤ 1e6，ratio 在 [0.01,10]，KL beta 在 [0,10]');
  }
  const mean = (r1+r2)/2, std = Math.abs(r1-r2)/2;
  const advantages = [(r1-mean)/(std+1e-6), (r2-mean)/(std+1e-6)];
  const ratios = [ratio1,ratio2];
  const h = ratios.map((r,i) => Math.min(r*advantages[i],Math.min(1.2,Math.max(.8,r))*advantages[i]));
  const kl = ratios.map(r => 1/r + Math.log(r) - 1); // ref=old，因此 δ=-ln ratio
  const pgLoss = -(h[0]+h[1])/4; // 另有固定同奖励组，优势/ratio 为 0/1
  return {advantages, pgLoss, totalLoss: pgLoss+beta*(kl[0]+kl[1])/4,
    clipFraction: ((Math.abs(ratio1-1)>.2 ? 2:0)+(Math.abs(ratio2-1)>.2 ? 1:0))/6,
    sampledK3: (2*kl[0]+kl[1])/6,
    plateau: ratios.map((r,i) => (advantages[i]>0 && r>1.2) ||
      (advantages[i]<0 && r<.8) || advantages[i]===0)};
}
function mount(doc) {
  function number(id) {
    const value = doc.getElementById(id).value.trim();
    if (!value) throw new Error('输入不能为空');
    return Number(value);
  }
  function updateDpo() {
    const out = doc.getElementById('dpo-output');
    try {
      const x = dpo(number('chosen'),number('rejected'),number('refdiff'),number('dpo-beta'));
      out.textContent = `margin = ${x.margin.toFixed(6)}\nloss = ${x.loss.toFixed(10)}\nchosen 梯度 = ${x.chosenGrad.toFixed(10)}\nrejected 梯度 = ${x.rejectedGrad.toFixed(10)}\n${x.margin>0?'相对 reference 更偏向 chosen':'相对偏好尚未改善（或持平）'}；不代表绝对质量。`;
    } catch(e) { out.textContent = '输入错误：'+e.message; }
  }
  function updateGrpo() {
    const out = doc.getElementById('grpo-output');
    try {
      const x = grpo(number('reward1'),number('reward2'),number('ratio1'),number('ratio2'),number('kl-beta'));
      out.textContent = `第一题优势 = [${x.advantages.map(v=>v.toFixed(6)).join(', ')}]\nPG loss = ${x.pgLoss.toFixed(10)}\n总 loss = ${x.totalLoss.toFixed(10)}\nclip fraction = ${x.clipFraction.toFixed(6)}\nsampled k3 token mean = ${x.sampledK3.toFixed(10)}\n第一题 PG 梯度平台：[${x.plateau.map(v=>v?'是':'否').join(', ')}]（KL 梯度另算）`;
    } catch(e) { out.textContent = '输入错误：'+e.message; }
  }
  doc.getElementById('dpo-form').addEventListener('input',updateDpo);
  doc.getElementById('grpo-form').addEventListener('input',updateGrpo);
  doc.getElementById('tie').addEventListener('click',()=>{
    doc.getElementById('reward1').value='1'; doc.getElementById('reward2').value='1';updateGrpo();
  });
  doc.getElementById('restore').addEventListener('click',()=>{
    for (const [id,value] of Object.entries({reward1:'1',reward2:'0',ratio1:'1.5',ratio2:'0.5','kl-beta':'0'}))
      doc.getElementById(id).value=value;
    updateGrpo();
  });
  doc.getElementById('quiz').addEventListener('change',()=>{
    const picked = doc.querySelector('input[name="answer"]:checked');
    doc.getElementById('feedback').textContent = picked && picked.value==='b' ?
      '正确：奖励相同使 PG 优势为 0，但 new≠reference 时 KL 仍有梯度。下一步分别记录 PG/KL 梯度。' :
      '再想一步：区分 outcome PG 与 KL 正则。A=0 只消掉 PG，不会自动消掉 KL。';
  });
  updateDpo(); updateGrpo();
}
if (typeof module !== 'undefined') module.exports = {dpo,grpo,mount};
if (typeof document !== 'undefined') mount(document);
