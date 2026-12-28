/* 本地纯函数 + 渐进增强。Node 测试和浏览器使用同一数值路径。 */
'use strict';
/** 检查number数组values全为有限数；成功返回undefined，NaN/无穷或非数则抛错。 */
function finite(values) {
  if (!values.every(Number.isFinite)) throw new Error('所有输入必须是有限数字');
}
/** 有限标量x→稳定的ln(1+exp(x))；不另验参，拆正负区间避免exp(大正数)溢出。 */
function softplus(x) { return Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x))); }
/**
 * 一对偏好的DPO：c/r依次是chosen/rejected整段回答logp（nat），refDiff是
 * 冻结参考模型的chosen-rejected分差；beta是(0,100]的有限正数，所有入参为number。
 * 返回{margin,loss,chosenGrad,rejectedGrad}，均为number；margin已乘beta，
 * 梯度对输入c/r而非单token或模型权重。单对损失无batch分母，不改DOM或参数。
 * c/r同时减10会相消；loss降低只表示相对偏好变化，不保证chosen绝对概率上升。
 */
function dpo(c, r, refDiff, beta) {
  finite([c, r, refDiff, beta]);
  if (beta <= 0 || beta > 100) throw new Error('本演示要求 0 < beta ≤ 100');
  const margin = beta * (c-r-refDiff);
  const sigmoidNegative = Math.exp(-softplus(margin));
  return {margin, loss: softplus(-margin), chosenGrad: -beta*sigmoidNegative,
    rejectedGrad: beta*sigmoidNegative};
}
/**
 * 固定两题、每题两回答的GRPO截面，非通用张量接口：第1题奖励为r1/r2，
 * ratio1/ratio2为new/old动作概率比且各回答内所有有效token共用该ratio；
 * 第2题固定奖励[1,1]、ratio=[1,1]。每题两回答长度[2,1]，共4回答/6token。
 * 全部入参为有限number，奖励绝对值≤1e6，ratio∈[.01,10]，KL beta∈[0,10]。
 * 返回advantages长2数值数组、pgLoss/totalLoss标量（回答等权均值）、
 * clipFraction/sampledK3标量（有效token均值）、plateau长2布尔数组。
 * plateau仅指第1题PG分支导数为0，不表示KL或全部参数梯度为0；无训练/DOM副作用。
 */
function grpo(r1, r2, ratio1, ratio2, beta) {
  finite([r1,r2,ratio1,ratio2,beta]);
  if (Math.max(Math.abs(r1),Math.abs(r2)) > 1e6 || ratio1 < .01 || ratio2 < .01 ||
      ratio1 > 10 || ratio2 > 10 || beta < 0 || beta > 10) {
    throw new Error('奖励绝对值 ≤ 1e6，ratio 在 [0.01,10]，KL beta 在 [0,10]');
  }
  // G=2时总体标准差sqrt(sum((r-mean)^2)/2)=|r1-r2|/2，不是样本标准差。
  const mean = (r1+r2)/2, std = Math.abs(r1-r2)/2;
  const advantages = [(r1-mean)/(std+1e-6), (r2-mean)/(std+1e-6)];
  const ratios = [ratio1,ratio2];
  // i是同题回答轴；先比较带符号的两个收益，再整体取负，不能先裁掉所有越界导数。
  const h = ratios.map((r,i) => Math.min(r*advantages[i],Math.min(1.2,Math.max(.8,r))*advantages[i]));
  const kl = ratios.map(r => 1/r + Math.log(r) - 1); // ref=old，因此 δ=-ln ratio
  const pgLoss = -(h[0]+h[1])/4; // 另有固定同奖励组，优势/ratio 为 0/1
  // KL损失按4回答均值；以下两个诊断按token加权2:1，另3个token的ratio均为1。
  return {advantages, pgLoss, totalLoss: pgLoss+beta*(kl[0]+kl[1])/4,
    clipFraction: ((Math.abs(ratio1-1)>.2 ? 2:0)+(Math.abs(ratio2-1)>.2 ? 1:0))/6,
    sampledK3: (2*kl[0]+kl[1])/6,
    plateau: ratios.map((r,i) => (advantages[i]>0 && r>1.2) ||
      (advantages[i]<0 && r<.8) || advantages[i]===0)};
}
/**
 * 给Document或具备getElementById/querySelector的DOM替身接线，返回undefined。
 * 读取现有input，绑定两表单input、同奖/恢复按钮click及测验change，并立即渲染。
 * 仅写value/textContent和注册监听，不请求网络；浏览器脚本末尾自动调用一次，
 * Node导入不挂载。重复调用会叠加监听，调用方应避免对同一文档重复挂载。
 */
function mount(doc) {
  /** 按字符串id读input.value并转number，空白抛错；NaN由后续纯函数的finite拒绝。 */
  function number(id) {
    const value = doc.getElementById(id).value.trim();
    if (!value) throw new Error('输入不能为空');
    return Number(value);
  }
  /** 无参读chosen/rejected/refdiff/beta四框，更新DPO文字或显示输入错误；无返回值。 */
  function updateDpo() {
    const out = doc.getElementById('dpo-output');
    try {
      const x = dpo(number('chosen'),number('rejected'),number('refdiff'),number('dpo-beta'));
      out.textContent = `margin = ${x.margin.toFixed(6)}\nloss = ${x.loss.toFixed(10)}\nchosen 梯度 = ${x.chosenGrad.toFixed(10)}\nrejected 梯度 = ${x.rejectedGrad.toFixed(10)}\n${x.margin>0?'相对 reference 更偏向 chosen':'相对偏好尚未改善（或持平）'}；不代表绝对质量。`;
    } catch(e) { out.textContent = '输入错误：'+e.message; }
  }
  /** 无参读两奖励、两ratio和KL beta五框，更新GRPO指标/平台文字，捕获输入错；无返回值。 */
  function updateGrpo() {
    const out = doc.getElementById('grpo-output');
    try {
      const x = grpo(number('reward1'),number('reward2'),number('ratio1'),number('ratio2'),number('kl-beta'));
      out.textContent = `第一题优势 = [${x.advantages.map(v=>v.toFixed(6)).join(', ')}]\nPG loss = ${x.pgLoss.toFixed(10)}\n总 loss = ${x.totalLoss.toFixed(10)}\nclip fraction = ${x.clipFraction.toFixed(6)}\nsampled k3 token mean = ${x.sampledK3.toFixed(10)}\n第一题 PG 梯度平台：[${x.plateau.map(v=>v?'是':'否').join(', ')}]（KL 梯度另算）`;
    } catch(e) { out.textContent = '输入错误：'+e.message; }
  }
  doc.getElementById('dpo-form').addEventListener('input',updateDpo);
  doc.getElementById('grpo-form').addEventListener('input',updateGrpo);
  // 点击“同奖”只将两奖励框置1，保留ratio与beta再重算；回调无返回值。
  doc.getElementById('tie').addEventListener('click',()=>{
    doc.getElementById('reward1').value='1'; doc.getElementById('reward2').value='1';updateGrpo();
  });
  // 点击恢复时写回五个默认字符串，再重算；不是重置模型或清空其他表单。
  doc.getElementById('restore').addEventListener('click',()=>{
    for (const [id,value] of Object.entries({reward1:'1',reward2:'0',ratio1:'1.5',ratio2:'0.5','kl-beta':'0'}))
      doc.getElementById(id).value=value;
    updateGrpo();
  });
  // 测验change读取当前选中项，b为正确；无选中与答错同样显示提示，不提交答案。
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
