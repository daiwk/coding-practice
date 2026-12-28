/* 本地纯函数同时供网页和 Node 测试使用；无网络、依赖或存储。 */
(function (root) {
  'use strict';
  function integer(name, n) {
    if (!Number.isSafeInteger(n) || n <= 0) throw new Error(name + ' 必须为正整数');
  }
  function training(c) {
    for (const k of ['dp', 'tp', 'pp', 'm']) integer(k, c[k]);
    if (!Number.isInteger(c.zero) || c.zero < 0 || c.zero > 3) throw new Error('ZeRO stage 必须在 0–3');
    if (32 % c.pp || 7e9 % (c.tp * c.pp)) throw new Error('层数32/参数7B必须可按PP/TP均匀切分');
    const q = 7e9 / (c.tp * c.pp), a = 8388608, r = (c.dp - 1) / c.dp * 2 * q;
    if(q<125e6) throw new Error('固定gather unit为125M参数，不可超过本TP/PP rank参数量');
    const state = q * ([16, 4 + 12 / c.dp, 2 + 14 / c.dp, 16 / c.dp][c.zero]);
    const dp = [2 * r, 2 * r, (c.m + 1) * r, 3 * c.m * r][c.zero];
    return {world: c.dp * c.tp * c.pp, global_batch: c.dp * c.m, state,
      buffer_budget: state + (c.zero === 3 && c.dp > 1 ? 250e6 : 0),
      dp_sent: dp, tp_sent: 4 * (32 / c.pp) * c.m * 2 * (c.tp - 1) / c.tp * a,
      pp_replica_sent: 2 * (c.pp - 1) * c.tp * c.m * a,
      ticks: 2 * (c.m + c.pp - 1), bubble: (c.pp - 1) / (c.m + c.pp - 1)};
  }
  function schedule(p, m) {
    integer('PP', p); integer('m', m);
    const ticks = 2 * (m + p - 1), grid = Array.from({length:p}, () => Array(ticks).fill('.'));
    for (let s = 0; s < p; s++) {
      for (let j = 0; j < m; j++) {
        grid[s][s + j] = 'F' + j;
        grid[s][m + p - 1 + (p - 1 - s) + (m - 1 - j)] = 'B' + j;
      }
    }
    return grid;
  }
  function roofline(batch, hkv, tflops=100, bandwidth=1000) {
    integer('batch', batch); integer('Hkv', hkv);
    if (32 % hkv) throw new Error('Hkv 必须整除32');
    if (![tflops, bandwidth].every(x => Number.isFinite(x) && x > 0)) throw new Error('算力/带宽须有限且>0');
    const kv = 2 * 32 * hkv * 128 * 2, s = 2048, t = 2048;
    const flopsPrefill = 2 * 7e9 * batch * s + 4 * 32 * 32 * 128 * batch * s * (s + 1) / 2;
    const flopsDecode = 2 * 7e9 * batch + 4 * 32 * 32 * 128 * batch * (t + 1);
    function bound(flops, bytes) {
      const compute_ms = flops / (tflops * 1e12) * 1000, memory_ms = bytes / (bandwidth * 1e9) * 1000;
      return {flops, bytes, compute_ms, memory_ms, lower_bound_ms: Math.max(compute_ms, memory_ms)};
    }
    return {kv, resident: kv * batch * t,
      prefill: bound(flopsPrefill, 14e9 + kv * batch * s),
      decode: bound(flopsDecode, 14e9 + kv * batch * (t + 1))};
  }
  function paging(size, release=false) {
    integer('page_size', size);
    // A3/B1 与 README 的手算示例一致；先 A 的首块、后 B、再 A。
    const first = Math.min(size, 3), tables = {A:[0], B:[1]};
    let next = 2;
    for (let remaining = 3 - first; remaining > 0; remaining -= size) tables.A.push(next++);
    if (release) delete tables.B;
    const live = release ? 3 : 4, slots = (tables.A.length + (release ? 0 : 1)) * size;
    return {tables, live, slots, slack: slots - live};
  }
  function smallAttention(size, pos=2, q=0) {
    integer('page_size', size);
    if (!Number.isInteger(pos) || pos < 0 || pos > 2 || !Number.isFinite(q)) throw new Error('query/position 无效');
    const k = [[1,2],[3,4],[5,6]], v = [[2,20],[4,40],[6,60]], output=[];
    for (let h=0; h<4; h++) {
      const kh=Math.floor(h/2); let max=-Infinity, z=0, u=0;
      for (let start=0; start<=pos; start+=size) {
        const end=Math.min(start+size,pos+1), scores=[];
        for (let j=start; j<end; j++) scores.push(q*k[j][kh]);
        const nextMax=Math.max(max,...scores), a=Math.exp(max-nextMax);
        z*=a; u*=a;
        for (let j=start; j<end; j++) {const w=Math.exp(q*k[j][kh]-nextMax); z+=w; u+=w*v[j][kh];}
        max=nextMax;
      }
      output.push(u/z);
    }
    return output;
  }
  function init() {
    const el = id => document.getElementById(id);
    const value = id => Number(el(id).value);
    const gb = n => (n/1e9).toFixed(6), fixed = n => n.toFixed(6);
    if (el('training-form')) {
      const render = () => {
        try {
          const c = {dp:value('dp'),tp:value('tp'),pp:value('pp'),m:value('m'),zero:value('zero')};
          if (c.m>32 || c.pp>8 || c.dp>64 || c.tp>8) throw new Error('演示上限：m≤32, PP/TP≤8, DP≤64');
          const r=training(c);
          el('train-state').textContent=gb(r.state)+' GB';
          el('train-dp').textContent=gb(r.dp_sent)+' GB';
          el('train-bubble').textContent=(100*r.bubble).toFixed(3)+'%';
          el('train-detail').textContent=`world=${r.world}，global batch=${r.global_batch}；状态+一份125M参数gather buffer=${gb(r.buffer_budget)} GB（不是峰值）。TP sent/rank/step=${gb(r.tp_sent)} GB；PP 一份DP replica全部rank sent=${gb(r.pp_replica_sent)} GB。`;
          const table=document.createElement('table');
          const caption=document.createElement('caption');caption.textContent=`GPipe：F/B各1 tick、零通信；总${r.ticks} ticks。绿=forward，蓝=backward，点=idle。`;table.append(caption);
          schedule(c.pp,c.m).forEach((row,s)=>{
            const tr=document.createElement('tr'), th=document.createElement('th');th.scope='row';th.textContent='stage '+s;tr.append(th);
            row.forEach(cell=>{const td=document.createElement('td');td.textContent=cell;td.className=cell==='.'?'idle':cell[0]==='F'?'forward':'backward';tr.append(td);});table.append(tr);
          });
          el('train-timeline').replaceChildren(table);
          el('train-feedback').textContent='已重算：DP 为本rank发送量，不含接收；ZeRO2/3逐microbatch RS。';
        } catch(e) {
          el('train-feedback').textContent='输入错误：'+e.message;
          ['train-state','train-dp','train-bubble','train-detail'].forEach(id=>el(id).textContent='—');
          el('train-timeline').replaceChildren();
        }
      };
      el('training-form').addEventListener('submit',e=>e.preventDefault());
      el('training-form').addEventListener('input',render);
      el('train-reset').addEventListener('click',()=>{el('training-form').reset();render();});render();
    }
    if (el('inference-form')) {
      const render = () => {
        try {
          const size=value('page-size'),pos=value('position'),query=value('query');
          if (size>8 || Math.abs(query)>1000) throw new Error('演示限制：page≤8，|q|≤1000');
          const r=paging(size,el('release-b').checked), out=smallAttention(size,pos,query);
          el('page-map').replaceChildren();
          Object.entries(r.tables).forEach(([seq,ids])=>{const block=document.createElement('span');block.className='page-block'+(seq==='B'?' b':'');block.textContent=seq+' → ['+ids.join(',')+']';el('page-map').append(block);});
          el('page-stats').textContent=`有效${r.live} token；占用${r.slots} slots；内部slack=${r.slack}。B只演示分配/释放，不参与A的attention。`;
          el('attention-out').textContent='A四个query heads输出：['+out.map(x=>fixed(x)).join(', ')+']';
          el('page-feedback').textContent='逻辑位置 j≤'+pos+' 可见。更换页大小不应改变attention结果。';
        }catch(e){
          el('page-feedback').textContent='输入错误：'+e.message;
          el('page-map').replaceChildren();el('page-stats').textContent='—';el('attention-out').textContent='—';
        }
      };
      el('inference-form').addEventListener('submit',e=>e.preventDefault());
      el('inference-form').addEventListener('input',render);render();
    }
    if (el('roofline-form')) {
      const render=()=>{
        try {
          const b=value('batch');if(b>64)throw new Error('演示限制：batch≤64');
          const r=roofline(b,value('hkv'));
          el('kv-size').textContent=(r.resident/2**20).toFixed(2)+' MiB';
          el('prefill-bound').textContent=r.prefill.lower_bound_ms.toFixed(3)+' ms';
          el('decode-bound').textContent=r.decode.lower_bound_ms.toFixed(3)+' ms';
          el('roof-detail').textContent=`KV/token=${r.kv} B。prefill compute=${fixed(r.prefill.compute_ms)} ms / memory=${fixed(r.prefill.memory_ms)} ms；decode compute=${fixed(r.decode.compute_ms)} ms / memory=${fixed(r.decode.memory_ms)} ms。所有时间是乐观下界，不是跑分。`;
          el('roof-error').textContent='';
        }catch(e){el('roof-error').textContent=e.message;['kv-size','prefill-bound','decode-bound','roof-detail'].forEach(id=>el(id).textContent='—');}
      };
      el('roofline-form').addEventListener('submit',e=>e.preventDefault());
      el('roofline-form').addEventListener('input',render);render();
    }
    document.querySelectorAll('[data-quiz]').forEach(button=>button.addEventListener('click',()=>{
      const feedback=el(button.dataset.target);
      feedback.textContent=button.dataset.correct==='true'?'回答正确。'+button.dataset.explain:'还差一步。'+button.dataset.explain;
    }));
    document.querySelectorAll('[data-checklist]').forEach(list=>list.addEventListener('change',()=>{
      const boxes=[...list.querySelectorAll('input[type=checkbox]')];
      el(list.dataset.checklist).textContent='当前能以证据讲清 '+boxes.filter(x=>x.checked).length+' / '+boxes.length+' 项（本页临时自评，不上传、不持久化）。';
    }));
  }
  const api={training,schedule,roofline,paging,smallAttention};
  if(typeof module!=='undefined'&&module.exports) module.exports=api;
  root.SystemsLabs=api;
  if(typeof document!=='undefined') document.addEventListener('DOMContentLoaded',init);
})(typeof globalThis!=='undefined'?globalThis:this);
