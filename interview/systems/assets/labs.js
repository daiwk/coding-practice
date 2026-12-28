/* 本地纯函数同时供网页和 Node 测试使用；无网络、依赖或存储。 */
/* 这个立即调用的函数把 API 挂到 root.SystemsLabs，Node 下同时导出 module.exports；
 * 浏览器只注册 DOMContentLoaded，等表单真正存在后才读 DOM，不会上传输入。 */
(function (root) {
  'use strict';
  /** 检查带名称的标量 n 为正安全整数；成功返回 undefined，失败抛 Error。 */
  function integer(name, n) {
    if (!Number.isSafeInteger(n) || n <= 0) throw new Error(name + ' 必须为正整数');
  }
  /**
   * 将配置 c={dp,tp,pp,m,zero} 换成固定 7B/32层训练预算，不执行训练。
   * dp/tp/pp 是三维并行份数，m 是每步 microbatch 数，每份1序列；zero 为0..3。
   * 返回 world/global_batch 计数、state/buffer_budget 每rank字节、dp_sent/tp_sent
   * 每rank每步发送字节、pp_replica_sent 单份DP replica总发送字节，以及 ticks/bubble。
   * ticks 为等时工序数、bubble 为0..1比例，不是毫秒；忽略激活与真实峰值/通信重叠。
   * 配置必须可均分参数/层，且每rank至少125M参数，否则抛 Error，不改 c。
   */
  function training(c) {
    for (const k of ['dp', 'tp', 'pp', 'm']) integer(k, c[k]);
    if (!Number.isInteger(c.zero) || c.zero < 0 || c.zero > 3) throw new Error('ZeRO stage 必须在 0–3');
    if (32 % c.pp || 7e9 % (c.tp * c.pp)) throw new Error('层数32/参数7B必须可按PP/TP均匀切分');
    const q = 7e9 / (c.tp * c.pp), a = 8388608, r = (c.dp - 1) / c.dp * 2 * q;
    // q 是本TP/PP rank的参数个数；a 是固定激活消息字节，r 是一次2B/参数
    // ring reduce-scatter/all-gather 的本rank发送量，均不是整机通信总和。
    if(q<125e6) throw new Error('固定gather unit为125M参数，不可超过本TP/PP rank参数量');
    const state = q * ([16, 4 + 12 / c.dp, 2 + 14 / c.dp, 16 / c.dp][c.zero]);
    // 每参数16B=2B权重+2B梯度+12B优化器；ZeRO按stage依次分摊这些常驻量。
    // 不同stage的RS/AG频率随microbatch改变，故不能把所有通信统一除以dp。
    const dp = [2 * r, 2 * r, (c.m + 1) * r, 3 * c.m * r][c.zero];
    return {world: c.dp * c.tp * c.pp, global_batch: c.dp * c.m, state,
      buffer_budget: state + (c.zero === 3 && c.dp > 1 ? 250e6 : 0),
      dp_sent: dp, tp_sent: 4 * (32 / c.pp) * c.m * 2 * (c.tp - 1) / c.tp * a,
      pp_replica_sent: 2 * (c.pp - 1) * c.tp * c.m * a,
      ticks: 2 * (c.m + c.pp - 1), bubble: (c.pp - 1) / (c.m + c.pp - 1)};
  }
  /**
   * 为正整数 p 个流水stage、m 个microbatch返回字符串网格 [p,2*(m+p-1)]。
   * 行=stage，列=等时tick，Fj/Bj表示第j份前/反向，'.'为空闲；GPipe先全前向
   * 再逆序反向，每工序1 tick且通信为0。无真实任务调度或计时副作用。
   */
  function schedule(p, m) {
    integer('PP', p); integer('m', m);
    const ticks = 2 * (m + p - 1), grid = Array.from({length:p}, () => Array(ticks).fill('.'));
    for (let s = 0; s < p; s++) {
      for (let j = 0; j < m; j++) {
        grid[s][s + j] = 'F' + j;
        // 反向先等所有前向结束，再沿stage反向传播且按microbatch逆序，
        // 所以这里同时出现 (p-1-s) 和 (m-1-j)，不能照抄前向列号。
        grid[s][m + p - 1 + (p - 1 - s) + (m - 1 - j)] = 'B' + j;
      }
    }
    return grid;
  }
  /**
   * 固定7B、32层、Hq=32、每头128维、2B元素，估prefill/decode乐观下界。
   * batch 是正请求数B，hkv为KV头数且整除32；tflops单位TFLOP/s，bandwidth
   * 为十进制GB/s。提示S=2048、旧历史T=2048；prefill一次消费[B,S]，decode
   * 每请求消费1项并读T+1个KV位置。返回 kv:B/token、resident:全批KV字节，
   * 以及两个阶段{flops,bytes,compute_ms,memory_ms,lower_bound_ms}对象。
   * 计算量按Q头计，缓存字节按KV头计；不分配模型/测硬件，非法数值抛Error。
   */
  function roofline(batch, hkv, tflops=100, bandwidth=1000) {
    integer('batch', batch); integer('Hkv', hkv);
    if (32 % hkv) throw new Error('Hkv 必须整除32');
    if (![tflops, bandwidth].every(x => Number.isFinite(x) && x > 0)) throw new Error('算力/带宽须有限且>0');
    const kv = 2 * 32 * hkv * 128 * 2, s = 2048, t = 2048;
    const flopsPrefill = 2 * 7e9 * batch * s + 4 * 32 * 32 * 128 * batch * s * (s + 1) / 2;
    const flopsDecode = 2 * 7e9 * batch + 4 * 32 * 32 * 128 * batch * (t + 1);
    /** 将FLOP与字节标量按闭包算力/带宽换算成ms，返回两下界及较大值对象。 */
    function bound(flops, bytes) {
      const compute_ms = flops / (tflops * 1e12) * 1000, memory_ms = bytes / (bandwidth * 1e9) * 1000;
      return {flops, bytes, compute_ms, memory_ms, lower_bound_ms: Math.max(compute_ms, memory_ms)};
    }
    return {kv, resident: kv * batch * t,
      prefill: bound(flopsPrefill, 14e9 + kv * batch * s),
      decode: bound(flopsDecode, 14e9 + kv * batch * (t + 1))};
  }
  /**
   * 用页长size（正整数token/页）模拟A=3token/B=1token的交错分配，返回
   * {tables:{A:页号[],B?:页号[]},live:有效token,slots:分配槽,slack:空槽}。
   * release=true在结果里删B并减去一页；每次重算新对象，没有跨调用持久页池。
   */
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
  /**
   * 对固定3-token A做单query在线分块softmax；size是token/块，pos∈{0,1,2}
   * 为含当前token的绝对可见上限，q是所有Q头共用的有限标量。返回4个标量输出
   * [Hq=4]，并非[batch,token,head,dim]张量；这里D=1，sqrt(D)=1可省略。
   * k/v写成[3,2]（token,KV头），每连续2个Q头共享1个KV头；不读取B缓存。
   * 改页长只改归约分组，不改注意力语义；非法size/pos/q抛Error，无DOM副作用。
   */
  function smallAttention(size, pos=2, q=0) {
    integer('page_size', size);
    if (!Number.isInteger(pos) || pos < 0 || pos > 2 || !Number.isFinite(q)) throw new Error('query/position 无效');
    const k = [[1,2],[3,4],[5,6]], v = [[2,20],[4,40],[6,60]], output=[];
    for (let h=0; h<4; h++) {
      // h=0/1映射kh=0，h=2/3映射kh=1；不能用 h%2 交错选KV头。
      const kh=Math.floor(h/2); let max=-Infinity, z=0, u=0;
      for (let start=0; start<=pos; start+=size) {
        const end=Math.min(start+size,pos+1), scores=[];
        for (let j=start; j<end; j++) scores.push(q*k[j][kh]);
        const nextMax=Math.max(max,...scores), a=Math.exp(max-nextMax);
        // 旧分子u/分母z都按新最大值重标定，第一块a=exp(-Infinity)=0。
        // 若各块先各自softmax后求均值，就会丢失块间概率质量比例。
        z*=a; u*=a;
        for (let j=start; j<end; j++) {const w=Math.exp(q*k[j][kh]-nextMax); z+=w; u+=w*v[j][kh];}
        max=nextMax;
      }
      output.push(u/z);
    }
    return output;
  }
  /**
   * DOM就绪后绑定本页存在的表单、测验和清单；无参数，返回undefined。
   * 数值仍由上面的纯函数算，这里只读输入、写textContent/表格和注册事件；
   * 错误显示在反馈区并清掉旧结果，不发网络请求，也不持久化自评状态。
   */
  function init() {
    // el(id:string) 返回对应Element或null；后续value仅接收本页已存在的输入ID。
    const el = id => document.getElementById(id);
    // value(id:string) 读输入文本转Number；空文本为0，无效文本为NaN，交给业务校验。
    const value = id => Number(el(id).value);
    // gb(n:字节数)返回六位小数的十进制GB字符串；fixed(n:数值)仅格式化不换单位。
    const gb = n => (n/1e9).toFixed(6), fixed = n => n.toFixed(6);
    if (el('training-form')) {
      // render无参数/返回值：读取五项配置，重画预算和[p,ticks]表格；
      // 失败时反馈错误并清空表格。输入/重置事件均调用它，不提交表单到服务器。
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
            // 外层一行对应stage，内层每格对应一个tick；CSS类只编码F/B/空闲状态。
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
      // 本render无参数、返回undefined；读页长/逻辑位置/query/释放勾选，
      // 输出页号映射、槽计数和4个Q头值，错误时清空旧结果并显示原因。
      // 它重算纯示例，不把浏览器点击误称为真正引擎的KV追加/释放操作。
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
      // 本render无参数、返回undefined，读batch/Hkv并重画解析下界，错误时清旧值；
      // resident字节转MiB用2**20，时间直接显示ms。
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
    // 每个测验点击回调仅把按钮自带的正确标记/解释写到目标元素，不进行后台评分。
    document.querySelectorAll('[data-quiz]').forEach(button=>button.addEventListener('click',()=>{
      const feedback=el(button.dataset.target);
      feedback.textContent=button.dataset.correct==='true'?'回答正确。'+button.dataset.explain:'还差一步。'+button.dataset.explain;
    }));
    // 清单change回调统计本清单checked数/总数，返回undefined，刷新后自评即丢失。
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
