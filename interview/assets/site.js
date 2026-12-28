/* 旧练习工作台的本机状态与渲染：依赖 window.CATALOG，不联网、不执行示例。
   exercises 按题号索引 {completed:boolean, note:string, scores:number[5]}；
   scores 顺序对应 dimensions，各维 0–2 分，总分 0–10。笔记仅作文本显示。 */
(() => {
  'use strict';
  const catalog = window.CATALOG || [];
  const key = 'coding-practice:learning:v1';
  const roles = {foundations:'基座 / 预训练',post:'后训练 / 对齐',agents:'Agent / 应用',systems:'训练 / 推理系统'};
  const dimensions = ['契约','推导','实现','测试证据','权衡'];
  /** 按 ID 返回 DOM 节点或 null；调用处按当前目录页/练习页分支判断元素是否存在。 */
  const $ = id => document.getElementById(id);
  /** 把任意值转成适合 HTML 文本/带引号属性的实体字符串，避免笔记或标题注入标签。 */
  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  /** 链接相对 interview/；仅生成站将文本后缀改为 .html，仓库原始页不改地址。 */
  const link = s => {
    if (!s) return '';
    if (document.documentElement.dataset.built !== 'true') return s;
    return s.replace(/\.(md|py|sh|jsonl?|toml|txt)(?=#|$)/, '.$1.html');
  };
  let state = {version:1, exercises:{}};
  let persistent = true;
  /** 在当前页有提示区时写纯文本状态，返回 undefined，不触碰其他应用存储。 */
  function storageStatus(message) {
    if ($('storage-status')) $('storage-status').textContent = message;
  }
  // 只恢复当前 catalog 中的题号；损坏字段降为默认值，笔记最多取 4000 个 UTF-16 单元。
  // 整体 schema/存储失败则保留内存默认状态，不清空其他 key，也不静默假装已持久化。
  try {
    const raw = localStorage.getItem(key);
    if (raw) {
      const saved = JSON.parse(raw);
      if (saved.version !== 1 || !saved.exercises || typeof saved.exercises !== 'object' || Array.isArray(saved.exercises)) throw Error('schema');
      for (const item of catalog) {
        const s = saved.exercises[item.id];
        if (s && typeof s === 'object') state.exercises[item.id] = {
          completed:s.completed === true,
          note:typeof s.note === 'string' ? s.note.slice(0,4000) : '',
          scores:Array.isArray(s.scores) && s.scores.length === 5 ? s.scores.map(n => Number.isInteger(n) && n >= 0 && n <= 2 ? n : 0) : [0,0,0,0,0]
        };
      }
    }
  } catch (_) {
    persistent = false;
    storageStatus('本地存储不可用或记录损坏；本次可练习，但刷新可能丢失。可用重置清理。');
  }
  /** 已保存题号返回原对象，否则返回新的默认记录（不会自动插入 state）。 */
  const record = id => state.exercises[id] || {completed:false,note:'',scores:[0,0,0,0,0]};
  /** 将整个 version=1 状态写本机；失败仍保留内存内容、提示限制并刷新完成进度。 */
  function save() {
    try {
      localStorage.setItem(key,JSON.stringify(state)); persistent = true;
      storageStatus('进度仅保存在此浏览器；不上传，不跨设备同步。');
    } catch (_) {
      persistent = false;
      storageStatus('无法写入本地存储；仅本次有效，刷新可能丢失。');
    }
    updateProgress();
  }
  /** 按 catalog 中 completed=true 的记录数刷新计数/进度条；不是自动验题结果。 */
  function updateProgress() {
    const done = catalog.filter(x => record(x.id).completed).length;
    if ($('header-count')) $('header-count').textContent = done;
    if ($('progress-label')) $('progress-label').textContent = `${done} / ${catalog.length} 已完成`;
    if ($('progress-bar')) { $('progress-bar').max = catalog.length; $('progress-bar').value = done; $('progress-bar').textContent = `${done}/${catalog.length}`; }
  }
  if ($('exercise-grid')) {
    const filters = ['search','role-filter','level-filter','source-filter','status-filter'];
    const params = new URLSearchParams(location.search);
    for (const id of filters) {
      const value = params.get(id);
      if (value !== null && (id === 'search' || Array.from($(id).options).some(o => o.value === value))) $(id).value = value;
    }
    /**
     * 读取五项筛选，按词项交集重建旧练习卡片、空状态、URL 和完成进度。
     * 所有插入模板的数据经 esc；重建会移除旧按钮，点击处理后需恢复新按钮焦点。
     */
    function render() {
      const query = $('search').value.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
      const role = $('role-filter').value, level = $('level-filter').value, source = $('source-filter').value, status = $('status-filter').value;
      const found = catalog.filter(x => (role === 'all' || x.roles.includes(role)) && (level === 'all' || x.level === level) && (source === 'all' || x.source === source) && (status === 'all' || record(x.id).completed === (status === 'done')) && query.every(q => `${x.id} ${x.title} ${x.question} ${x.task} ${x.tags.join(' ')} ${x.code} ${x.command} ${x.roles.map(r => roles[r]).join(' ')}`.toLocaleLowerCase().includes(q)));
      $('result-count').textContent = `显示 ${found.length} / ${catalog.length} 道练习 · 完成状态与复盘仅在本机保存`;
      $('empty-state').hidden = found.length > 0;
      $('exercise-grid').innerHTML = found.map(x => `<article class="exercise-card"><div class="card-top"><span class="card-id">${esc(x.id)}</span><span>${esc(roles[x.roles[0]])}</span><span class="source-badge ${x.source === 'lab' ? 'new' : ''}">${x.source === 'lab' ? '● 新增深练' : '原有章节'}</span></div><h3><a href="practice.html?id=${esc(x.id)}">${esc(x.title)}</a></h3><p>${esc(x.question)}</p><div class="card-tags"><span>${esc(x.level)}</span><span>${esc(x.minutes)}</span>${x.tags.filter(t => !roles[t]).slice(0,2).map(t=>`<span>${esc(t)}</span>`).join('')}</div><div class="card-bottom"><a href="practice.html?id=${esc(x.id)}">开始练习 ↗</a><button type="button" data-complete="${esc(x.id)}" aria-label="${esc(x.id)} ${record(x.id).completed ? '取消完成' : '标记完成'}" aria-pressed="${record(x.id).completed}">${record(x.id).completed ? '✓ 已完成' : '○ 标记完成'}</button></div></article>`).join('');
      const next = new URLSearchParams();
      for (const id of filters) if ($(id).value && $(id).value !== 'all') next.set(id,$(id).value);
      try { history.replaceState(null,'',location.pathname + (next.size ? '?' + next : '') + location.hash); } catch (_) { /* file:// can restrict history */ }
      updateProgress();
    }
    /** 清空文字并把四个下拉框重置为 all，然后重新渲染；不删除练习记录。 */
    function clear() { filters.forEach(id => $(id).value = id === 'search' ? '' : 'all'); render(); }
    filters.forEach(id => $(id).addEventListener(id === 'search' ? 'input' : 'change',render));
    $('clear-filters').addEventListener('click',clear); $('empty-clear').addEventListener('click',clear);
    // 事件委托避免每次重建卡片重绑监听器；若完成状态过滤让卡片消失，焦点移到筛选框。
    $('exercise-grid').addEventListener('click',event => {
      const button = event.target.closest('[data-complete]');
      if (!button) return;
      const id = button.dataset.complete;
      state.exercises[id] = {...record(id),completed:!record(id).completed}; save(); render();
      const replacement = $('exercise-grid').querySelector(`[data-complete="${id}"]`);
      if (replacement) replacement.focus(); else $('status-filter').focus();
    });
    // 两步确认只重置本工作台 state；save 覆盖专用 key，不调用 localStorage.clear()。
    $('reset-progress').addEventListener('click',()=>{ $('reset-confirm').hidden = false; $('cancel-reset').focus(); });
    $('cancel-reset').addEventListener('click',()=>{ $('reset-confirm').hidden = true; $('reset-progress').focus(); });
    $('confirm-reset').addEventListener('click',()=>{ state = {version:1,exercises:{}}; save(); $('reset-confirm').hidden = true; render(); $('reset-progress').focus(); });
    // 诊断只按下拉选择给出 catalog 中现成建议，不自动运行代码或判定掌握程度。
    $('diagnosis-form').addEventListener('submit',event => {
      event.preventDefault(); const x = catalog.find(x => x.id === $('diagnosis-choice').value);
      $('diagnosis-result').innerHTML = `建议从 <a href="practice.html?id=${esc(x.id)}">${esc(x.id)} · ${esc(x.title)}</a> 开始。验收：${esc(x.evidence)}`;
    });
    document.addEventListener('keydown',event => {
      if (event.key === '/' && !event.ctrlKey && !event.metaKey && !event.altKey && !event.target.closest('input,textarea,select,[contenteditable]')) { event.preventDefault(); $('search').focus(); }
      if (event.key === 'Escape' && document.activeElement === $('search')) { $('search').value = ''; render(); }
    });
    render();
  }
  if ($('practice-content')) {
    // 题号来自查询串，必须能在本地 catalog 找到；无效链接不覆盖已有记录。
    const id = new URLSearchParams(location.search).get('id');
    const x = catalog.find(x => x.id === id);
    if (!x) {
      $('practice-content').innerHTML = '<h1>没有找到这道练习</h1><p>链接中的题号无效。<a href="index.html#library">返回完整题库</a>，不会覆盖已有记录。</p>';
      return;
    }
    document.title = `${x.id} ${x.title} · Coding Practice`;
    $('practice-id').textContent = x.id;
    $('practice-content').innerHTML = `<section><p class="overline">${esc(roles[x.roles[0]])} / ${esc(x.level)} / ${esc(x.minutes)}</p><h1>${esc(x.title)}</h1><p class="question">${esc(x.question)}</p><h2>先交付什么</h2><p>${esc(x.task)}</p><p class="muted">建议：5分钟澄清 → 25分钟独立实现 → 15分钟对拍 → 15分钟追问。首次练习可拆为两次。</p><div class="resource-links">${x.lab ? `<a href="${esc(x.lab)}">交互实验 ↗</a>` : ''}<a href="${esc(link(x.doc))}">中文推导与答案 ↗</a><a href="${esc(link(x.code))}">参考代码 ↗</a><a href="#review">评分与复盘 ↓</a></div><details><summary>准备看参考答案？先检查自己的证据</summary><p>${esc(x.evidence)}</p><p>先写下你自己的结论，再用参考实现和测试证伪，避免只靠“跑通参考答案”标记掌握。</p></details></section><section class="panel"><h2>本地运行</h2>${x.prerequisite ? `<p><strong>首次运行的前置步骤</strong>（本轮独立生成checkpoint，不覆盖已有用户输出；如目录已用请先换名并同步修改下方路径）：</p><pre><code>${esc(x.prerequisite)}</code></pre>` : ''}<p>从仓库根执行；Python ≥3.10，原有模型与后训练需 PyTorch ≥2.5,&lt;3。网页不执行 Python。<a href="${esc(link('GUIDE.md'))}">依赖与前置步骤</a>。</p><pre><code>${esc(x.command)}</code></pre><p class="muted">${esc(x.limitation)}</p></section><section class="panel"><h2>追问：改变一个条件</h2><p>${esc(x.followup)}</p><h3>怎样证明你做对了</h3><p>${esc(x.evidence)}</p></section>`;
    $('review').hidden = false;
    $('score-fields').innerHTML = dimensions.map((d,i)=>`<label>${esc(d)}<select id="score-${i}" aria-label="${esc(d)}评分"><option value="0">0 · 未给出</option><option value="1">1 · 能解释</option><option value="2">2 · 有证据</option></select></label>`).join('');
    const s = record(x.id);
    s.scores.forEach((n,i) => $('score-'+i).value = n);
    $('review-note').value = s.note; $('completed').checked = s.completed;
    /** 从五个 select 读取数字并返回长度 5 的数组，同时显示总分和证据建议。 */
    function score() {
      const scores = dimensions.map((_,i)=>Number($('score-'+i).value));
      const total = scores.reduce((a,b)=>a+b,0);
      $('score-result').textContent = `${total} / 10 分 · ${total >= 8 && scores.every(n=>n>0) ? '可换变体检验迁移' : total >= 5 ? '补最弱维度和缺失证据' : '回先修，先完成一个最小反例'}。没有可复现证据的2分应降为1分。`;
      return scores;
    }
    $('score-fields').addEventListener('change',score); score();
    // 表单不导航；复盘 note 用 value 保存为纯文本，恢复时也不放进 innerHTML。
    $('review-form').addEventListener('submit',event=>{
      event.preventDefault(); state.exercises[x.id] = {completed:$('completed').checked,note:$('review-note').value.slice(0,4000),scores:score()}; save();
      $('save-status').textContent = persistent ? ' 已保存在本机。' : ' 仅本次内存保存；存储不可用。';
    });
  }
  // 不自动合并另一标签页的状态；提醒刷新，避免无提示地覆盖本页正在编辑的复盘。
  window.addEventListener('storage',event=>{ if (event.key === key) storageStatus('另一标签页更新了记录，请刷新后再编辑，避免覆盖。'); });
})();
