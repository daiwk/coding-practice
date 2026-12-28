/* 只增强静态目录：行与链接已由构建器生成，无 JS 时仍可阅读。
   闭包持有搜索框/分类/类型控件和 section 节点；只切换 hidden，不请求网络、
   不运行 Python，不使用 localStorage。data-search 是构建时拼好的可搜索字符串。 */
'use strict';
(() => {
  const search = document.getElementById('topic-search');
  if (!search) return;
  const group = document.getElementById('group-filter');
  const kind = document.getElementById('kind-filter');
  const status = document.getElementById('directory-status');
  const sections = [...document.querySelectorAll('.topic-group')];
  const rows = [...document.querySelectorAll('[data-topic]')];
  /** 从当前 URL 的 q/group/kind 恢复控件值；缺省为空，未知 select 值也落为空。 */
  function restore() {
    const params = new URLSearchParams(location.search);
    search.value = params.get('q') || '';
    group.value = params.get('group') || '';
    kind.value = params.get('kind') || '';
  }
  /**
   * 读取控件并更新行、分类、计数及空状态；返回 undefined。
   * 多个空白分隔词必须全部命中，且与分类/入口类型取交集。
   * updateURL=false 用于初次恢复和后退，避免把恢复过程再次写回历史状态。
   */
  function filter(updateURL = true) {
    const terms = search.value.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
    let visible = 0;
    sections.forEach(section => {
      const inGroup = !group.value || section.dataset.group === group.value;
      const items = [...section.querySelectorAll('[data-topic]')];
      items.forEach(row => {
        row.hidden = !inGroup || (kind.value && row.dataset.kind !== kind.value) ||
          !terms.every(term => row.dataset.search.toLocaleLowerCase().includes(term));
        if (!row.hidden) visible++;
      });
      // 未接入分类没有行：无筛选时保留诚实的缺失说明，筛选时不把它算成命中。
      section.hidden = !inGroup || (items.length ? items.every(row => row.hidden) : Boolean(terms.length || kind.value));
    });
    status.hidden = false;
    status.textContent = visible ? `找到 ${visible} 条知识点记录；共用实现会标注在入口类型中。` : '没有匹配的知识点记录。';
    document.getElementById('directory-empty').hidden = Boolean(visible);
    if (updateURL) {
      const params = new URLSearchParams();
      if (search.value) params.set('q', search.value);
      if (group.value) params.set('group', group.value);
      if (kind.value) params.set('kind', kind.value);
      const query = params.toString();
      history.replaceState(null, '', location.pathname + (query ? '?' + query : '') + location.hash);
    }
  }
  // 阻止表单刷新；文字实时筛选，select 变化筛选，清空后把键盘焦点还给搜索框。
  search.form.addEventListener('submit', event => event.preventDefault());
  search.addEventListener('input', () => filter());
  [group, kind].forEach(input => input.addEventListener('change', () => filter()));
  document.getElementById('clear-directory').addEventListener('click', () => {
    search.value = group.value = kind.value = ''; filter(); search.focus();
  });
  // 侧栏锚点同时切换分类，否则旧筛选可能把跳转目标隐藏；保留文字与类型筛选。
  document.querySelectorAll('.directory-sidebar a[href^="#"]').forEach(link => {
    link.addEventListener('click', () => {
      const key = link.hash.slice(1);
      if (key === 'library' || sections.some(section => section.dataset.group === key)) {
        group.value = key === 'library' ? '' : key;
        filter();
      }
    });
  });
  // 编辑控件内的斜杠不能抢焦点；Escape 只清当前搜索，不清分类和入口类型。
  document.addEventListener('keydown', event => {
    const editing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName) || document.activeElement.isContentEditable;
    if (event.key === '/' && !editing) { event.preventDefault(); search.focus(); }
    if (event.key === 'Escape' && document.activeElement === search) { search.value = ''; filter(); }
  });
  // 浏览器后退/前进以 URL 为准，而非继续使用控件中残留的筛选条件。
  window.addEventListener('popstate', () => { restore(); filter(false); });
  restore(); filter(false);
})();
