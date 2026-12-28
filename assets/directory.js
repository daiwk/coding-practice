/* Progressive enhancement only: all links and rows exist without JavaScript. */
'use strict';
(() => {
  const search = document.getElementById('topic-search');
  if (!search) return;
  const group = document.getElementById('group-filter');
  const kind = document.getElementById('kind-filter');
  const status = document.getElementById('directory-status');
  const sections = [...document.querySelectorAll('.topic-group')];
  const rows = [...document.querySelectorAll('[data-topic]')];
  function restore() {
    const params = new URLSearchParams(location.search);
    search.value = params.get('q') || '';
    group.value = params.get('group') || '';
    kind.value = params.get('kind') || '';
  }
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
  search.form.addEventListener('submit', event => event.preventDefault());
  search.addEventListener('input', () => filter());
  [group, kind].forEach(input => input.addEventListener('change', () => filter()));
  document.getElementById('clear-directory').addEventListener('click', () => {
    search.value = group.value = kind.value = ''; filter(); search.focus();
  });
  document.querySelectorAll('.directory-sidebar a[href^="#"]').forEach(link => {
    link.addEventListener('click', () => {
      const key = link.hash.slice(1);
      if (key === 'library' || sections.some(section => section.dataset.group === key)) {
        group.value = key === 'library' ? '' : key;
        filter();
      }
    });
  });
  document.addEventListener('keydown', event => {
    const editing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName) || document.activeElement.isContentEditable;
    if (event.key === '/' && !editing) { event.preventDefault(); search.focus(); }
    if (event.key === 'Escape' && document.activeElement === search) { search.value = ''; filter(); }
  });
  window.addEventListener('popstate', () => { restore(); filter(false); });
  restore(); filter(false);
})();
