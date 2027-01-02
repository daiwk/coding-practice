/* 阅读器只复制 code.textContent：高亮 span 和 CSS 伪元素行号不进入剪贴板。
   依赖生成页已有 main；本脚本 defer 执行，事件触发时末尾 status 已建好。
   不运行代码；成功写系统剪贴板，失败则在页面插入只读原文文本框供手工复制。 */
'use strict';
// 给普通命令块分配 DOM ID 和按钮；完整源码区已由生成器提供，避免重复按钮。
document.querySelectorAll('pre code').forEach((code, i) => {
  if (code.id === 'source-code') return;
  if (!code.id) code.id = 'code-block-' + i;
  const button = document.createElement('button');
  button.type = 'button'; button.className = 'copy-block';
  button.textContent = '复制代码'; button.dataset.copy = code.id;
  code.parentElement.before(button);
});
// data-copy 存目标元素 ID，而非命令文本；异步点击处理不修改原始代码节点。
document.querySelectorAll('[data-copy]').forEach(button => {
  button.addEventListener('click', async () => {
    const code = document.getElementById(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(code.textContent);
      status.textContent = '已复制纯文本（不含行号或 HTML）';
    } catch (_) {
      // 页面选区可能把布局换行带入复制；textarea.value 保持原始 tab、空行和末尾 LF。
      // 先移除旧回退框，以免反复点击后读者误复制过期内容。
      document.querySelectorAll('.clipboard-fallback').forEach(e => e.remove());
      const field = document.createElement('textarea');
      field.className = 'clipboard-fallback'; field.readOnly = true; field.rows = 5;
      field.setAttribute('aria-label', '待复制的原始纯文本'); field.value = code.textContent;
      button.after(field); field.focus(); field.select();
      status.textContent = '剪贴板不可用，已在文本框选中原文，请按 Ctrl+C / ⌘C；也可下载原始文件';
    }
  });
});
const status = document.createElement('p');
// 共享礼貌播报区：辅助技术能获知成功/回退状态，不挪走正常复制时的键盘焦点。
status.setAttribute('role', 'status'); status.setAttribute('aria-live', 'polite');
document.querySelector('main').append(status);

// 普通链接保留浏览器原生的选择、长按、新标签页和无 JS 导航。
// 仅同标签页直接点击时记录来源行，让后退和显式返回都落回调用处。
document.querySelectorAll('a.source-ref').forEach(link => {
  link.addEventListener('click', event => {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (getSelection().toString()) return;
    const from = new URL(location.href);
    from.hash = 'L' + link.dataset.origin;
    // 键盘聚焦会受全站平滑滚动影响：若立即 Enter，浏览器可能记下行仍在屏外的
    // 中间位置。离页前同步显露来源，取消未完成的滚动，让原生后退恢复可读位置。
    // 代码内保留具体名称的横向位置；清单链接则回到它所指的真实来源行。
    const origin = link.closest('.source-line') ? link : document.getElementById(from.hash.slice(1));
    if (origin) origin.scrollIntoView({behavior:'instant', block:'nearest', inline:'nearest'});
    history.replaceState(history.state, '', from);
    try { sessionStorage.setItem('source-return', JSON.stringify({from:from.href, to:link.href})); } catch (_) { /* 禁用存储不影响原生链接。 */ }
  });
});
try {
  const saved = JSON.parse(sessionStorage.getItem('source-return') || 'null');
  if (saved && saved.to === location.href) {
    const from = new URL(saved.from);
    if (from.origin === location.origin && (from.pathname.endsWith('.html') || /\/topics\/[^/]+\/$/.test(from.pathname)) && /^#L\d+$/.test(from.hash)) {
      const back = document.createElement('a');
      back.className = 'source-return'; back.href = from.href;
      back.textContent = '← 返回来源 ' + decodeURIComponent(from.pathname.split('/').filter(Boolean).pop()) + ':' + from.hash.slice(1);
      document.querySelector('.breadcrumb').after(back);
    }
  }
} catch (_) { /* 损坏或不可用的会话存储不阻断阅读与复制。 */ }
