/* Only copy textContent: syntax markup and CSS line numbers never enter code. */
'use strict';
document.querySelectorAll('pre code').forEach((code, i) => {
  if (code.id === 'source-code') return;
  if (!code.id) code.id = 'code-block-' + i;
  const button = document.createElement('button');
  button.type = 'button'; button.className = 'copy-block';
  button.textContent = '复制代码'; button.dataset.copy = code.id;
  code.parentElement.before(button);
});
document.querySelectorAll('[data-copy]').forEach(button => {
  button.addEventListener('click', async () => {
    const code = document.getElementById(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(code.textContent);
      status.textContent = '已复制纯文本（不含行号或 HTML）';
    } catch (_) {
      const range = document.createRange(); range.selectNodeContents(code);
      const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
      status.textContent = '剪贴板不可用，已选中代码，请按 Ctrl+C / ⌘C；也可下载原始文件';
    }
  });
});
const status = document.createElement('p');
status.setAttribute('role', 'status'); status.setAttribute('aria-live', 'polite');
document.querySelector('main').append(status);
