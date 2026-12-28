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
