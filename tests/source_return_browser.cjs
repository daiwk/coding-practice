'use strict';
/* 平滑滚动进行中立即激活定义链接，再后退：只用真实导航/键盘/触摸制造前置条件。
   不调用 scrollIntoView/scrollTo，不更改 CSS、历史恢复策略或等待时限来挪动返回位置。
   SCREENSHOT_DIR 可保存几何、失败截图与 trace；默认矩阵是 CI 门禁，诊断可指定单例。 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const base = process.env.SITE_URL || 'http://127.0.0.1:8000/coding-practice/';
const evidence = process.env.SCREENSHOT_DIR;
const widths = [1440, 390, 320];
const files = ['topics/norm-residual/', 'examples/foundations/structures.py.html'];
const modes = [
  {input:'enter', back:'native'}, {input:'tab-enter', back:'native'},
  {input:'pointer', back:'native'}, {input:'enter', back:'explicit'},
  {input:'pointer', back:'explicit'}, {input:'enter', back:'native', collapsed:true},
];
const matrix = JSON.parse(process.env.SOURCE_RETURN_CASES || 'null') ||
  widths.flatMap(width => files.flatMap(file => modes.map(mode => ({width, file, ...mode}))));
let checks = 0;
const results = [];
function ok(condition, label) {assert.ok(condition, label); checks++;}
/** 读取真实链接与 pre/视口的交集；不只看行号 span 的 top，也防止内部容器裁剪。 */
function geometry() {
  const link = document.querySelector('#L20 a.source-ref');
  const pre = link.closest('pre');
  const box = element => {const r=element.getBoundingClientRect();return {top:r.top,bottom:r.bottom,left:r.left,right:r.right};};
  const r=box(link), p=box(pre);
  const viewport = window.visualViewport;
  const top=viewport ? viewport.offsetTop : 0;
  const bottom=top+(viewport ? viewport.height : innerHeight);
  return {url:location.href, scrollY, active:document.activeElement?.textContent?.slice(0,80),
    link:r, pre:p, preScroll:{top:pre.scrollTop,left:pre.scrollLeft},
    viewport:{top,bottom,width:innerWidth}, target:document.getElementById('L20').matches(':target'),
    relatedOpen:document.querySelector('.related-implementations').open,
    fullyVisible:r.top>=Math.max(top,p.top) && r.bottom<=Math.min(bottom,p.bottom) &&
      r.left>=Math.max(0,p.left) && r.right<=Math.min(innerWidth,p.right)};
}
(async () => {
  const env = {...process.env};
  for (const key of ['DISPLAY','WAYLAND_DISPLAY','XAUTHORITY','DBUS_SESSION_BUS_ADDRESS']) delete env[key];
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_EXECUTABLE || undefined,
    env, args:['--no-sandbox','--ozone-platform=headless']});
  try {
    for (const [index, test] of matrix.entries()) {
      const id = `${index}-${test.width}-${test.file.startsWith('topics/')?'topic':'source'}-${test.input}-${test.back}${test.collapsed?'-collapsed':''}`;
      const result = {id, test}; results.push(result);
      const context = await browser.newContext({viewport:{width:test.width,height:1000},hasTouch:test.width<500,
        permissions:['clipboard-read','clipboard-write']});
      if (evidence) {fs.mkdirSync(evidence,{recursive:true});await context.tracing.start({screenshots:true,snapshots:true});}
      const page = await context.newPage();
      try {
        const source = base+test.file;
        await page.goto(source+'#L9');
        if(test.collapsed) {
          await page.locator('.related-implementations summary').click();
          await page.locator('.code-tools a[href="#L1"]').click();
          await page.goto(source+'#L9');
        }
        // 只等 L9 真正可见；L20 仍可能在屏外，快速 Tab/Enter 不应留下半途滚动快照。
        await page.waitForFunction(() => {
          const r=document.querySelector('#L9 a.source-ref').getBoundingClientRect();
          return r.top>=0 && r.bottom<=innerHeight;
        }, null, {timeout:10000});
        result.before = await page.evaluate(geometry);
        ok(result.before.relatedOpen===!test.collapsed,id+' source folding precondition');
        const use = page.locator('#L20 a.source-ref').filter({hasText:'RMSNorm'});
        const destination = base+'llm_lab/model.py.html#L46';
        if(test.input==='pointer') {
          await Promise.all([page.waitForURL(destination),test.width<500?use.tap():use.click()]);
        } else {
          if(test.input==='tab-enter') {
            await page.locator('#L9 a.source-ref').focus();
            await page.keyboard.press('Tab');
            ok(await use.evaluate(e=>e===document.activeElement),id+' Tab focuses actual RMSNorm use');
          } else await use.focus();
          await Promise.all([page.waitForURL(destination),page.keyboard.press('Enter')]);
        }
        ok(page.url()===destination,id+' actual definition URL');
        ok(await page.locator('#L46').evaluate(e=>e.matches(':target')),id+' definition highlighted');
        if(test.back==='explicit') {
          await Promise.all([page.waitForURL(source+'#L20'),page.locator('.source-return').click()]);
        } else await page.goBack();
        ok(page.url()===source+'#L20',id+' returns to exact usage hash');
        // 与原验收相同的 10 秒上限，并收紧为具体名称在真实裁剪区域中完整可读。
        await page.waitForFunction(() => {
          const link=document.querySelector('#L20 a.source-ref'), pre=link.closest('pre');
          const r=link.getBoundingClientRect(),p=pre.getBoundingClientRect(),v=visualViewport;
          const top=v?v.offsetTop:0,bottom=top+(v?v.height:innerHeight);
          return r.top>=Math.max(top,p.top) && r.bottom<=Math.min(bottom,p.bottom) &&
            r.left>=Math.max(0,p.left) && r.right<=Math.min(innerWidth,p.right);
        }, null, {timeout:10000});
        result.after = await page.evaluate(geometry);
        ok(result.after.fullyVisible && result.after.target,id+' actual source link fully visible and highlighted');
        // 浏览器不使用 BFCache 时原生 details 可能重新展开；记录它，但无论布局
        // 是否恢复，都必须让来源名称完整可见，不把折叠持久化当作阅读器的新契约。
        const original=await (await page.request.get(base+'examples/foundations/structures.py')).text();
        ok(await page.locator('#source-code').textContent()===original,id+' exact original source');
        await page.locator('[data-copy="source-code"]').click();
        await page.waitForFunction(()=>[...document.querySelectorAll('[role=status]')].some(e=>e.textContent.includes('已复制纯文本')));
        ok(await page.evaluate(()=>navigator.clipboard.readText())===original,id+' isolated exact clipboard');
        result.passed=true;
        console.log('PASS '+id);
      } catch(error) {
        result.error=String(error.stack||error);
        result.after=await page.evaluate(geometry).catch(()=>null);
        if(evidence)await page.screenshot({path:path.join(evidence,id+'-failure.png')});
        throw error;
      } finally {
        if(evidence){await context.tracing.stop({path:path.join(evidence,id+'.zip')});fs.writeFileSync(path.join(evidence,'source-return-results.json'),JSON.stringify(results,null,2));}
        await context.close();
      }
    }
    console.log(`PASS ${checks} source-return assertions in ${matrix.length} cases: 320/390/1440, topic/source, keyboard/touch, native/explicit back, folding and exact copy`);
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
