/* Run against the allowlisted preview, not the repository server.
   npm install --prefix <private-tools> playwright@1.56.1
   PLAYWRIGHT_MODULE=<private-tools>/node_modules/playwright node tests/site_browser.cjs
   Install Chromium with Playwright outside the repository first. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const base = process.env.SITE_URL || 'http://127.0.0.1:8000/coding-practice/';
const shots = process.env.SCREENSHOT_DIR;
let checks = 0;
function ok(value,message) { assert.ok(value,message); checks++; }
async function text(page,id) { return page.locator('#'+id).innerText(); }
async function noOverflow(page) { ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1),`horizontal overflow: ${page.url()}`); }

(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_EXECUTABLE || undefined,args:['--no-sandbox']});
 const errors=[],badResources=[];
 try {
  for (const viewport of [{width:1440,height:1000},{width:390,height:844}]) {
   const context=await browser.newContext({viewport});
   const page=await context.newPage();
   page.on('pageerror',e=>errors.push(e.message));
   page.on('response',r=>{ if(r.status()>=400 && !r.url().endsWith('/favicon.ico')) badResources.push([r.status(),r.url()]); });
   await page.goto(base); await page.waitForURL('**/interview/index.html');
   await page.locator('.exercise-card').first().waitFor();
   await page.keyboard.press('Tab');ok(await page.locator('.skip').evaluate(e=>e===document.activeElement),'first keyboard target is skip link');
   ok(await page.locator('.exercise-card').count()===32,'all 32 exercises'); await noOverflow(page);
   if(shots){fs.mkdirSync(shots,{recursive:true});await page.screenshot({path:path.join(shots,`home-${viewport.width}.png`),fullPage:true});await page.screenshot({path:path.join(shots,`home-fold-${viewport.width}.png`)});}
   // Keyboard shortcut, multi-keyword search, deep-link filters and empty states.
   await page.keyboard.press('/'); ok(await page.locator('#search').evaluate(e=>e===document.activeElement),'search keyboard shortcut');
   await page.locator('#search').fill('DPO 四'); ok(await page.locator('.exercise-card').count()>0,'real token search');
   ok((await text(page,'exercise-grid')).includes('SFT 标签与 DPO'),'DPO result');
   await page.keyboard.press('Escape'); ok(await page.locator('.exercise-card').count()===32,'escape clears search');
   await page.selectOption('#role-filter','systems'); await page.selectOption('#source-filter','lab');
   ok(await page.locator('.exercise-card').count()===3,'systems includes shared F1 plus S3/S4');
   await page.reload(); ok(await page.locator('.exercise-card').count()===3,'filter URL reload');
   await page.selectOption('#level-filter','中阶');ok(await page.locator('.exercise-card').count()===1,'stacked level filter');
   await page.locator('#search').fill('不会匹配的字符串');ok(await page.locator('#empty-state').isVisible(),'empty state');
   await page.click('#empty-clear');ok(await page.locator('.exercise-card').count()===32,'recover from empty');
   await page.evaluate(()=>localStorage.setItem('another-app','keep'));
   await page.locator('[data-complete="F1"]').click();ok((await text(page,'progress-label')).startsWith('1 / 32'),'completion changes progress');
   ok(await page.locator('[data-complete="F1"]').evaluate(e=>e===document.activeElement),'focus retained after rerender');
   await page.reload();ok(await page.locator('[data-complete="F1"]').getAttribute('aria-pressed')==='true','completion persisted');
   await page.selectOption('#status-filter','done');ok(await page.locator('.exercise-card').count()===1,'completed filter');
   await page.click('#clear-filters');
   await page.selectOption('#diagnosis-choice','A8');await page.locator('#diagnosis-form button').click();ok((await text(page,'diagnosis-result')).includes('A8'),'diagnosis gives actionable task');
   await page.goto(base+'interview/practice.html?id=F1');
   ok((await page.locator('h1').innerText()).includes('GQA'),'practice title');
   ok((await page.locator('.resource-links').innerText()).includes('参考代码'),'code/derivation route');
   await page.selectOption('#score-0','2');await page.selectOption('#score-1','1');
   await page.fill('#review-note','最小反例 C=3,T=2。<img src=x onerror=alert(1)>');await page.check('#completed');
   await page.locator('#review-form button').click();ok((await text(page,'save-status')).includes('已保存'),'review saved');
   await page.reload();ok((await page.inputValue('#review-note')).includes('<img'),'notes restored as plain text');
   ok(await page.locator('#review img').count()===0,'no note HTML injection');ok((await text(page,'score-result')).startsWith('3 / 10'),'scores persist');
   if(shots)await page.screenshot({path:path.join(shots,`practice-${viewport.width}.png`),fullPage:true});
   await noOverflow(page);
   await page.goto(base+'interview/index.html');await page.click('#reset-progress');await page.click('#cancel-reset');
   ok((await text(page,'progress-label')).startsWith('1 / 32'),'reset cancel');
   await page.click('#reset-progress');await page.click('#confirm-reset');ok((await text(page,'progress-label')).startsWith('0 / 32'),'reset clears progress');
   ok(await page.evaluate(()=>localStorage.getItem('another-app'))==='keep','reset preserves unrelated storage');
   await page.goto(base+'interview/practice.html?id=F1');ok(await page.inputValue('#review-note')==='','reset clears notes');ok((await text(page,'score-result')).startsWith('0 / 10'),'reset clears scores');
   await page.goto(base+'interview/practice.html?id=not-real');ok((await page.locator('h1').innerText()).includes('没有找到'),'invalid ID graceful');

   // Browser DOM wiring for all four routes, not just isolated pure functions.
   await page.goto(base+'interview/foundations/index.html');await page.check('#wrong-offset');ok((await text(page,'mask-result')).includes('错误') || (await text(page,'mask-result')).includes('泄漏') || (await text(page,'mask-result')).includes('偏移'),'cache negative control');await noOverflow(page);
   await page.check('#empty-row');ok((await text(page,'softmax-result')).includes('0'),'masked row feedback');
   await page.goto(base+'interview/post-training/index.html');const before=await text(page,'dpo-output');await page.fill('#chosen','-12');ok(await text(page,'dpo-output')!==before,'DPO input recomputes');await page.click('#tie');ok((await text(page,'grpo-output')).includes('0'),'GRPO tied rewards');await noOverflow(page);
   await page.goto(base+'interview/agents/index.html');const event=await text(page,'event');await page.click('#next');ok(await text(page,'event')!==event,'Agent step replay');await page.selectOption('#variant','no-isolation');ok((await text(page,'metrics')).includes('6/7') || (await text(page,'metrics')).includes('85.7'),'Agent safety metric');await noOverflow(page);
   await page.goto(base+'interview/systems/training/index.html');await page.fill('#m','1');ok((await text(page,'train-dp')).includes('7.875'),'training communication frequency');await page.click('#train-reset');ok((await text(page,'train-dp')).includes('63.000'),'training reset');await noOverflow(page);
   await page.goto(base+'interview/systems/inference/index.html');const attention=await text(page,'attention-out');await page.selectOption('#page-size','1');ok(await text(page,'attention-out')===attention,'page-size invariant');await page.selectOption('#position','1');ok((await text(page,'attention-out')).includes('3.000000'),'causal position recomputes');await page.check('#release-b');await noOverflow(page);
   // Built Markdown and code readers, and raw downloads are actually served.
   await page.goto(base+'interview/foundations/ATTENTION.md.html');ok(await page.locator('h1').count()>0,'Markdown rendered');await noOverflow(page);
    await page.goto(base+'interview/foundations/attention_lab.py.html');ok((await page.locator('#source-code').innerText()).includes('import torch'),'code viewer');await noOverflow(page);
   ok((await page.request.get(base+'coding-practice-portable.zip')).status()===404,'archive not published');
   await context.close();
  }
  const denied=await browser.newContext();await denied.addInitScript(()=>{Object.defineProperty(window,'localStorage',{get(){throw Error('denied');}});});
  const dp=await denied.newPage();await dp.goto(base+'interview/index.html');ok((await text(dp,'storage-status')).includes('不可用'),'storage denied notice');await dp.click('[data-complete="F1"]');ok((await text(dp,'progress-label')).startsWith('1 / 32'),'memory-only still usable');await denied.close();
  const corrupt=await browser.newContext();await corrupt.addInitScript(()=>localStorage.setItem('coding-practice:learning:v1','{bad json'));const cp=await corrupt.newPage();await cp.goto(base+'interview/index.html');ok(await cp.locator('.exercise-card').count()===32,'corrupt storage graceful');await corrupt.close();
  const nojs=await browser.newContext({javaScriptEnabled:false});const np=await nojs.newPage();await np.goto(base+'interview/index.html');ok(await np.locator('noscript a').count()===5,'no-JS static routes');await nojs.close();
  for(const width of [320,768,1024]) {
   const context=await browser.newContext({viewport:{width,height:900}});const p=await context.newPage();p.on('pageerror',e=>errors.push(e.message));
   for(const route of ['index.html','practice.html?id=P4','foundations/index.html','post-training/index.html','agents/index.html','systems/index.html','systems/training/index.html','systems/inference/index.html','GAPS.md.html','PLAN.md.html']) {
    await p.goto(base+'interview/'+route);await noOverflow(p);
   }
   await context.close();
  }
  const offline=await browser.newContext();const op=await offline.newPage();op.on('pageerror',e=>errors.push(e.message));await op.goto('file://'+path.resolve(__dirname,'../interview/index.html'));ok(await op.locator('.exercise-card').count()===32,'source file offline catalog');await op.fill('#search','DPO');ok(await op.locator('.exercise-card').count()>0 && await op.locator('.exercise-card').count()<32,'offline search works');await offline.close();
  ok(errors.length===0,'no page errors: '+errors.join(';'));ok(badResources.length===0,'no missing resources: '+JSON.stringify(badResources));
  console.log(`PASS ${checks} Chromium assertions across desktop 1440×1000 and phone 390×844, persistence/reset, keyboard, four route labs, readers, storage fallbacks, 320/768/1024 layout sweeps and file:// offline search`);
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
