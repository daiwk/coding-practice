/* Run against the generated preview, never against a repository HTTP server.
   PLAYWRIGHT_MODULE=<private-tools>/node_modules/playwright node tests/site_browser.cjs
   By default requires real topic records. ALLOW_EMPTY_TOPICS=1 is only for a
   shared-layer branch before catalogs arrive, and reports the coverage gap. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const base = process.env.SITE_URL || 'http://127.0.0.1:8000/coding-practice/';
let checks = 0;
function ok(value,message) { assert.ok(value,message); checks++; }
async function text(page,id) { return page.locator('#'+id).innerText(); }
async function fits(page) { ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1),'no horizontal page overflow: '+page.url()); }

(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_EXECUTABLE || undefined,args:['--no-sandbox']});
 const errors=[],badResources=[];
 try {
  const api=await browser.newContext();
  const map=await (await api.request.get(base+'topic-map.json')).json();
  await api.close();
  const records=map.topics;
  ok(records.length>0 || process.env.ALLOW_EMPTY_TOPICS==='1','topic coverage required; use ALLOW_EMPTY_TOPICS=1 only before integration');
  for (const viewport of [{width:1440,height:1000},{width:390,height:844}]) {
   const context=await browser.newContext({viewport,permissions:['clipboard-read','clipboard-write']});
   const page=await context.newPage();
   page.on('pageerror',e=>errors.push(e.message));
   page.on('response',r=>{if(r.status()>=400 && !r.url().endsWith('/favicon.ico'))badResources.push([r.status(),r.url()]);});
   await page.goto(base);
   await page.keyboard.press('Tab');ok(await page.locator('.skip').evaluate(e=>e===document.activeElement),'first keyboard target is skip link');
   ok(await page.locator('[data-topic]').count()===records.length,'all catalog records statically present');
   ok(!(await page.locator('h1').innerText()).includes('面试'),'home starts with code discovery');
   await fits(page);
   await page.keyboard.press('/');ok(await page.locator('#topic-search').evaluate(e=>e===document.activeElement),'search shortcut');
   if (records.length) {
    const sample=records[0];
    await page.fill('#topic-search',sample.id);ok(await page.locator('[data-topic]:visible').count()>=1,'id searchable');
    await page.keyboard.press('Escape');ok(await page.locator('[data-topic]:visible').count()===records.length,'escape clears search');
    const words=sample.title.split(/\s+/).filter(Boolean).slice(0,2).join(' ');
    await page.fill('#topic-search',words);ok(await page.locator(`[data-topic="${sample.id}"]`).isVisible(),'multiword title AND search');
    await page.fill('#topic-search','');await page.selectOption('#group-filter',sample.group);await page.selectOption('#kind-filter',sample.kind);
    const expected=records.filter(r=>r.group===sample.group && r.kind===sample.kind).length;
    ok(await page.locator('[data-topic]:visible').count()===expected,'group and kind intersection');
    await page.reload();ok(await page.locator('[data-topic]:visible').count()===expected,'query filters survive reload');
   }
   await page.fill('#topic-search','不会匹配的字符串<img>');ok(await page.locator('#directory-empty').isVisible(),'honest empty state');
   ok(await page.locator('#directory-status img').count()===0,'search cannot inject HTML');
   await page.click('#clear-directory');ok(await page.locator('[data-topic]:visible').count()===records.length,'clear recovers all records');
   if(process.env.SCREENSHOT_DIR){fs.mkdirSync(process.env.SCREENSHOT_DIR,{recursive:true});await page.screenshot({path:path.join(process.env.SCREENSHOT_DIR,`directory-${viewport.width}.png`),fullPage:true});}
   // Verify every topic, including exact origin and line anchor, not a fixed fake count.
   for (const row of records) {
    await page.goto(base+row.topic);
    ok((await page.locator('h1').innerText())===row.title,'original title: '+row.id);
    ok(await page.locator(`a[href="${row.source_url}"]`).count()>0,'accurate source backlink: '+row.id);
    if(row.kind==='reading') {
     ok(await page.locator('#source-code').count()===0,'reading is not advertised as runnable');
     continue;
    }
    ok((await page.locator('#run-example').innerText()).includes(row.expect),'specific expected result: '+row.id);
    ok(await page.locator('#L'+row.line_start).count()===1,'real focus line: '+row.id);
    const original=await (await page.request.get(base+row.file)).text();
    ok(await page.locator('#source-code').textContent()===original,'exact highlighted source: '+row.id);
    await page.click('[data-copy="source-code"]');
    ok(await page.evaluate(()=>navigator.clipboard.readText())===original,'source clipboard: '+row.id);
    const block=page.locator('#run-example pre code').first();
    const command=await block.textContent();
    await page.click('[data-copy="'+await block.getAttribute('id')+'"]');
    ok(await page.evaluate(()=>navigator.clipboard.readText())===command,'short command clipboard: '+row.id);
    await page.locator('a[href="#L'+row.line_start+'"]').click();
    ok(await page.locator('#L'+row.line_start).evaluate(e=>e.matches(':target')),'focus deep link: '+row.id);
    await fits(page);
   }
   // Old URL and complete legacy review functionality remain, without a second homepage course.
   await page.goto(base+'interview/index.html');ok(await page.locator('#topic-search').count()===1,'old home URL is same directory');
   await page.locator('#legacy summary').click();ok(await page.locator('#legacy a[href*="practice.html?id=F1"]').isVisible(),'old exercise discoverable');
   await page.goto(base+'interview/practice.html?id=F1');ok((await page.locator('h1').innerText()).includes('GQA'),'old exercise URL');
   await page.evaluate(()=>localStorage.setItem('another-app','keep'));
   await page.selectOption('#score-0','2');await page.selectOption('#score-1','1');
   await page.fill('#review-note','C=3,T=2 <img src=x onerror=alert(1)>');await page.check('#completed');
   await page.locator('#review-form button').click();ok((await text(page,'save-status')).includes('已保存'),'legacy review saved');
   await page.reload();ok((await page.inputValue('#review-note')).includes('<img'),'notes restored as text');
   ok(await page.locator('#review img').count()===0,'legacy note HTML injection blocked');
   ok((await text(page,'score-result')).startsWith('3 / 10'),'legacy scores persist');
   ok(await page.locator('#completed').isChecked(),'legacy completion persists');
   ok(await page.evaluate(()=>localStorage.getItem('another-app'))==='keep','unrelated storage untouched');
   await page.goto(base+'interview/practice.html?id=not-real');ok((await page.locator('h1').innerText()).includes('没有找到'),'invalid legacy ID graceful');
   // Preserve real interactive numerical/state-machine regressions across all old routes.
   await page.goto(base+'interview/foundations/index.html');await page.check('#wrong-offset');ok(/错误|泄漏|偏移/.test(await text(page,'mask-result')),'cache negative control');await page.check('#empty-row');ok((await text(page,'softmax-result')).includes('0'),'masked row feedback');await fits(page);
   await page.goto(base+'interview/post-training/index.html');const before=await text(page,'dpo-output');await page.fill('#chosen','-12');ok(await text(page,'dpo-output')!==before,'DPO recomputes');await page.click('#tie');ok((await text(page,'grpo-output')).includes('0'),'GRPO tied rewards');await fits(page);
   await page.goto(base+'interview/agents/index.html');const event=await text(page,'event');await page.click('#next');ok(await text(page,'event')!==event,'Agent step replay');await page.selectOption('#variant','no-isolation');ok(/6\/7|85.7/.test(await text(page,'metrics')),'Agent safety metric');await fits(page);
   await page.goto(base+'interview/systems/training/index.html');await page.fill('#m','1');ok((await text(page,'train-dp')).includes('7.875'),'training communication frequency');await page.click('#train-reset');ok((await text(page,'train-dp')).includes('63.000'),'training reset');await fits(page);
   await page.goto(base+'interview/systems/inference/index.html');const output=await text(page,'attention-out');await page.selectOption('#page-size','1');ok(await text(page,'attention-out')===output,'page-size invariant');await page.selectOption('#position','1');ok((await text(page,'attention-out')).includes('3.000000'),'causal position');await page.check('#release-b');await fits(page);
   await page.goto(base+'interview/foundations/ATTENTION.md.html');ok(await page.locator('h1').count()>0,'Markdown reader');await fits(page);
   ok((await page.request.get(base+'coding-practice-portable.zip')).status()===404,'archive not published');
   await context.close();
  }
  const nojs=await browser.newContext({javaScriptEnabled:false});const np=await nojs.newPage();await np.goto(base);
  ok(await np.locator('[data-topic]').count()===records.length,'no-JS complete static directory');
  await np.locator('#legacy summary').click();ok(await np.locator('#legacy a[href*="practice.html?id=F1"]').isVisible(),'no-JS old experiment links');
  const runnable=records.find(r=>r.kind!=='reading');
  if(runnable){await np.goto(base+runnable.topic);ok(await np.locator('#source-code .source-line').count()>0,'no-JS highlighted topic source');ok(await np.locator('#run-example').isVisible(),'no-JS command and result');}
  await nojs.close();
  // The new directory has no storage dependency; denied and corrupt storage remain harmless.
  for(const mode of ['denied','corrupt']){
   const context=await browser.newContext();await context.addInitScript(mode=>{if(mode==='denied')Object.defineProperty(window,'localStorage',{get(){throw Error('denied');}});else localStorage.setItem('coding-practice:learning:v1','{bad json');},mode);
   const page=await context.newPage();page.on('pageerror',e=>errors.push(e.message));await page.goto(base);ok(await page.locator('#topic-search').isVisible(),'directory independent of '+mode+' storage');
   await page.goto(base+'interview/practice.html?id=F1');ok(await page.locator('#review-note').isVisible(),'legacy review handles '+mode+' storage');await context.close();
  }
  for(const width of [320,768,1024]){
   const context=await browser.newContext({viewport:{width,height:900}});const page=await context.newPage();
   for(const route of ['',...(runnable?[runnable.topic]:[]),'interview/practice.html?id=P4','interview/foundations/index.html','interview/post-training/index.html','interview/agents/index.html','interview/systems/inference/index.html','interview/GUIDE.md.html']){await page.goto(base+route);await fits(page);}
   await context.close();
  }
  ok(errors.length===0,'no browser errors: '+errors.join(';'));
  ok(badResources.length===0,'no missing resources: '+JSON.stringify(badResources));
  console.log(`PASS ${checks} Chromium assertions: ${records.length} catalog topics, desktop/mobile/search/copy/no-JS, legacy review and all route labs${records.length?'':' (topic coverage pending integration)'}`);
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
