/* Two isolated previews only: never fetch the unreviewed public new paths. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const base = process.env.PAIR_URL || 'http://127.0.0.1:8001';
let checks = 0;
const ok = (condition, message) => { assert.ok(condition, message); checks++; };
(async () => {
 const browser = await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_EXECUTABLE || undefined, args:['--no-sandbox']});
 const errors = [];
 try {
  for (const viewport of [{width:1440,height:1000},{width:390,height:844}]) {
   const context = await browser.newContext({viewport,permissions:['clipboard-read','clipboard-write']});
   // These tests must not quietly follow a link to the old deployed site.
   await context.route('https://daiwk.github.io/**', route => {errors.push('public request: '+route.request().url());route.abort();});
   const page = await context.newPage();
   page.on('pageerror', error => errors.push(error.message));
   const response = await page.request.get(base+'/coding-practice/topic-map.json');
   const map = await response.json();
   for (const id of ['causal-attention','dpo','agent-retries','serving-paged-attention','transformer-attention','dpo-offline-preference']) {
    const row = map.topics.find(r=>r.id===id);
    const source = '/collections/learning/llm-interview/'+row.source;
    await page.goto(base+source);
    const link = page.locator('.code-counterpart a');
    await link.waitFor();
    ok(await link.getAttribute('href')==='/coding-practice/topics/'+id+'/',id+' exact article counterpart');
    await link.click();
    await page.waitForURL(base+'/coding-practice/topics/'+id+'/');
    const command = page.locator('#run-example pre code').first();
    const text = await command.textContent();
    await page.click('[data-copy="'+await command.getAttribute('id')+'"]');
    ok(await page.evaluate(()=>navigator.clipboard.readText())===text,id+' copy runnable command');
    ok((await page.locator('#run-example').innerText()).includes(row.expect),id+' exact expected results');
    await page.locator('#implementation > p > a').first().click();
    await page.waitForURL('**/'+row.file+'.html#L'+row.line_start);
    ok(await page.locator('#L'+row.line_start).evaluate(node=>node.matches(':target')),id+' source focus is target');
    ok((await page.locator('#source-code').textContent()).includes('def '+row.focus.split('.').pop()+'(') || row.focus.includes('.'),id+' real source');
    await page.goBack();
    await page.locator('.topic-meta a').first().click();
    await page.waitForURL(base+source);
    ok(await page.locator('h1').innerText()===row.title,id+' return to original');
    ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),id+' original fits viewport');
    if (process.env.SCREENSHOT_DIR && ['causal-attention','agent-retries'].includes(id)) {
     fs.mkdirSync(process.env.SCREENSHOT_DIR,{recursive:true});
     await page.screenshot({path:process.env.SCREENSHOT_DIR+'/pair-'+id+'-'+viewport.width+'.png'});
    }
   }
   for (const id of map.topics.filter(r=>r.kind==='reading').map(r=>r.id)) {
    const row=map.topics.find(r=>r.id===id);
    await page.goto(base+'/collections/learning/llm-interview/'+row.source);
    await page.waitForLoadState('networkidle');
    ok(await page.locator('.code-counterpart').count()===0,'no fake run link for reading '+id);
   }
   await page.goto(base+'/collections/learning/llm-interview/practice/interview.html');
   await page.waitForSelector('#dag .code-counterpart');
   ok(await page.locator('article .code-counterpart').count()===25,'all 25 question anchors');
   for (const id of ['auc','tokens','attention','batch','sql','sampling','dag']) {
    await page.locator('#'+id+' .code-counterpart a').click();
    await page.waitForURL(base+'/coding-practice/docs/SOCIAL_INTERVIEW.md.html#'+id);
    ok(await page.locator('#'+id).count()===1,'precise social anchor '+id);
    ok((await page.locator('main').innerText()).includes('python -m examples.interview_cases --case '+id),'social runnable command '+id);
    await page.goBack();
   }
   for (const forbidden of ['/collections/.git/config','/collections/gen_learning.py','/coding-practice/.git/config','/coding-practice/%2e%2e/%2e%2e/etc/passwd']) {
    ok((await page.request.get(base+forbidden)).status()===404,'preview excludes repository/private path');
   }
   await context.close();
  }
  ok(errors.length===0,errors.join('\n'));
  console.log('PASS '+checks+' two-site desktop/mobile browser assertions');
 } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
