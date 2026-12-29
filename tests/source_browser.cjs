'use strict';
/* 源码阅读器验收：SITE_URL 指向生成预览站，SITE_PYTHON 指向已有站点依赖的解释器。
   复用站外 PLAYWRIGHT_MODULE/CHROMIUM_EXECUTABLE；SCREENSHOT_DIR 可选写图。
   本地读取原始文件作为逐字符基准，浏览器只展示/复制，不执行样例中的 Python。 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const base = process.env.SITE_URL || 'http://127.0.0.1:8000/coding-practice/';
const root = path.resolve(__dirname, '..');
// 用标准库AST核对真实API，不导入torch或在浏览器里运行GPU样例。
const ropeContracts = JSON.parse(execFileSync(process.env.SITE_PYTHON || 'python', ['-c', `
import ast, json
from pathlib import Path
tree = ast.parse(Path('examples/foundations/attention.py').read_text(encoding='utf-8'))
contracts = {}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ('rope_demo', 'long_rope_demo'):
        returned = next(item.value for item in node.body if isinstance(item, ast.Return))
        contracts[node.name] = dict(args=[arg.arg for arg in node.args.args],
            defaults=[ast.literal_eval(value) for value in node.args.defaults],
            doc=ast.get_docstring(node),
            keys=[ast.literal_eval(key) for key in returned.keys])
print(json.dumps(contracts))
`], {cwd:root, encoding:'utf8'}));
let checks = 0;
/** 断言布尔条件并累计成功数；异常交给入口输出和非零退出。 */
function ok(value, message) { assert.ok(value, message); checks++; }
/** 检查整页无水平溢出（CSS px，允许 1px 舍入）；不禁止源码块自身水平滚动。 */
async function fits(page) { ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'no page overflow: ' + page.url()); }

// 桌面/两种手机宽度分别独立 context；剪贴板成功和拒绝两条路径都与原文件比较。
(async () => {
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_EXECUTABLE || undefined, args:['--no-sandbox']});
  const errors = [], bad = [];
  try {
    for (const width of [1440, 390, 320]) {
      const context = await browser.newContext({viewport:{width, height:1000}, permissions:['clipboard-read', 'clipboard-write']});
      const page = await context.newPage();
      page.on('pageerror', e => errors.push(e.message));
      page.on('response', r => {if(r.status() >= 400 && !r.url().endsWith('/favicon.ico')) bad.push(r.url());});
      await page.goto(base + 'llm_lab/attention.py.html');
      await fits(page);
      ok(await page.locator('#run-example').isVisible(), 'visible local run panel');
      ok((await page.locator('#run-example').innerText()).includes('python -m llm_lab.attention --device cpu'), 'real module CLI');
      ok(await page.locator('#source-code .kn').count() > 0, 'Python imports tokenized');
      ok(await page.locator('#L4').evaluate(e=>document.querySelector('#L5').getBoundingClientRect().top-e.getBoundingClientRect().top>=20), 'blank line number alignment');
      const colors = await page.locator('#source-code').evaluate(code => [...new Set([...code.querySelectorAll('span[class]:not(.source-line)')].map(e=>getComputedStyle(e).color))]);
      ok(colors.length >= 4, 'multiple computed token colors, not merely markup');
      const original = fs.readFileSync(path.join(root, 'llm_lab/attention.py'), 'utf8');
      ok(await page.locator('#source-code').textContent() === original, 'source preserves exact whitespace, escaping and final LF');
      const selected = await page.locator('#source-code').evaluate(e=>{const range=document.createRange();range.selectNodeContents(e);const s=getSelection();s.removeAllRanges();s.addRange(range);const text=s.toString();s.removeAllRanges();return text;});
      ok(selected.replace(/\n$/, '')===original.replace(/\n$/, ''), 'native selection preserves content (browser may omit final LF); button copy remains exact');
      ok((await (await page.request.get(base+'llm_lab/attention.py')).text()) === original, 'download is exact source');
      await page.locator('[data-copy="source-code"]').click();
      ok(await page.evaluate(()=>navigator.clipboard.readText()) === original, 'actual clipboard contains only original source');
      ok((await page.locator('[role=status]').innerText()).includes('已复制'), 'copy success announced');
      await page.evaluate(()=>{navigator.clipboard.writeText=async()=>{throw Error('clipboard denied');};});
      await page.locator('[data-copy="source-code"]').click();
      ok(await page.locator('.clipboard-fallback').inputValue()===original, 'denied clipboard fallback is exact source');
      ok(await page.locator('.clipboard-fallback').evaluate(e=>e.selectionStart===0 && e.selectionEnd===e.value.length), 'fallback raw text selected');
      await page.goto(base+'llm_lab/attention.py.html#L34');
      ok(await page.locator('#L34').evaluate(e=>e.matches(':target')), 'line deep link');
      await page.locator('#run-example details summary').click();
      ok((await page.locator('#run-example details').innerText()).includes('git clone https://github.com/daiwk/coding-practice.git'), 'clone instructions available');
      ok((await page.locator('#run-example details').innerText()).includes('torch==2.5.1'), 'pinned CPU install');
      if(process.env.SCREENSHOT_DIR) {
        fs.mkdirSync(process.env.SCREENSHOT_DIR,{recursive:true});
        await page.goto(base+'llm_lab/attention.py.html');
        await page.screenshot({path:path.join(process.env.SCREENSHOT_DIR, `attention-${width}.png`)});
        await page.locator('#source-code').scrollIntoViewIfNeeded();
        await page.screenshot({path:path.join(process.env.SCREENSHOT_DIR, `attention-code-${width}.png`)});
      }
      await page.locator('#run-example a').filter({hasText:'对应讲义'}).click();
      ok(page.url().includes('/chapters/b01_attention/README.md.html'), 'chapter jump retains Pages prefix');
      await page.goto(base+'docs/RUNNING.md.html');
      ok(await page.locator('code.language-bash .nb, code.language-bash .k').count() > 0, 'Markdown shell fences tokenized');
      ok((await page.locator('h1').innerText()).includes('克隆'), 'rendered guide');
      await fits(page);
      const first = page.locator('pre code').first();
      const command = await first.textContent();
      await page.locator('[data-copy="'+await first.getAttribute('id')+'"]').click();
      ok(await page.evaluate(()=>navigator.clipboard.readText()) === command, 'Markdown clipboard excludes HTML');
      if(process.env.SCREENSHOT_DIR) await page.screenshot({path:path.join(process.env.SCREENSHOT_DIR,`markdown-${width}.png`)});
      for(const [file, marker] of [['scripts/setup.sh','.nb'],['configs/smoke.json','.nt'],['pyproject.toml','[class^="s"]'],['interview/agents/app.js','[class^="k"]']]) {
        await page.goto(base+file+'.html');
        ok(await page.locator('#source-code '+marker).count()>0,'source language tokens: '+file);
        ok(await page.locator('#source-code').textContent()===fs.readFileSync(path.join(root,file),'utf8'),'exact source: '+file);
        await fits(page);
      }
      // 从真实目录进入 RoPE，再核对函数与通用 rotate 的当前位置；行号随源码生成。
      const map = await (await page.request.get(base+'topic-map.json')).json();
      const rope = map.topics.find(row=>row.id==='rope-position');
      ok(Boolean(rope), 'RoPE has a real catalog record');
      await page.goto(base);
      await page.fill('#topic-search', 'rope-position');
      await page.locator('[data-topic="rope-position"] .topic-title').click();
      ok(page.url()===base+rope.topic, 'directory opens permanent RoPE topic');
      const demoSource = fs.readFileSync(path.join(root,rope.file),'utf8');
      const demoLine = demoSource.split('\n').findIndex(line=>line.startsWith('def rope_demo('))+1;
      ok(rope.line_start===demoLine, 'RoPE mapping points to actual definition');
      ok((await page.locator('#run-example').innerText()).includes('python -m examples.foundations.attention --case rope'), 'RoPE exact CLI');
      await page.locator('#implementation a[href="#L'+demoLine+'"]').click();
      ok(await page.locator('#L'+demoLine).evaluate(e=>e.matches(':target')), 'RoPE topic focus');
      // 页面使用平滑滚动，等目标行真正进入视口后再截图，避免只核对 URL。
      await page.waitForFunction(line => {
        const rect = document.getElementById('L'+line).getBoundingClientRect();
        return rect.top >= 0 && rect.top <= 80;
      }, demoLine);
      const visibleSource = await page.locator('#source-code').textContent();
      ok(ropeContracts.rope_demo.args.join() === 'device' && ropeContracts.rope_demo.defaults.join() === 'cpu', 'RoPE actual API has optional device with CPU default');
      ok(!rope.argv.includes('--device'), 'catalog keeps original default CPU command');
      for(const meaning of ["device='cpu'（默认）或'cuda'",'显式CUDA不可用时报错，不静默回退CPU',
        '[B,H,T,D]=[1,1,1,4]','complex128[1,1,1,2]','返回值均非Tensor',
        'rotated_at_3','断言一','断言二','断言三'])
        ok(visibleSource.includes(meaning), 'RoPE explanation preserved: '+meaning);
      for(const key of ['input','rotated_at_3','norm_squared','relative_dot','layout',
        'device','position_device','reference_device','output_device'])
        ok(ropeContracts.rope_demo.keys.includes(key), 'RoPE actual result preserves field: '+key);
      ok(await page.locator('#source-code .sd').count()>0, 'Chinese docstring highlighted');
      await fits(page);
      if(process.env.SCREENSHOT_DIR) await page.screenshot({path:path.join(process.env.SCREENSHOT_DIR,'rope-'+width+'.png')});
      await page.locator('#implementation a[href$=".html#L'+demoLine+'"]').click();
      ok(page.url()===base+rope.file+'.html#L'+demoLine, 'topic opens actual source definition');
      ok(await page.locator('#source-code').textContent()===demoSource, 'RoPE source is complete');
      await page.locator('[data-copy="source-code"]').click();
      ok(await page.evaluate(()=>navigator.clipboard.readText())===demoSource, 'RoPE copy preserves comments');
      ok(await (await page.request.get(base+rope.file)).text()===demoSource, 'RoPE raw download preserves comments');
      const rotateFile = 'interview/foundations/attention_lab.py';
      const rotateSource = fs.readFileSync(path.join(root,rotateFile),'utf8');
      const rotateLine = rotateSource.split('\n').findIndex(line=>line.startsWith('def rotate('))+1;
      await page.locator('.rope-helper a').click();
      ok(page.url()===base+rotateFile+'.html#L'+rotateLine, 'source helper link uses actual rotate definition');
      ok(await page.locator('#L'+rotateLine).evaluate(e=>e.matches(':target')), 'generic rotate actual line anchor');
      ok((await page.locator('#source-code').textContent()).includes('输入输出均为[B,H,T,D]'), 'rotate axis contract visible');
      await page.goto(base+rope.topic);
      await page.locator('.rope-helper a').click();
      ok(page.url()===base+rotateFile+'.html#L'+rotateLine, 'topic helper link uses actual rotate definition');
      await page.waitForFunction(line => {
        const rect = document.getElementById('L'+line).getBoundingClientRect();
        return rect.top >= 0 && rect.top <= 80;
      }, rotateLine);
      await fits(page);
      // 关联long-rope同样核对新API、返回契约、真实定位与完整复制，不再沿用无参假设。
      const longRope = map.topics.find(row=>row.id==='rope-long-context');
      ok(Boolean(longRope), 'long RoPE has real catalog record');
      await page.goto(base+longRope.topic);
      const longLine = demoSource.split('\n').findIndex(line=>line.startsWith('def long_rope_demo('))+1;
      ok(longRope.line_start===longLine, 'long RoPE mapping points to actual definition');
      ok(ropeContracts.long_rope_demo.args.join()==='device' && ropeContracts.long_rope_demo.defaults.join()==='cpu', 'long RoPE actual API has optional device with CPU default');
      ok(await page.locator('#source-code').textContent()===demoSource, 'long RoPE renders complete original source');
      for(const meaning of ["device='cpu'（默认）或'cuda'",'显式CUDA不可用时报错，不静默回退CPU',
        '输入/输出float64[1,1,1,4]','四个测试位置合为float64[4]','返回值均非Tensor'])
        ok(ropeContracts.long_rope_demo.doc.includes(meaning) && demoSource.includes(meaning), 'long RoPE rendered API explanation: '+meaning);
      for(const key of ['original_adjacent_phase_rad','PI_adjacent_phase_rad','stale_cache_dot','rebuilt_cache_dot',
        'scope','device','position_device','reference_device','output_device'])
        ok(ropeContracts.long_rope_demo.keys.includes(key), 'long RoPE actual result preserves field: '+key);
      await page.locator('#implementation a[href="#L'+longLine+'"]').click();
      ok(await page.locator('#L'+longLine).evaluate(e=>e.matches(':target')), 'long RoPE actual line anchor');
      await page.locator('[data-copy="source-code"]').click();
      ok(await page.evaluate(()=>navigator.clipboard.readText())===demoSource, 'long RoPE full source clipboard');
      const instructions = page.locator('.gpu-reference a[href$="docs/GPU_EXAMPLES.md.html"]');
      await instructions.click();
      const gpuGuide = await page.locator('main').innerText();
      for(const command of ['python -m examples.foundations.attention --case rope --device cuda',
        'python -m examples.foundations.attention --case long-rope --device cuda'])
        ok(gpuGuide.includes(command), 'GPU guide exposes real explicit CUDA CLI: '+command);
      await fits(page);
      await context.close();
    }
    const nojs = await browser.newContext({javaScriptEnabled:false});
    const p = await nojs.newPage(); await p.goto(base+'llm_lab/attention.py.html');
    ok(await p.locator('#source-code .kn').count()>0,'highlighting works without JS');
    ok(await p.locator('#run-example').isVisible(),'guide works without JS');
    await nojs.close();
    // 只调用本仓库高亮器构造内存页面：未知语言的 script 必须显示为文字，不执行。
    const fixture = execFileSync(process.env.SITE_PYTHON || 'python', ['-c',
      'import sys; sys.path.insert(0,"scripts"); from site_syntax import highlight_blocks; print(highlight_blocks(\'<pre><code class="language-unknown-example">&lt;script&gt;window.injected=true&lt;/script&gt; &amp;\\n</code></pre>\'))'], {cwd:root,encoding:'utf8'});
    const escaped = await browser.newPage(); await escaped.setContent(fixture);
    ok(await escaped.locator('pre code').textContent()==='<script>window.injected=true</script> &\n','unknown text preserved in actual DOM');
    ok(await escaped.locator('script').count()===0 && await escaped.evaluate(()=>window.injected)!==true,'unknown language cannot inject HTML');
    await escaped.close();
    ok(errors.length===0, 'no JS errors: '+errors.join(';'));
    ok(bad.length===0, 'no broken local assets: '+bad.join(';'));
    console.log(`PASS ${checks} source/Markdown Chromium assertions: 1440/390/320, colors, exact clipboard/download, anchors, subpath links, no-JS and escaping`);
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exit(1);});
