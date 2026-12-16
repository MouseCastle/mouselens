#!/usr/bin/env node
/**
 * mouselens CLI · `analyze` & `serve` (Standalone Local Web Inspector for C/C++ & CUDA)
 *
 * Usage:
 *   node packages/cli/mouselens.mjs analyze <file.cpp|file.cu> [--json]
 *   node packages/cli/mouselens.mjs serve <file.cpp|file.cu> [--port 4173]
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { analyzePre, analyzePost, analyzePostAsync, importProfilerReport, writeOverlayJson } from '../core/index.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const VIZ_JS_PATH = path.resolve(__dirname, '../viz/micro-scope.js');

export function buildStandaloneHtml(initialIr) {
  const vizJs = fs.readFileSync(VIZ_JS_PATH, 'utf8').replace(/<\/script/gi, '<\\/script');
  const safeJson = obj => JSON.stringify(obj).replace(/</g, '\\u003c');
  const isGpu = initialIr.targetKind === 'gpu';
  const adapterLabel = isGpu
    ? `CUDA nvcc (${(initialIr.profiles && initialIr.profiles[0]) || 'sm_86'})`
    : String(initialIr.adapter || 'cpu').toUpperCase();

  return `<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>mouselens · ${initialIr.sourceFile}</title>
<style>
  :root {
    --bg: #F8FAFC; --panel: #FFFFFF; --soft: #F1F5F9; --ink: #0F172A; --sub: #475569; --muted: #64748B;
    --hair: #E2E8F0; --border: #CBD5E1; --navy: #13294B;
    --blue: #0B6E99; --blue-fill: #EDF6FB; --teal: #0F766E; --teal-fill: #ECF7F5;
    --plum: #5B4B8A; --plum-fill: #F3F1FA; --orange: #C2590A; --orange-fill: #FDF3EA;
    --code-bg: #FFFFFF; --shadow: 0 14px 36px rgba(15,23,42,0.16), 0 3px 10px rgba(15,23,42,0.08);
    --font-sans: Inter, Pretendard, -apple-system, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  [data-theme="dark"] {
    --bg: #0B1120; --panel: #111827; --soft: #1E293B; --ink: #F1F5F9; --sub: #CBD5E1; --muted: #94A3B8;
    --hair: #1E293B; --border: #334155; --navy: #E2E8F0;
    --blue: #38BDF8; --blue-fill: rgba(56,189,248,0.14); --teal: #2DD4BF; --teal-fill: rgba(45,212,191,0.14);
    --plum: #A78BFA; --plum-fill: rgba(167,139,250,0.15); --orange: #FB923C; --orange-fill: rgba(251,146,60,0.15);
    --code-bg: #0F172A; --shadow: 0 18px 42px rgba(0,0,0,0.5);
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font: 13px/1.5 var(--font-sans); min-height: 100vh; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    padding: 8px 18px; background: var(--panel); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 20;
  }
  .brand { font-size: 15px; font-weight: 800; color: var(--navy); letter-spacing: -0.02em; }
  .hint { font: 500 11px/1 var(--font-mono); color: var(--muted); margin-left: 8px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
  .seg { display: inline-flex; background: var(--soft); border: 1px solid var(--border); border-radius: 6px; padding: 2px; gap: 2px; }
  .seg-btn { appearance: none; border: none; background: transparent; color: var(--sub); font: 600 11px/1.2 var(--font-mono); padding: 4px 9px; border-radius: 4px; cursor: pointer; }
  .seg-btn.active { background: var(--panel); color: var(--blue); box-shadow: 0 1px 2px rgba(15,23,42,0.1); }
  .btn { appearance: none; border: 1px solid var(--border); background: var(--panel); color: var(--ink); font: 700 11px/1.2 var(--font-mono); padding: 5px 9px; border-radius: 5px; cursor: pointer; }
  .btn.cta { background: var(--blue); border-color: var(--blue); color: #fff; }
  .btn.cta.dirty { background: var(--orange); border-color: var(--orange); }

  .shell { max-width: 920px; margin: 18px auto 48px; background: var(--code-bg); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .tab { display: flex; justify-content: space-between; align-items: center; padding: 8px 14px; background: var(--soft); border-bottom: 1px solid var(--hair); font: 700 11.5px/1 var(--font-mono); color: var(--sub); }
  .status.ok { color: var(--teal); } .status.err { color: var(--orange); }
  .body { display: grid; grid-template-columns: 1fr 290px; min-height: 480px; }
  @media (max-width: 820px) { .body { grid-template-columns: 1fr; } }
  textarea#codeEd {
    width: 100%; min-height: 540px; border: none; outline: none; resize: vertical;
    padding: 12px 14px; background: transparent; color: var(--ink);
    font: 12.4px/1.6 var(--font-mono); tab-size: 4; border-right: 1px solid var(--hair);
  }
  .loop-list { padding: 10px; background: var(--bg); display: flex; flex-direction: column; gap: 7px; overflow: auto; }
  .loop-item {
    border: 1.5px solid var(--hair); border-radius: 7px; padding: 7px 9px; background: var(--panel);
    cursor: pointer; font: 700 10.8px/1.35 var(--font-mono); transition: border-color 0.1s;
  }
  .loop-item:hover, .loop-item.hot { border-color: var(--blue); }
  .loop-item.dirty { border-style: dashed; border-color: var(--blue); }
  .li-top { display: flex; justify-content: space-between; gap: 6px; margin-bottom: 3px; }
  .pill { padding: 1px 6px; border-radius: 99px; font-size: 10px; }
  .pill.ok { background: var(--teal-fill); color: var(--teal); }
  .pill.warn { background: var(--orange-fill); color: var(--orange); }
  .pill.guard { background: var(--plum-fill); color: var(--plum); }
  .pill.pre { background: var(--blue-fill); color: var(--blue); border: 1px dashed var(--blue); }
  .li-expr { color: var(--sub); font-weight: 500; font-size: 10.2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

  .ml-tip {
    position: fixed; z-index: 100; width: 416px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; box-shadow: var(--shadow); overflow: hidden;
    opacity: 0; pointer-events: none; transition: opacity 0.1s ease;
  }
  .ml-tip.open { opacity: 1; pointer-events: auto; }
  .ml-tip.is-pre { border-style: dashed; border-color: var(--blue); }
  .tip-head { display: flex; justify-content: space-between; align-items: center; padding: 6px 10px; background: var(--soft); border-bottom: 1px solid var(--hair); font: 700 10.6px/1 var(--font-mono); }
  .tip-facts { display: flex; flex-wrap: wrap; gap: 4px; padding: 5px 10px; border-bottom: 1px solid var(--hair); font: 600 10px/1.2 var(--font-mono); color: var(--sub); }
  .fc { padding: 1px 5px; border-radius: 3px; background: var(--soft); }
  .fc.stale { background: var(--orange-fill); color: var(--orange); }
  .fc.bn-ok { background: var(--teal-fill); color: var(--teal); }
  .fc.bn-warn { background: var(--orange-fill); color: var(--orange); }
  .tip-cwrap { padding: 8px 10px 6px; }
  canvas#tipCanvas { width: 396px; height: 164px; display: block; }
  .tip-asm { display: none; border-top: 1px solid var(--hair); background: var(--code-bg); padding: 6px 10px; margin: 0; max-height: 140px; overflow: auto; font: 10.2px/1.4 var(--font-mono); }
  .tip-asm.open { display: block; }
  .tbtn { appearance: none; border: 1px solid var(--border); background: var(--panel); color: var(--sub); font: 700 10px/1 var(--font-mono); padding: 3px 6px; border-radius: 4px; cursor: pointer; }
  .tbtn.cta { background: var(--orange); border-color: var(--orange); color: #fff; }
  .tbtn.on { background: var(--blue-fill); border-color: var(--blue); color: var(--blue); }
</style>
</head>
<body>
<header class="topbar">
  <div><span class="brand">mouselens</span><span class="hint">edit → live PRE · Ctrl+Enter → real ${adapterLabel} POST</span></div>
  <div class="controls">
    ${isGpu ? `<span class="pill ok">${adapterLabel}</span>` : `<div class="seg">
      <button type="button" class="seg-btn active" data-profile="precise">precise</button>
      <button type="button" class="seg-btn" data-profile="fast">fast</button>
    </div>`}
    <button type="button" class="btn cta" id="compileBtn">⚡ Compile</button>
    <button type="button" class="btn" id="themeBtn">Light</button>
  </div>
</header>
<main class="shell">
  <div class="tab"><span>${initialIr.sourceFile}</span><span class="status ok" id="statusEl">${adapterLabel} synced</span></div>
  <div class="body">
    <textarea id="codeEd" spellcheck="false"></textarea>
    <aside class="loop-list" id="loopList"></aside>
  </div>
</main>
<div class="ml-tip" id="mlTip">
  <div class="tip-head">
    <span id="tipTitle"></span>
    <div style="display:flex;gap:4px;">
      <button type="button" class="tbtn cta" id="tipCompile" style="display:none;">⚡ Compile</button>
      <button type="button" class="tbtn" id="tipAsmBtn">${isGpu ? 'PTX' : 'ASM'}</button>
      <button type="button" class="tbtn" id="tipPinBtn">Pin</button>
    </div>
  </div>
  <div class="tip-facts" id="tipFacts"></div>
  <div class="tip-cwrap"><canvas id="tipCanvas" width="396" height="164"></canvas></div>
  <pre class="tip-asm" id="tipAsm"></pre>
</div>
<script>${vizJs}</script>
<script>
(() => {
  let compiledIr = ${safeJson(initialIr)};
  let livePre = null;
  let profile = compiledIr.profiles && compiledIr.profiles[0] ? compiledIr.profiles[0] : 'precise';
  let activeId = null;
  let pinned = false;
  let showAsm = false;
  let hideTimer = null;
  let rafId = null, simTime = 0, lastTs = 0, lastDraw = 0;

  const codeEd = document.getElementById('codeEd');
  const loopList = document.getElementById('loopList');
  const statusEl = document.getElementById('statusEl');
  const compileBtn = document.getElementById('compileBtn');
  const mlTip = document.getElementById('mlTip');
  const tipTitle = document.getElementById('tipTitle');
  const tipFacts = document.getElementById('tipFacts');
  const tipCompile = document.getElementById('tipCompile');
  const tipAsmBtn = document.getElementById('tipAsmBtn');
  const tipPinBtn = document.getElementById('tipPinBtn');
  const tipAsm = document.getElementById('tipAsm');
  const canvas = document.getElementById('tipCanvas');

  codeEd.value = compiledIr.sourceCode;
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const isBadBn = p => p && p !== 'mem-bw' && p !== 'compute';

  function getLoopState(id) {
    const compiled = compiledIr.loops.find(l => l.id === id);
    const live = livePre ? livePre.loops.find(l => l.id === id) : compiled;
    if (!live && !compiled) return null;
    const loop = live || compiled;
    const dirty = Boolean(livePre && (!compiled || live.loopHash !== compiled.loopHash || live.sourceHash !== compiled.sourceHash));
    const postKey = compiled && compiled.postCompile[profile] ? profile : (compiled ? Object.keys(compiled.postCompile)[0] : null);
    return {
      id,
      targetKind: loop.targetKind || compiledIr.targetKind || 'cpu',
      loop,
      pre: loop.preCompile,
      post: (compiled && postKey) ? compiled.postCompile[postKey] : null,
      dirty
    };
  }

  function renderList() {
    const srcLoops = livePre ? livePre.loops : compiledIr.loops;
    let anyDirty = false;
    loopList.innerHTML = srcLoops.map(l => {
      const st = getLoopState(l.id);
      if (st.dirty) anyDirty = true;
      let pCls = 'pre', pTxt = 'PRE · ' + st.pre.shape + ' · s' + st.pre.strideElems;
      if (!st.dirty && st.post) {
        const bn = st.post.bottleneck ? st.post.bottleneck.primary : '';
        if (st.targetKind === 'gpu') {
          pCls = isBadBn(bn) ? 'warn' : 'ok';
          pTxt = st.post.activeLanes + '/32w · [' + bn + ']';
        } else {
          pCls = isBadBn(bn) || st.post.lanes < 8 ? 'warn' : (st.post.guardBranches > 0 ? 'guard' : 'ok');
          pTxt = st.post.lanes + '× · [' + (bn || st.post.vecCode) + ']';
        }
      }
      return '<div class="loop-item' + (st.dirty ? ' dirty' : '') + (activeId === l.id ? ' hot' : '') + '" data-id="' + esc(l.id) + '">' +
        '<div class="li-top"><span>' + esc(l.fnName) + ' :L' + l.source.innerLoopLine + '</span><span class="pill ' + pCls + '">' + esc(pTxt) + '</span></div>' +
        '<div class="li-expr">' + esc(st.pre.expr) + '</div></div>';
    }).join('');

    compileBtn.classList.toggle('dirty', anyDirty);
    compileBtn.textContent = anyDirty ? '⚡ Compile (stale)' : '⚡ Compile';

    loopList.querySelectorAll('.loop-item').forEach(el => {
      el.addEventListener('mouseenter', () => { if (pinned && activeId !== el.dataset.id) return; clearTimeout(hideTimer); openTip(el.dataset.id, el); });
      el.addEventListener('mouseleave', () => { if (!pinned) scheduleHide(); });
      el.addEventListener('click', e => { e.stopPropagation(); clearTimeout(hideTimer); if (pinned && activeId === el.dataset.id) closeTip(); else { pinned = true; openTip(el.dataset.id, el); } });
    });
  }

  function syncTip() {
    const st = getLoopState(activeId);
    if (!st) return;
    mlTip.classList.toggle('is-pre', st.dirty);
    tipPinBtn.classList.toggle('on', pinned);
    tipPinBtn.textContent = pinned ? 'Pinned' : 'Pin';
    if (st.dirty || !st.post) {
      tipTitle.textContent = 'PRE · ' + st.pre.shape + (st.pre.dims === 2 ? ' 2D-' + st.pre.layoutOrder : ' s' + st.pre.strideElems);
      tipCompile.style.display = 'inline-block';
      tipAsmBtn.style.display = 'none';
      tipAsm.classList.remove('open');
      tipFacts.innerHTML = '<span class="fc">PRE:' + esc(st.pre.shape) + ' s' + st.pre.strideElems + '</span><span class="fc stale">POST: stale — compile</span>';
    } else {
      const bn = st.post.bottleneck || { primary: 'mem-bw', arithIntensity: 0 };
      const bnCls = isBadBn(bn.primary) ? 'bn-warn' : 'bn-ok';
      tipCompile.style.display = 'none';
      tipAsmBtn.style.display = 'inline-block';
      if (st.targetKind === 'gpu') {
        tipTitle.textContent = st.post.activeLanes + '/32w · ' + st.post.registers + ' regs · occ ' + st.post.occupancyPct + '%';
        tipFacts.innerHTML = '<span class="fc ' + bnCls + '">[' + esc(bn.primary) + ']</span><span class="fc">AI ' + bn.arithIntensity + '</span><span class="fc">smem ' + st.post.smemBytes + 'B</span>';
      } else {
        tipTitle.textContent = st.post.lanes + '× (' + st.post.regBits + 'b) · ' + st.post.vecCode + (st.post.vecReason ? ':' + st.post.vecReason : '');
        tipFacts.innerHTML = '<span class="fc ' + bnCls + '">[' + esc(bn.primary) + ']</span><span class="fc">AI ' + bn.arithIntensity + '</span><span class="fc">POST:' + st.post.stepBytes + 'B u×' + st.post.unroll + '</span>';
      }
      tipAsmBtn.classList.toggle('on', showAsm);
      tipAsm.classList.toggle('open', showAsm);
      if (showAsm) tipAsm.textContent = [...(st.post.hotLoopAsm || st.post.ptxAsm || []), ...(st.post.epilogueAsm || [])].join('\\n');
    }
  }

  function openTip(id, anchor) {
    if (activeId !== id) { activeId = id; simTime = 0; }
    syncTip();
    mlTip.classList.add('open');
    const r = anchor.getBoundingClientRect();
    mlTip.style.left = Math.max(12, r.left - 428) + 'px';
    mlTip.style.top = Math.min(window.innerHeight - 250, Math.max(54, r.top)) + 'px';
    if (!rafId) { lastTs = 0; lastDraw = 0; rafId = requestAnimationFrame(loop); }
  }
  function closeTip() {
    clearTimeout(hideTimer); mlTip.classList.remove('open'); pinned = false; activeId = null;
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  }
  function scheduleHide() { clearTimeout(hideTimer); hideTimer = setTimeout(() => { if (!pinned) closeTip(); }, 180); }

  function loop(ts) {
    if (!activeId) { rafId = null; return; }
    if (!lastTs) lastTs = ts;
    simTime += Math.min(0.06, (ts - lastTs) / 1000);
    lastTs = ts;
    if (ts - lastDraw >= 33) {
      lastDraw = ts;
      const st = getLoopState(activeId);
      if (st) window.MouseLensScope.drawMicroScope(canvas, st, simTime);
    }
    rafId = requestAnimationFrame(loop);
  }

  let preTimer = null;
  codeEd.addEventListener('input', () => {
    clearTimeout(preTimer);
    preTimer = setTimeout(async () => {
      try {
        const res = await fetch('/api/pre', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ code: codeEd.value }) });
        if (res.ok) {
          livePre = await res.json();
          statusEl.className = 'status err';
          statusEl.textContent = 'Modified — POST stale';
          renderList();
          if (activeId) syncTip();
        }
      } catch {}
    }, 120);
  });

  async function doCompile() {
    statusEl.className = 'status';
    statusEl.textContent = 'Compiling...';
    const res = await fetch('/api/compile', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ code: codeEd.value }) });
    const data = await res.json();
    if (!res.ok) { statusEl.className = 'status err'; statusEl.textContent = data.error; return; }
    compiledIr = data.ir;
    livePre = null;
    statusEl.className = 'status ok';
    statusEl.textContent = (compiledIr.adapter ? compiledIr.adapter.toUpperCase() : 'POST') + ' compiled (' + data.elapsedMs + 'ms)';
    renderList();
    if (activeId) { simTime = 0; syncTip(); }
  }

  compileBtn.addEventListener('click', doCompile);
  tipCompile.addEventListener('click', doCompile);
  tipPinBtn.addEventListener('click', () => { pinned = !pinned; syncTip(); });
  tipAsmBtn.addEventListener('click', () => { showAsm = !showAsm; syncTip(); });
  mlTip.addEventListener('mouseenter', () => clearTimeout(hideTimer));
  mlTip.addEventListener('mouseleave', () => { if (!pinned) scheduleHide(); });
  document.querySelectorAll('[data-profile]').forEach(b => b.addEventListener('click', () => {
    profile = b.dataset.profile;
    document.querySelectorAll('[data-profile]').forEach(x => x.classList.toggle('active', x === b));
    renderList();
    if (activeId) syncTip();
  }));
  document.getElementById('themeBtn').addEventListener('click', e => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    e.target.textContent = next === 'dark' ? 'Dark' : 'Light';
  });
  window.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeTip();
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); doCompile(); }
  });
  renderList();
})();
</script>
</body>
</html>`;
}

export async function startServer(filePath, port = 4173) {
  const absFile = path.resolve(filePath);
  const src = fs.readFileSync(absFile, 'utf8');
  const initialIr = await analyzePostAsync(src, { fileName: path.basename(absFile), sourcePath: absFile });
  const pageHtml = buildStandaloneHtml(initialIr);

  const server = http.createServer((req, res) => {
    if (req.method === 'GET' && (req.url === '/' || req.url === '/index.html')) {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(pageHtml);
      return;
    }
    if (req.method === 'POST' && (req.url === '/api/pre' || req.url === '/api/compile')) {
      let body = '';
      req.on('data', ch => { body += ch; });
      req.on('end', async () => {
        try {
          const { code } = JSON.parse(body || '{}');
          if (req.url === '/api/pre') {
            const pre = analyzePre(code, { fileName: path.basename(absFile) });
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify(pre));
            return;
          }
          const t0 = Date.now();
          const ir = await analyzePostAsync(code, { fileName: path.basename(absFile), sourcePath: absFile });
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ir, elapsedMs: Date.now() - t0 }));
        } catch (err) {
          res.writeHead(422, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: (err.stdout || err.stderr || err.message || 'error').toString().slice(0, 260) }));
        }
      });
      return;
    }
    res.writeHead(404);
    res.end('Not found');
  });

  return new Promise(resolve => {
    server.listen(port, '127.0.0.1', () => {
      const actualPort = server.address().port;
      resolve({ server, port: actualPort, url: `http://127.0.0.1:${actualPort}` });
    });
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const [cmd, fileArg, ...rest] = process.argv.slice(2);
  if (cmd === 'import') {
    const args = process.argv.slice(3);
    const getOpt = flag => {
      const i = args.indexOf(flag);
      return i !== -1 && args[i + 1] ? args[i + 1] : '';
    };
    const reportPath = getOpt('--report');
    const ncuPath = getOpt('--ncu');
    const perfPath = getOpt('--perf');
    const jsonPath = getOpt('--json') || getOpt('--mousetrap');
    const outPath = getOpt('--out') || path.join(process.cwd(), '.mouselens', 'overlay.json');
    const srcHint = getOpt('--source') || '';

    const inputPath = reportPath || ncuPath || perfPath || jsonPath;
    if (!inputPath) {
      console.error('Usage: mouselens import <--report file | --ncu file.csv | --perf report.txt | --json report.json> [--source file.cu] [--out .mouselens/overlay.json]');
      process.exit(1);
    }

    const kernelLocations = {};
    if (srcHint && fs.existsSync(srcHint)) {
      const pre = analyzePre(fs.readFileSync(srcHint, 'utf8'), { fileName: path.basename(srcHint) });
      for (const l of pre.loops) kernelLocations[l.fnName] = { file: srcHint, line: l.source.innerLoopLine };
    }

    const format = ncuPath ? 'ncu' : (perfPath ? 'perf' : (jsonPath ? 'json' : 'auto'));
    const absInput = path.resolve(inputPath);
    const overlay = importProfilerReport(fs.readFileSync(absInput, 'utf8'), {
      format,
      filePath: absInput,
      kernelLocations,
      defaultFile: srcHint
    });

    if (overlay.schemaHealth && overlay.schemaHealth.status !== 'ok') {
      for (const w of (overlay.schemaHealth.warnings || [])) {
        console.error(`[mouselens schemaHealth:${overlay.schemaHealth.status}] ${w}`);
      }
    }

    const written = writeOverlayJson(outPath, overlay);
    console.log(`mouselens: wrote ${overlay.entries.length} overlay entries (${overlay.source}) -> ${written}`);
    process.exit(0);
  }
  if (!cmd || !fileArg) {
    console.error('Usage: mouselens <analyze|serve|import> <file.cpp|file.cu> [--json] [--port 4173]');
    process.exit(1);
  }
  const absFile = path.resolve(fileArg);
  if (cmd === 'analyze') {
    const src = fs.readFileSync(absFile, 'utf8');
    const ir = analyzePost(src, { fileName: path.basename(absFile), sourcePath: absFile });
    if (rest.includes('--json')) {
      console.log(JSON.stringify(ir, null, 2));
    } else if (ir.targetKind === 'gpu') {
      const prof = ir.profiles[0] || 'sm_86';
      for (const l of ir.loops) {
        const g = l.postCompile[prof];
        console.log(`${l.id.padEnd(28)} GPU(${prof}) | warp=${g.activeLanes}/32 sector=${Math.round(g.sectorUtil * 100)}% bank=${g.bankConflictWay}w regs=${g.registers} smem=${g.smemBytes}B occ=${g.occupancyPct}% AI=${g.bottleneck.arithIntensity} -> [${g.bottleneck.primary}]`);
      }
    } else {
      for (const l of ir.loops) {
        const pre = l.preCompile;
        const p = l.postCompile.precise;
        const f = l.postCompile.fast;
        console.log(`${l.id.padEnd(28)} PRE(${pre.shape}/${pre.layoutOrder} s${pre.strideElems}) | precise(${p.vecCode}${p.vecReason ? ':' + p.vecReason : ''} ${p.lanes}x AI=${p.bottleneck.arithIntensity} -> [${p.bottleneck.primary}]) | fast(${f.vecCode} ${f.lanes}x -> [${f.bottleneck.primary}])`);
      }
    }
  } else if (cmd === 'serve') {
    const pIdx = rest.indexOf('--port');
    const port = pIdx !== -1 && rest[pIdx + 1] ? parseInt(rest[pIdx + 1], 10) : 4173;
    const { url } = await startServer(absFile, port);
    console.log(`mouselens server listening at ${url}`);
  } else {
    console.error(`Unknown command: ${cmd}`);
    process.exit(1);
  }
}
