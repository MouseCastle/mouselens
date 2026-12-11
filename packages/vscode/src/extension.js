/**
 * mouselens VS Code Extension (`packages/vscode/src/extension.js`)
 * Thin IDE adapter over `core` and `viz` (works in BOTH self-contained `.vsix` via `../runtime/`
 * AND monorepo `F5` dev mode via `../../`):
 *   1. Live PRE inline decorations on every C/C++ loop & CUDA `__global__` kernel (0ms on edit)
 *   2. HoverProvider with zero-JS Animated SVG Data URI (3-axis hardware baseline gauges) + [Compile] link
 *   3. Cursor-synced WebviewView running shared `micro-scope.js` (30fps, 0% idle CPU)
 */
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');

function resolveRuntimePaths(baseDir = __dirname) {
  const packagedCore = path.resolve(baseDir, '../runtime/core/index.mjs');
  const devCore = path.resolve(baseDir, '../../core/index.mjs');
  const isPackaged = fs.existsSync(packagedCore);
  const root = isPackaged ? path.resolve(baseDir, '../runtime') : path.resolve(baseDir, '../..');
  return {
    mode: isPackaged ? 'packaged' : 'dev',
    corePath: path.join(root, 'core', 'index.mjs'),
    svgPath: path.join(root, 'viz', 'micro-svg.mjs'),
    vizJsPath: path.join(root, 'viz', 'micro-scope.js')
  };
}

async function activate(context) {
  const vscode = require('vscode');
  const runtime = resolveRuntimePaths(__dirname);
  const core = await import(pathToFileURL(runtime.corePath).href);
  const svgViz = await import(pathToFileURL(runtime.svgPath).href);
  const output = vscode.window.createOutputChannel('mouselens');

  function getConfig() {
    const cfg = vscode.workspace.getConfiguration('mouselens');
    return {
      defaultCpuProfile: cfg.get('defaultCpuProfile', 'precise'),
      cudaArch: String(cfg.get('cudaArch', 'sm_86') || 'sm_86').trim(),
      msvcPath: String(cfg.get('msvcPath', '') || '').trim(),
      nvccPath: String(cfg.get('nvccPath', '') || '').trim(),
      autoCompileOnSave: Boolean(cfg.get('autoCompileOnSave', false))
    };
  }

  let activeProfile = getConfig().defaultCpuProfile;
  // Per-document state: { pre, compiledIr }
  const docCache = new Map();
  let scopeWebview = null;

  const okDeco = vscode.window.createTextEditorDecorationType({
    after: { margin: '0 0 0 16px', color: '#0F766E', fontWeight: '600' }
  });
  const warnDeco = vscode.window.createTextEditorDecorationType({
    after: { margin: '0 0 0 16px', color: '#C2590A', fontWeight: '600' }
  });
  const preDeco = vscode.window.createTextEditorDecorationType({
    after: { margin: '0 0 0 16px', color: '#0B6E99', fontStyle: 'italic' }
  });

  function isSupportedDoc(doc) {
    if (!doc) return false;
    if (doc.languageId === 'cpp' || doc.languageId === 'c' || doc.languageId === 'cuda-cpp') return true;
    return /\.(?:c|cc|cpp|cxx|h|hpp|cu|cuh)$/i.test(doc.fileName || '');
  }

  function isBadBottleneck(primary) {
    return Boolean(primary && primary !== 'mem-bw' && primary !== 'compute');
  }

  function refreshPre(doc) {
    if (!isSupportedDoc(doc)) return null;
    const key = doc.uri.toString();
    const prev = docCache.get(key) || { pre: null, compiledIr: null };
    const pre = core.analyzePre(doc.getText(), { fileName: path.basename(doc.fileName || 'file.cpp') });
    const next = { pre, compiledIr: prev.compiledIr };
    docCache.set(key, next);
    return next;
  }

  function resolveLoopState(entry, loop) {
    const compiled = entry.compiledIr
      ? entry.compiledIr.loops.find(l => l.id === loop.id || (l.fnName === loop.fnName && l.loopIndex === loop.loopIndex))
      : null;
    const dirty = !compiled || compiled.loopHash !== loop.loopHash || compiled.sourceHash !== loop.sourceHash;
    const targetKind = loop.targetKind || (entry.pre && entry.pre.targetKind) || 'cpu';
    let post = null;
    if (compiled && compiled.postCompile) {
      post = targetKind === 'gpu'
        ? compiled.postCompile[Object.keys(compiled.postCompile)[0]]
        : compiled.postCompile[activeProfile];
    }
    return {
      id: loop.id,
      targetKind,
      loop,
      pre: loop.preCompile,
      post,
      dirty,
      gpuArch: (entry.compiledIr && entry.compiledIr.targetKind === 'gpu' && entry.compiledIr.profiles[0]) || getConfig().cudaArch
    };
  }

  function findLoopAtLine(doc, line1Based) {
    const entry = docCache.get(doc.uri.toString()) || refreshPre(doc);
    if (!entry || !entry.pre) return null;
    const found = entry.pre.loops.find(l => line1Based >= l.source.loopLines[0] && line1Based <= l.source.loopLines[1]);
    return found ? resolveLoopState(entry, found) : null;
  }

  function updateDecorations(editor) {
    if (!editor || !isSupportedDoc(editor.document)) return;
    const entry = docCache.get(editor.document.uri.toString()) || refreshPre(editor.document);
    if (!entry || !entry.pre) return;

    const okRanges = [], warnRanges = [], preRanges = [];
    for (const loop of entry.pre.loops) {
      const st = resolveLoopState(entry, loop);
      const lnIdx = Math.max(0, loop.source.innerLoopLine - 1);
      const lineLen = editor.document.lineAt(Math.min(lnIdx, editor.document.lineCount - 1)).text.length;
      const range = new vscode.Range(lnIdx, lineLen, lnIdx, lineLen);
      if (st.dirty || !st.post) {
        preRanges.push({
          range,
          renderOptions: { after: { contentText: `✎ PRE · ${st.pre.shape} · s${st.pre.strideElems} · compile` } }
        });
      } else if (st.targetKind === 'gpu') {
        const bn = st.post.bottleneck ? st.post.bottleneck.primary : 'mem-bw';
        const txt = `${isBadBottleneck(bn) ? '⚠' : '⚡'} ${st.post.activeLanes}/32w · ${st.post.registers}r · [${bn}]`;
        (isBadBottleneck(bn) ? warnRanges : okRanges).push({ range, renderOptions: { after: { contentText: txt } } });
      } else {
        const bn = st.post.bottleneck ? st.post.bottleneck.primary : '';
        const bad = st.post.lanes < 8 || isBadBottleneck(bn);
        const txt = bad
          ? `⚠ ${st.post.lanes}× · ${st.post.stepBytes}B · ${st.post.vecCode}${st.post.vecReason ? ':' + st.post.vecReason : ''} · [${bn}]`
          : `⚡ ${st.post.lanes}× · ${st.post.stepBytes}B · ${st.post.vecCode} · [${bn}]`;
        (bad ? warnRanges : okRanges).push({ range, renderOptions: { after: { contentText: txt } } });
      }
    }
    editor.setDecorations(okDeco, okRanges);
    editor.setDecorations(warnDeco, warnRanges);
    editor.setDecorations(preDeco, preRanges);
  }

  function pushToScopeWebview(editor) {
    if (!scopeWebview || !editor || !isSupportedDoc(editor.document)) return;
    const ln = editor.selection.active.line + 1;
    const st = findLoopAtLine(editor.document, ln);
    scopeWebview.postMessage({ type: 'state', profile: activeProfile, state: st });
  }

  // 1. Hover Provider (Zero-JS Animated SVG Data URI + Clickable Compile Link)
  const hoverDisp = vscode.languages.registerHoverProvider(
    [{ language: 'c' }, { language: 'cpp' }, { language: 'cuda-cpp' }, { pattern: '**/*.{cu,cuh}' }],
    {
      provideHover(doc, pos) {
        const st = findLoopAtLine(doc, pos.line + 1);
        if (!st) return null;
        const isDark = vscode.window.activeColorTheme.kind === vscode.ColorThemeKind.Dark;
        const uri = svgViz.renderHoverSvgDataUri({
          pre: st.pre,
          post: st.post,
          dirty: st.dirty,
          dark: isDark,
          targetKind: st.targetKind
        });

        const md = new vscode.MarkdownString();
        md.isTrusted = true;
        md.supportHtml = true;
        const preChip = `\`PRE: ${st.pre.shape} · s${st.pre.strideElems} (${st.pre.strideBytes}B)\``;
        let postChip;
        if (st.dirty || !st.post) {
          postChip = `\`POST: stale\` · [⚡ Compile](command:mouselens.compileCurrent)`;
        } else if (st.targetKind === 'gpu') {
          const bn = st.post.bottleneck ? st.post.bottleneck.primary : 'mem-bw';
          postChip = `\`GPU ${st.gpuArch}: ${st.post.activeLanes}/32w · ${st.post.registers} regs · occ ${st.post.occupancyPct}% · [${bn}]\``;
        } else {
          const bn = st.post.bottleneck ? st.post.bottleneck.primary : 'mem-bw';
          postChip = `\`POST: ${st.post.lanes}× (${st.post.regBits}b) · ${st.post.vecCode}${st.post.vecReason ? ':' + st.post.vecReason : ''} · [${bn}]\` · [/${activeProfile === 'fast' ? 'fp:precise' : 'fp:fast'}](command:mouselens.toggleProfile)`;
        }

        md.appendMarkdown(`**mouselens** · ${preChip}  \n${postChip}\n\n![mouselens scope](${uri})`);
        return new vscode.Hover(md);
      }
    }
  );

  // 2. Side WebviewView Provider (Full 30fps Shared Canvas + Profile / Alias / ASM-PTX Toggles)
  const webviewDisp = vscode.window.registerWebviewViewProvider('mouselens.scopeView', {
    resolveWebviewView(view) {
      scopeWebview = view.webview;
      view.webview.options = { enableScripts: true };
      const vizJs = fs.readFileSync(runtime.vizJsPath, 'utf8').replace(/<\/script/gi, '<\\/script');
      view.webview.html = `<!DOCTYPE html><html><head><meta charset="UTF-8"/><style>
        :root { --soft:#F1F5F9; --muted:#64748B; --hair:#E2E8F0; --border:#CBD5E1; --navy:#13294B; --blue:#0B6E99; --blue-fill:#EDF6FB; --teal:#0F766E; --teal-fill:#ECF7F5; --plum:#5B4B8A; --plum-fill:#F3F1FA; --orange:#C2590A; --orange-fill:#FDF3EA; }
        body.vscode-dark { --soft:#1E293B; --muted:#94A3B8; --hair:#1E293B; --border:#334155; --navy:#E2E8F0; --blue:#38BDF8; --blue-fill:rgba(56,189,248,0.14); --teal:#2DD4BF; --teal-fill:rgba(45,212,191,0.14); --plum:#A78BFA; --plum-fill:rgba(167,139,250,0.15); --orange:#FB923C; --orange-fill:rgba(251,146,60,0.15); }
        body { margin:0; padding:8px; font:11px/1.4 ui-monospace,Consolas,monospace; color:var(--vscode-foreground); }
        .bar { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:5px; margin-bottom:6px; }
        .tools { display:flex; align-items:center; gap:4px; }
        button { border:1px solid var(--border); background:transparent; color:inherit; font:700 10px ui-monospace,monospace; padding:3px 6px; border-radius:4px; cursor:pointer; }
        button:hover { border-color:var(--blue); color:var(--blue); }
        button.on { background:var(--blue-fill); border-color:var(--blue); color:var(--blue); }
        button.cta { background:var(--orange); border-color:var(--orange); color:#fff; }
        .facts { display:flex; flex-wrap:wrap; gap:4px; margin-bottom:6px; font-size:10px; }
        .fc { padding:1px 5px; border-radius:3px; background:var(--soft); }
        .fc.stale { background:var(--orange-fill); color:var(--orange); }
        .fc.ok { background:var(--teal-fill); color:var(--teal); }
        canvas { width:100%; max-width:396px; height:164px; display:block; }
        pre.asm { display:none; margin:8px 0 0; padding:6px 8px; background:var(--soft); border:1px solid var(--hair); border-radius:5px; font:10px/1.42 ui-monospace,monospace; overflow:auto; max-height:170px; }
        pre.asm.open { display:block; }
      </style></head><body>
        <div class="bar">
          <span id="hdr">Place cursor in a C/C++ loop or CUDA kernel</span>
          <div class="tools">
            <button id="profBtn">/fp:precise</button>
            <button id="aliasBtn" style="display:none;">alias</button>
            <button id="asmBtn" style="display:none;">ASM</button>
            <button id="cBtn">⚡ Compile</button>
          </div>
        </div>
        <div class="facts" id="facts"></div>
        <canvas id="cv" width="396" height="164"></canvas>
        <pre class="asm" id="asmBox"></pre>
        <script>${vizJs}</script>
        <script>
          const vscodeApi = acquireVsCodeApi();
          const cv = document.getElementById('cv');
          const hdr = document.getElementById('hdr');
          const facts = document.getElementById('facts');
          const profBtn = document.getElementById('profBtn');
          const aliasBtn = document.getElementById('aliasBtn');
          const asmBtn = document.getElementById('asmBtn');
          const cBtn = document.getElementById('cBtn');
          const asmBox = document.getElementById('asmBox');
          let curState = null, curProfile = 'precise', showAsm = false, overlap = false;
          let raf = null, simT = 0, lastT = 0, lastD = 0;

          cBtn.addEventListener('click', () => vscodeApi.postMessage({ type: 'compile' }));
          profBtn.addEventListener('click', () => vscodeApi.postMessage({ type: 'toggleProfile' }));
          aliasBtn.addEventListener('click', () => { overlap = !overlap; simT = 0; syncUi(); });
          asmBtn.addEventListener('click', () => { showAsm = !showAsm; syncUi(); });

          function esc(s) { return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
          function isBad(p) { return p && p !== 'mem-bw' && p !== 'compute'; }

          function syncUi() {
            const isGpu = curState && curState.targetKind === 'gpu';
            profBtn.style.display = isGpu ? 'none' : 'inline-block';
            profBtn.textContent = '/fp:' + curProfile;
            profBtn.classList.toggle('on', curProfile === 'fast');
            asmBtn.textContent = isGpu ? 'PTX' : 'ASM';

            if (!curState) {
              hdr.textContent = 'No loop/kernel at cursor';
              facts.innerHTML = '';
              aliasBtn.style.display = 'none';
              asmBtn.style.display = 'none';
              asmBox.classList.remove('open');
              cBtn.classList.remove('cta');
              return;
            }
            const { pre, post, dirty } = curState;
            cBtn.classList.toggle('cta', dirty || !post);
            if (dirty || !post) {
              hdr.textContent = 'PRE · ' + pre.shape + (pre.dims === 2 ? ' 2D-' + pre.layoutOrder : ' s' + pre.strideElems);
              facts.innerHTML = '<span class="fc">PRE:' + esc(pre.shape) + ' s' + pre.strideElems + ' (' + pre.strideBytes + 'B)</span><span class="fc stale">POST: stale — compile</span>';
              aliasBtn.style.display = 'none';
              asmBtn.style.display = 'none';
              asmBox.classList.remove('open');
            } else if (isGpu) {
              const bn = post.bottleneck || { primary: 'mem-bw', arithIntensity: 0 };
              hdr.textContent = post.activeLanes + '/32w · ' + post.registers + 'r · occ ' + post.occupancyPct + '%';
              facts.innerHTML = '<span class="fc ' + (isBad(bn.primary) ? 'stale' : 'ok') + '">[' + esc(bn.primary) + ']</span><span class="fc">AI ' + bn.arithIntensity + '</span><span class="fc">smem ' + post.smemBytes + 'B</span>';
              aliasBtn.style.display = 'none';
              asmBtn.style.display = 'inline-block';
              asmBtn.classList.toggle('on', showAsm);
              asmBox.classList.toggle('open', showAsm);
              if (showAsm) asmBox.textContent = (post.ptxAsm || post.hotLoopAsm || []).join('\\n');
            } else {
              const bn = post.bottleneck || { primary: 'mem-bw', arithIntensity: 0 };
              const lanes = (post.guardBranches > 0 && overlap) ? 1 : post.lanes;
              hdr.textContent = lanes + '× (' + (lanes * 32) + 'b) · ' + post.vecCode + (post.vecReason ? ':' + post.vecReason : '');
              facts.innerHTML = '<span class="fc ' + (isBad(bn.primary) ? 'stale' : 'ok') + '">[' + esc(bn.primary) + ']</span><span class="fc">AI ' + bn.arithIntensity + '</span><span class="fc">POST:' + post.stepBytes + 'B u×' + post.unroll + (post.guardBranches > 0 ? ' g×' + post.guardBranches : '') + '</span>';
              aliasBtn.style.display = post.guardBranches > 0 ? 'inline-block' : 'none';
              aliasBtn.classList.toggle('cta', overlap);
              aliasBtn.textContent = overlap ? 'alias:ON' : 'alias';
              asmBtn.style.display = 'inline-block';
              asmBtn.classList.toggle('on', showAsm);
              asmBox.classList.toggle('open', showAsm);
              if (showAsm) asmBox.textContent = [...(post.hotLoopAsm || []), ...(post.epilogueAsm && post.epilogueAsm.length ? ['; epilogue', ...post.epilogueAsm] : [])].join('\\n');
            }
          }

          window.addEventListener('message', e => {
            if (e.data && e.data.type === 'state') {
              curProfile = e.data.profile || curProfile;
              const prevId = curState ? curState.id : null;
              curState = e.data.state;
              if (!curState || curState.id !== prevId) { simT = 0; overlap = false; }
              syncUi();
              if (curState && !raf) { lastT = 0; lastD = 0; raf = requestAnimationFrame(tick); }
            }
          });
          function tick(ts) {
            if (!curState || document.hidden) { raf = null; return; }
            if (!lastT) lastT = ts;
            simT += Math.min(0.06, (ts - lastT) / 1000); lastT = ts;
            if (ts - lastD >= 33) {
              lastD = ts;
              window.MouseLensScope.drawMicroScope(cv, { ...curState, overlap }, simT);
            }
            raf = requestAnimationFrame(tick);
          }
        </script>
      </body></html>`;
      view.webview.onDidReceiveMessage(msg => {
        if (!msg) return;
        if (msg.type === 'compile') vscode.commands.executeCommand('mouselens.compileCurrent');
        if (msg.type === 'toggleProfile') vscode.commands.executeCommand('mouselens.toggleProfile');
      });
      pushToScopeWebview(vscode.window.activeTextEditor);
    }
  });

  // 3. Commands: Compile Current File & Toggle CPU Profile
  async function compileEditor(ed) {
    if (!ed || !isSupportedDoc(ed.document)) return;
    const cfg = getConfig();
    const fileName = path.basename(ed.document.fileName || 'file.cpp');
    const text = ed.document.getText();
    const t0 = Date.now();
    try {
      const ir = core.analyzePost(text, {
        fileName,
        cudaArch: cfg.cudaArch,
        msvcPath: cfg.msvcPath,
        nvccPath: cfg.nvccPath
      });
      docCache.set(ed.document.uri.toString(), { pre: core.analyzePre(text, { fileName }), compiledIr: ir });
      updateDecorations(ed);
      pushToScopeWebview(ed);
      const elapsed = Date.now() - t0;
      const label = ir.targetKind === 'gpu' ? `CUDA ${ir.profiles[0]}` : activeProfile;
      output.appendLine(`[${new Date().toISOString()}] Compiled ${fileName} (${ir.loops.length} ${ir.targetKind === 'gpu' ? 'kernels' : 'loops'}, ${label}) in ${elapsed}ms [${runtime.mode}]`);
      vscode.window.setStatusBarMessage(`mouselens: compiled ${ir.loops.length} ${ir.targetKind === 'gpu' ? 'kernels' : 'loops'} (${label}, ${elapsed}ms)`, 3500);
    } catch (err) {
      const msg = String(err.message || err);
      output.appendLine(`[${new Date().toISOString()}] ERROR (${fileName}): ${msg}`);
      vscode.window.showErrorMessage(`mouselens compile error: ${msg.slice(0, 200)}`);
    }
  }

  const compileCmd = vscode.commands.registerCommand('mouselens.compileCurrent', async () => {
    await compileEditor(vscode.window.activeTextEditor);
  });

  const toggleCmd = vscode.commands.registerCommand('mouselens.toggleProfile', () => {
    activeProfile = activeProfile === 'precise' ? 'fast' : 'precise';
    const ed = vscode.window.activeTextEditor;
    if (ed) { updateDecorations(ed); pushToScopeWebview(ed); }
    vscode.window.setStatusBarMessage(`mouselens profile: /fp:${activeProfile}`, 2500);
  });

  // Live 0ms PRE updates on edit, optional auto-compile on save, & cursor tracking
  const editDisp = vscode.workspace.onDidChangeTextDocument(ev => {
    refreshPre(ev.document);
    const ed = vscode.window.activeTextEditor;
    if (ed && ed.document === ev.document) { updateDecorations(ed); pushToScopeWebview(ed); }
  });
  const saveDisp = vscode.workspace.onDidSaveTextDocument(async doc => {
    if (!getConfig().autoCompileOnSave || !isSupportedDoc(doc)) return;
    const ed = vscode.window.activeTextEditor;
    if (ed && ed.document === doc) await compileEditor(ed);
  });
  const selDisp = vscode.window.onDidChangeTextEditorSelection(ev => pushToScopeWebview(ev.textEditor));
  const actDisp = vscode.window.onDidChangeActiveTextEditor(ed => {
    if (ed) { refreshPre(ed.document); updateDecorations(ed); pushToScopeWebview(ed); }
  });

  if (vscode.window.activeTextEditor) {
    refreshPre(vscode.window.activeTextEditor.document);
    updateDecorations(vscode.window.activeTextEditor);
  }

  context.subscriptions.push(
    output, hoverDisp, webviewDisp, compileCmd, toggleCmd, editDisp, saveDisp, selDisp, actDisp, okDeco, warnDeco, preDeco
  );
}

function deactivate() {}

module.exports = { activate, deactivate, resolveRuntimePaths };
