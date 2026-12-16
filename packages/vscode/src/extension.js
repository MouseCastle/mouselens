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

/**
 * Single source of truth for effective loops in an editor document:
 *   1. Always starts from `entry.pre.loops` (guarantees 0ms line tracking & `loopHash` dirty detection).
 *   2. Merges `syntheticFromRemark: true` loops from `entry.compiledIr.loops` only when they do not
 *      overlap `entry.pre.loops` AND the current document line still matches the remark snippet.
 */
function getEffectiveLoops(entry, docText = null) {
  if (!entry || !entry.pre) return [];
  const preLoops = Array.isArray(entry.pre.loops) ? entry.pre.loops : [];
  if (!entry.compiledIr || !Array.isArray(entry.compiledIr.loops)) return preLoops;

  const srcText = docText !== null ? String(docText) : String(entry.pre.sourceCode || '');
  const srcLines = srcText.replace(/\r\n/g, '\n').split('\n');
  const merged = [...preLoops];

  for (const cl of entry.compiledIr.loops) {
    if (!cl || !cl.syntheticFromRemark) continue;
    const [sStart, sEnd] = cl.source?.loopLines || [0, 0];
    const overlapsPre = preLoops.some(pl => {
      const [pStart, pEnd] = pl.source?.loopLines || [0, 0];
      return sStart <= pEnd && sEnd >= pStart;
    });
    if (overlapsPre) continue;

    const curLineText = (srcLines[(cl.source?.innerLoopLine || 1) - 1] || '').trim();
    const expectedSnippet = String(cl.source?.snippet || '').trim();
    if (expectedSnippet && curLineText !== expectedSnippet) continue;

    merged.push(cl);
  }
  return merged;
}

function resolveLoopStateFor(entry, loop, { activeProfile = 'precise', cudaArch = 'sm_86', core = null } = {}) {
  const compiled = entry.compiledIr
    ? entry.compiledIr.loops.find(l => l.id === loop.id || (l.fnName === loop.fnName && l.loopIndex === loop.loopIndex))
    : null;
  const dirty = !compiled
    || compiled.loopHash !== loop.loopHash
    || compiled.sourceHash !== loop.sourceHash
    || (compiled.source?.innerLoopLine !== loop.source?.innerLoopLine);
  const targetKind = loop.targetKind || (entry.pre && entry.pre.targetKind) || 'cpu';
  let post = null;
  if (compiled && compiled.postCompile) {
    post = targetKind === 'gpu'
      ? compiled.postCompile[Object.keys(compiled.postCompile)[0]]
      : compiled.postCompile[activeProfile];
  }
  let delta = null;
  if (core && entry.baselineIr && post && !dirty) {
    const baseLoop = core.findMatchingBaselineLoop(entry.baselineIr, loop);
    const basePost = baseLoop && baseLoop.postCompile
      ? (targetKind === 'gpu'
        ? baseLoop.postCompile[Object.keys(baseLoop.postCompile)[0]]
        : baseLoop.postCompile[activeProfile])
      : null;
    if (basePost) delta = core.computePostDelta(basePost, post, targetKind);
  }
  return {
    id: loop.id,
    targetKind,
    loop,
    pre: loop.preCompile,
    post,
    delta,
    hasBaseline: Boolean(entry.baselineIr),
    dirty,
    gpuArch: (entry.compiledIr && entry.compiledIr.targetKind === 'gpu' && entry.compiledIr.profiles[0]) || cudaArch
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
      compiler: String(cfg.get('compiler', 'auto') || 'auto').trim(),
      msvcPath: String(cfg.get('msvcPath', '') || '').trim(),
      clangPath: String(cfg.get('clangPath', '') || '').trim(),
      gccPath: String(cfg.get('gccPath', '') || '').trim(),
      nvccPath: String(cfg.get('nvccPath', '') || '').trim(),
      compileCommandsPath: String(cfg.get('compileCommandsPath', '') || '').trim(),
      autoCompileOnSave: Boolean(cfg.get('autoCompileOnSave', false)),
      showPhaseBadges: Boolean(cfg.get('showPhaseBadges', true))
    };
  }

  let activeProfile = getConfig().defaultCpuProfile;
  let showPhaseBadgesOverride = null;
  // Per-document state: { pre, compiledIr, baselineIr }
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
  const critDeco = vscode.window.createTextEditorDecorationType({
    after: { margin: '0 0 0 16px', color: '#DC2626', fontWeight: '700' }
  });
  const offCritDeco = vscode.window.createTextEditorDecorationType({
    after: { margin: '0 0 0 16px', color: '#94A3B8', fontStyle: 'italic' }
  });
  const phaseDeco = vscode.window.createTextEditorDecorationType({
    after: { margin: '0 0 0 14px', color: '#64748B', fontStyle: 'italic' }
  });
  const phaseWarnDeco = vscode.window.createTextEditorDecorationType({
    after: { margin: '0 0 0 14px', color: '#D97706', fontWeight: '600' }
  });

  // Workspace overlay cache: workspaceRoot -> loaded overlay object
  const overlayCache = new Map();

  function getOverlayForDoc(doc) {
    if (!doc) return null;
    const ws = vscode.workspace.getWorkspaceFolder(doc.uri);
    const root = ws ? ws.uri.fsPath : null;
    if (!root) return null;
    if (!overlayCache.has(root)) {
      const p = core.findOverlayFile(root);
      overlayCache.set(root, p ? core.loadOverlay(p) : null);
    }
    return { overlay: overlayCache.get(root), root };
  }

  function isPythonDoc(doc) {
    if (!doc) return false;
    return doc.languageId === 'python' || /\.py$/i.test(doc.fileName || '');
  }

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
    const prev = docCache.get(key) || { pre: null, compiledIr: null, baselineIr: null };
    const pre = core.analyzePre(doc.getText(), { fileName: path.basename(doc.fileName || 'file.cpp') });
    const next = { pre, compiledIr: prev.compiledIr, baselineIr: prev.baselineIr };
    docCache.set(key, next);
    return next;
  }

  function resolveLoopState(entry, loop) {
    return resolveLoopStateFor(entry, loop, {
      activeProfile,
      cudaArch: getConfig().cudaArch,
      core
    });
  }

  function findLoopAtLine(doc, line1Based) {
    const entry = docCache.get(doc.uri.toString()) || refreshPre(doc);
    if (!entry || !entry.pre) return null;
    const loops = getEffectiveLoops(entry, doc.getText());
    const found = loops.find(l => line1Based >= l.source.loopLines[0] && line1Based <= l.source.loopLines[1]);
    return found ? resolveLoopState(entry, found) : null;
  }

  function updateDecorations(editor) {
    if (!editor) return;
    const okRanges = [], warnRanges = [], preRanges = [], critRanges = [], offCritRanges = [], phaseRanges = [], phaseWarnRanges = [];
    const ovCtx = getOverlayForDoc(editor.document);
    const overlay = ovCtx ? ovCtx.overlay : null;
    const wsRoot = ovCtx ? ovCtx.root : null;

    if (isPythonDoc(editor.document)) {
      if (overlay) {
        const entries = core.getOverlayEntriesForFile(overlay, editor.document.fileName, wsRoot);
        for (const e of entries) {
          const lnIdx = Math.max(0, Math.min(e.line - 1, editor.document.lineCount - 1));
          const lineLen = editor.document.lineAt(lnIdx).text.length;
          const range = new vscode.Range(lnIdx, lineLen, lnIdx, lineLen);
          (e.critical ? critRanges : offCritRanges).push({
            range,
            renderOptions: { after: { contentText: core.formatOverlayBadge(e) } }
          });
        }
      }
      editor.setDecorations(okDeco, okRanges);
      editor.setDecorations(warnDeco, warnRanges);
      editor.setDecorations(preDeco, preRanges);
      editor.setDecorations(critDeco, critRanges);
      editor.setDecorations(offCritDeco, offCritRanges);
      editor.setDecorations(phaseDeco, phaseRanges);
      editor.setDecorations(phaseWarnDeco, phaseWarnRanges);
      return;
    }

    if (!isSupportedDoc(editor.document)) return;
    const entry = docCache.get(editor.document.uri.toString()) || refreshPre(editor.document);
    if (!entry || !entry.pre) return;

    const decoratedLines = new Set();
    const loopsToRender = getEffectiveLoops(entry, editor.document.getText());
    for (const loop of loopsToRender) {
      const st = resolveLoopState(entry, loop);
      const lnIdx = Math.max(0, Math.min(loop.source.innerLoopLine - 1, editor.document.lineCount - 1));
      decoratedLines.add(lnIdx + 1);
      const lineLen = editor.document.lineAt(lnIdx).text.length;
      const range = new vscode.Range(lnIdx, lineLen, lnIdx, lineLen);
      const ov = overlay ? core.matchOverlayForLine(overlay, editor.document.fileName, lnIdx + 1, wsRoot) : null;

      if (ov && !ov.critical) {
        offCritRanges.push({ range, renderOptions: { after: { contentText: core.formatOverlayBadge(ov) } } });
      } else if (st.dirty || !st.post) {
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        preRanges.push({
          range,
          renderOptions: { after: { contentText: `${ovPrefix}✎ PRE · ${st.pre.shape} · s${st.pre.strideElems} · compile` } }
        });
      } else if (st.delta && st.delta.status !== 'unchanged') {
        const isReg = st.delta.status === 'regressed';
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        (isReg ? warnRanges : okRanges).push({ range, renderOptions: { after: { contentText: `${ovPrefix}${st.delta.inlineBadge}` } } });
      } else if (st.targetKind === 'gpu') {
        const bn = st.post.bottleneck ? st.post.bottleneck.primary : 'mem-bw';
        const pinTag = st.hasBaseline ? ' · 📌' : '';
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        const txt = `${ovPrefix}${isBadBottleneck(bn) ? '⚠' : '⚡'} ${st.post.activeLanes}/32w · ${st.post.registers}r · [${bn}]${pinTag}`;
        (ov ? critRanges : (isBadBottleneck(bn) ? warnRanges : okRanges)).push({ range, renderOptions: { after: { contentText: txt } } });
      } else {
        const bn = st.post.bottleneck ? st.post.bottleneck.primary : '';
        const bad = st.post.lanes < 8 || isBadBottleneck(bn);
        const pinTag = st.hasBaseline ? ' · 📌' : '';
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        const txt = bad
          ? `${ovPrefix}⚠ ${st.post.lanes}× · ${st.post.stepBytes}B · ${st.post.vecCode}${st.post.vecReason ? ':' + st.post.vecReason : ''} · [${bn}]${pinTag}`
          : `${ovPrefix}⚡ ${st.post.lanes}× · ${st.post.stepBytes}B · ${st.post.vecCode} · [${bn}]${pinTag}`;
        (ov ? critRanges : (bad ? warnRanges : okRanges)).push({ range, renderOptions: { after: { contentText: txt } } });
      }
    }

      if (overlay) {
      const extra = core.getOverlayEntriesForFile(overlay, editor.document.fileName, wsRoot);
      for (const e of extra) {
        if (decoratedLines.has(e.line)) continue;
        const lnIdx = Math.max(0, Math.min(e.line - 1, editor.document.lineCount - 1));
        decoratedLines.add(lnIdx + 1);
        const lineLen = editor.document.lineAt(lnIdx).text.length;
        const range = new vscode.Range(lnIdx, lineLen, lnIdx, lineLen);
        (e.critical ? critRanges : offCritRanges).push({
          range,
          renderOptions: { after: { contentText: core.formatOverlayBadge(e) } }
        });
      }
    }

    const showPhases = showPhaseBadgesOverride !== null ? showPhaseBadgesOverride : getConfig().showPhaseBadges;
    if (showPhases) {
      for (const loop of loopsToRender) {
        const phases = Array.isArray(loop.phases) ? loop.phases : [];
        for (const ph of phases) {
          if (decoratedLines.has(ph.line)) continue;
          const lnIdx = Math.max(0, Math.min(ph.line - 1, editor.document.lineCount - 1));
          decoratedLines.add(lnIdx + 1);
          const lineLen = editor.document.lineAt(lnIdx).text.length;
          const range = new vscode.Range(lnIdx, lineLen, lnIdx, lineLen);
          const text = `[${ph.role}] ${ph.label.replace(new RegExp(`^${ph.role}\\s*·\\s*`), '')}`;
          (ph.warn ? phaseWarnRanges : phaseRanges).push({
            range,
            renderOptions: { after: { contentText: text } }
          });
        }
      }
    }

    editor.setDecorations(okDeco, okRanges);
    editor.setDecorations(warnDeco, warnRanges);
    editor.setDecorations(preDeco, preRanges);
    editor.setDecorations(critDeco, critRanges);
    editor.setDecorations(offCritDeco, offCritRanges);
    editor.setDecorations(phaseDeco, phaseRanges);
    editor.setDecorations(phaseWarnDeco, phaseWarnRanges);
  }

  function pushToScopeWebview(editor) {
    if (!scopeWebview || !editor || !isSupportedDoc(editor.document)) return;
    const ln = editor.selection.active.line + 1;
    const st = findLoopAtLine(editor.document, ln);
    scopeWebview.postMessage({ type: 'state', profile: activeProfile, cursorLine: ln, state: st });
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

        const deltaChip = st.delta ? `  \n\`${st.delta.inlineBadge}\` · [Clear Baseline](command:mouselens.clearBaseline)` : (st.post && !st.dirty ? ` · [📌 Pin Baseline](command:mouselens.pinBaseline)` : '');
        const fixes = core.computeFixHints({ pre: st.pre, post: st.post, targetKind: st.targetKind });
        const fixLine = fixes.length > 0 ? `  \n**Fix:** \`${fixes[0].short}\`` : '';
        md.appendMarkdown(`**mouselens** · ${preChip}  \n${postChip}${deltaChip}${fixLine}\n\n![mouselens scope](${uri})`);
        return new vscode.Hover(md);
      }
    }
  );

  // 1b. Deterministic Quick Fix CodeActions (1-click shared padding, launch_bounds, profile toggle)
  const codeActionDisp = vscode.languages.registerCodeActionsProvider(
    [{ language: 'c' }, { language: 'cpp' }, { language: 'cuda-cpp' }, { pattern: '**/*.{cu,cuh}' }],
    {
      provideCodeActions(doc, range) {
        const st = findLoopAtLine(doc, range.start.line + 1);
        if (!st) return [];
        const fixes = core.computeFixHints({ pre: st.pre, post: st.post, targetKind: st.targetKind });
        const actions = [];
        for (const f of fixes) {
          if (f.editKind === 'pad-shared') {
            const [sLine, eLine] = st.loop.source.loopLines;
            for (let ln = sLine - 1; ln < Math.min(eLine, doc.lineCount); ln++) {
              const lineText = doc.lineAt(ln).text;
              const re = new RegExp(`(__shared__\\s+(?:float|double|int)\\s+[A-Za-z_]\\w*\\s*\\[\\s*\\d+\\s*\\]\\s*\\[\\s*)(${f.fromCols})(\\s*\\])`);
              const m = lineText.match(re);
              if (m) {
                const action = new vscode.CodeAction(`mouselens: ${f.title}`, vscode.CodeActionKind.QuickFix);
                const edit = new vscode.WorkspaceEdit();
                const colStart = lineText.indexOf(m[0]) + m[1].length;
                edit.replace(doc.uri, new vscode.Range(ln, colStart, ln, colStart + m[2].length), String(f.toCols));
                action.edit = edit;
                action.isPreferred = true;
                actions.push(action);
                break;
              }
            }
          } else if (f.editKind === 'launch-bounds') {
            const ln = Math.max(0, st.loop.source.loopLines[0] - 1);
            const lineText = doc.lineAt(ln).text;
            const m = lineText.match(/(__global__\s+)(void\b)/);
            if (m && !lineText.includes('__launch_bounds__')) {
              const action = new vscode.CodeAction(`mouselens: ${f.title}`, vscode.CodeActionKind.QuickFix);
              const edit = new vscode.WorkspaceEdit();
              const pos = lineText.indexOf(m[0]) + m[1].length;
              edit.insert(doc.uri, new vscode.Position(ln, pos), '__launch_bounds__(256, 2) ');
              action.edit = edit;
              actions.push(action);
            }
          } else if (f.command) {
            const action = new vscode.CodeAction(`mouselens: ${f.title}`, vscode.CodeActionKind.QuickFix);
            action.command = { command: f.command, title: f.title };
            actions.push(action);
          }
        }
        return actions;
      }
    },
    { providedCodeActionKinds: [vscode.CodeActionKind.QuickFix] }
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
        pre.asm { display:none; margin:8px 0 0; padding:6px 8px; background:var(--soft); border:1px solid var(--hair); border-radius:5px; font:10px/1.42 ui-monospace,monospace; overflow:auto; max-height:190px; }
        pre.asm.open { display:block; }
        .asm-row { display:flex; gap:6px; padding:0 3px; border-radius:2px; }
        .asm-row.hl { background:var(--blue-fill); color:var(--blue); font-weight:700; }
        .asm-ln { color:var(--muted); min-width:28px; user-select:none; }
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
          let curState = null, curProfile = 'precise', curLine = 0, showAsm = false, overlap = false;
          let raf = null, simT = 0, lastT = 0, lastD = 0;

          function renderAsmBox(post) {
            if (!showAsm || !post) return;
            const mapped = Array.isArray(post.asmLines) && post.asmLines.length > 0 ? post.asmLines : null;
            if (mapped) {
              asmBox.innerHTML = mapped.map(item => {
                const isHl = curLine > 0 && item.srcLine === curLine;
                const lnTag = item.srcLine ? ('L' + item.srcLine) : '';
                return '<div class="asm-row' + (isHl ? ' hl' : '') + '"><span class="asm-ln">' + esc(lnTag) + '</span><span>' + esc(item.text) + '</span></div>';
              }).join('');
              const firstHl = asmBox.querySelector('.asm-row.hl');
              if (firstHl) firstHl.scrollIntoView({ block: 'nearest' });
              return;
            }
            const raw = post.ptxAsm || post.hotLoopAsm || [];
            const ep = post.epilogueAsm && post.epilogueAsm.length ? ['; epilogue', ...post.epilogueAsm] : [];
            asmBox.textContent = [...raw, ...ep].join('\\n');
          }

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
              renderAsmBox(post);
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
              renderAsmBox(post);
            }
          }

          window.addEventListener('message', e => {
            if (e.data && e.data.type === 'state') {
              curProfile = e.data.profile || curProfile;
              curLine = e.data.cursorLine || 0;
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

  // 3. Commands: Non-blocking Cancellable Compile Current File & Toggle CPU Profile
  const activeCompiles = new Map();

  async function compileEditor(ed) {
    if (!ed || !isSupportedDoc(ed.document)) return;
    const docKey = ed.document.uri.toString();
    const prevCtrl = activeCompiles.get(docKey);
    if (prevCtrl) prevCtrl.abort();
    const ctrl = new AbortController();
    activeCompiles.set(docKey, ctrl);

    const cfg = getConfig();
    const sourcePath = ed.document.fileName || '';
    const fileName = path.basename(sourcePath || 'file.cpp');
    const wsFolder = vscode.workspace.getWorkspaceFolder(ed.document.uri);
    const workspaceRoot = wsFolder ? wsFolder.uri.fsPath : null;
    const text = ed.document.getText();
    const t0 = Date.now();
    const spinner = vscode.window.setStatusBarMessage(`$(sync~spin) mouselens: compiling ${fileName}...`);
    try {
      const ir = await core.analyzePostAsync(text, {
        fileName,
        sourcePath,
        workspaceRoot,
        compileCommandsPath: cfg.compileCommandsPath,
        compiler: cfg.compiler,
        cudaArch: cfg.cudaArch,
        msvcPath: cfg.msvcPath,
        clangPath: cfg.clangPath,
        gccPath: cfg.gccPath,
        nvccPath: cfg.nvccPath,
        signal: ctrl.signal
      });
      if (ctrl.signal.aborted) return;
      const prev = docCache.get(docKey) || { baselineIr: null };
      const latestText = ed.document.getText();
      docCache.set(docKey, {
        pre: core.analyzePre(latestText, { fileName }),
        compiledIr: ir,
        baselineIr: prev.baselineIr || null
      });
      updateDecorations(ed);
      pushToScopeWebview(ed);
      const elapsed = Date.now() - t0;
      const label = ir.targetKind === 'gpu' ? `CUDA ${ir.profiles[0]}` : `${ir.adapter || 'cpu'}:${activeProfile}`;
      const dbTag = ir.compileCommandsUsed ? (ir.borrowedFromHostTu ? ' [header→host TU]' : ' [compile_commands.json]') : '';
      output.appendLine(`[${new Date().toISOString()}] Compiled ${fileName} (${ir.loops.length} ${ir.targetKind === 'gpu' ? 'kernels' : 'loops'}, ${label}${dbTag}) in ${elapsed}ms [${runtime.mode}]`);
      vscode.window.setStatusBarMessage(`mouselens: compiled ${ir.loops.length} ${ir.targetKind === 'gpu' ? 'kernels' : 'loops'} (${label}${dbTag}, ${elapsed}ms)`, 3500);
    } catch (err) {
      if (core.isAbortError(err)) return;
      const msg = String(err.message || err);
      output.appendLine(`[${new Date().toISOString()}] ERROR (${fileName}): ${msg}`);
      vscode.window.showErrorMessage(`mouselens compile error: ${msg.slice(0, 200)}`);
    } finally {
      spinner.dispose();
      if (activeCompiles.get(docKey) === ctrl) activeCompiles.delete(docKey);
    }
  }

  const compileCmd = vscode.commands.registerCommand('mouselens.compileCurrent', async () => {
    await compileEditor(vscode.window.activeTextEditor);
  });

  const pinBaselineCmd = vscode.commands.registerCommand('mouselens.pinBaseline', async () => {
    const ed = vscode.window.activeTextEditor;
    if (!ed || !isSupportedDoc(ed.document)) return;
    const key = ed.document.uri.toString();
    let entry = docCache.get(key);
    if (!entry || !entry.compiledIr) {
      await compileEditor(ed);
      entry = docCache.get(key);
    }
    if (!entry || !entry.compiledIr) return;
    entry.baselineIr = entry.compiledIr;
    docCache.set(key, entry);
    updateDecorations(ed);
    pushToScopeWebview(ed);
    vscode.window.setStatusBarMessage(`mouselens: 📌 pinned baseline (${entry.compiledIr.loops.length} loops)`, 3000);
  });

  const clearBaselineCmd = vscode.commands.registerCommand('mouselens.clearBaseline', () => {
    const ed = vscode.window.activeTextEditor;
    if (!ed) return;
    const entry = docCache.get(ed.document.uri.toString());
    if (entry) {
      entry.baselineIr = null;
      updateDecorations(ed);
      pushToScopeWebview(ed);
    }
    vscode.window.setStatusBarMessage('mouselens: cleared pinned baseline', 2500);
  });

  const toggleCmd = vscode.commands.registerCommand('mouselens.toggleProfile', () => {
    activeProfile = activeProfile === 'precise' ? 'fast' : 'precise';
    const ed = vscode.window.activeTextEditor;
    if (ed) { updateDecorations(ed); pushToScopeWebview(ed); }
    vscode.window.setStatusBarMessage(`mouselens profile: /fp:${activeProfile}`, 2500);
  });

  const togglePhaseCmd = vscode.commands.registerCommand('mouselens.togglePhaseBadges', () => {
    const cur = showPhaseBadgesOverride !== null ? showPhaseBadgesOverride : getConfig().showPhaseBadges;
    showPhaseBadgesOverride = !cur;
    const ed = vscode.window.activeTextEditor;
    if (ed) updateDecorations(ed);
    vscode.window.setStatusBarMessage(`mouselens phase badges: ${showPhaseBadgesOverride ? 'ON' : 'OFF'}`, 2500);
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

  const overlayWatcher = vscode.workspace.createFileSystemWatcher('**/.mouselens/overlay.json');
  const reloadOverlays = () => {
    overlayCache.clear();
    if (vscode.window.activeTextEditor) updateDecorations(vscode.window.activeTextEditor);
  };
  overlayWatcher.onDidChange(reloadOverlays);
  overlayWatcher.onDidCreate(reloadOverlays);
  overlayWatcher.onDidDelete(reloadOverlays);

  context.subscriptions.push(
    output, hoverDisp, codeActionDisp, webviewDisp, compileCmd, pinBaselineCmd, clearBaselineCmd, toggleCmd, togglePhaseCmd,
    editDisp, saveDisp, selDisp, actDisp, overlayWatcher,
    okDeco, warnDeco, preDeco, critDeco, offCritDeco, phaseDeco, phaseWarnDeco
  );
}

function deactivate() {}

module.exports = { activate, deactivate, resolveRuntimePaths, getEffectiveLoops, resolveLoopStateFor };
