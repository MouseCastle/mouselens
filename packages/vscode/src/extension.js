/**
 * mouselens VS Code Extension (`packages/vscode/src/extension.js`)
 * Thin IDE adapter over `packages/core` and `packages/viz`:
 *   1. Live PRE inline decorations on every C/C++ loop (0ms on edit)
 *   2. HoverProvider with zero-JS Animated SVG Data URI + [Compile] command link
 *   3. Cursor-synced WebviewView running shared `packages/viz/micro-scope.js` (30fps, 0% idle CPU)
 */
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const vscode = require('vscode');

const CORE_URL = pathToFileURL(path.resolve(__dirname, '../../core/index.mjs')).href;
const SVG_URL = pathToFileURL(path.resolve(__dirname, '../../viz/micro-svg.mjs')).href;
const VIZ_JS_PATH = path.resolve(__dirname, '../../viz/micro-scope.js');

async function activate(context) {
  const core = await import(CORE_URL);
  const svgViz = await import(SVG_URL);

  let activeProfile = 'precise';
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

  function isCppDoc(doc) {
    return doc && (doc.languageId === 'cpp' || doc.languageId === 'c');
  }

  function refreshPre(doc) {
    if (!isCppDoc(doc)) return null;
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
    return {
      id: loop.id,
      loop,
      pre: loop.preCompile,
      post: compiled ? compiled.postCompile[activeProfile] : null,
      dirty
    };
  }

  function findLoopAtLine(doc, line1Based) {
    const entry = docCache.get(doc.uri.toString()) || refreshPre(doc);
    if (!entry || !entry.pre) return null;
    const found = entry.pre.loops.find(l => line1Based >= l.source.loopLines[0] && line1Based <= l.source.loopLines[1]);
    return found ? resolveLoopState(entry, found) : null;
  }

  function updateDecorations(editor) {
    if (!editor || !isCppDoc(editor.document)) return;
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
      } else if (st.post.lanes >= 8) {
        okRanges.push({
          range,
          renderOptions: { after: { contentText: `⚡ ${st.post.lanes}× · ${st.post.stepBytes}B · ${st.post.vecCode}` } }
        });
      } else {
        warnRanges.push({
          range,
          renderOptions: { after: { contentText: `⚠ ${st.post.lanes}× · ${st.post.stepBytes}B · ${st.post.vecCode}${st.post.vecReason ? ':' + st.post.vecReason : ''}` } }
        });
      }
    }
    editor.setDecorations(okDeco, okRanges);
    editor.setDecorations(warnDeco, warnRanges);
    editor.setDecorations(preDeco, preRanges);
  }

  function pushToScopeWebview(editor) {
    if (!scopeWebview || !editor || !isCppDoc(editor.document)) return;
    const ln = editor.selection.active.line + 1;
    const st = findLoopAtLine(editor.document, ln);
    scopeWebview.postMessage({ type: 'state', profile: activeProfile, state: st });
  }

  // 1. Hover Provider (Zero-JS Animated SVG Data URI + Clickable Compile Link)
  const hoverDisp = vscode.languages.registerHoverProvider(['c', 'cpp'], {
    provideHover(doc, pos) {
      const st = findLoopAtLine(doc, pos.line + 1);
      if (!st) return null;
      const isDark = vscode.window.activeColorTheme.kind === vscode.ColorThemeKind.Dark;
      const uri = svgViz.renderHoverSvgDataUri({ pre: st.pre, post: st.post, dirty: st.dirty, dark: isDark });

      const md = new vscode.MarkdownString();
      md.isTrusted = true;
      md.supportHtml = true;
      const preChip = `\`PRE: ${st.pre.shape} · s${st.pre.strideElems} (${st.pre.strideBytes}B) · ${st.pre.dependency}\``;
      const postChip = st.dirty || !st.post
        ? `\`POST: stale\` · [⚡ Compile](command:mouselens.compileCurrent)`
        : `\`POST: ${st.post.lanes}× (${st.post.regBits}b) · ${st.post.stepBytes}B · ${st.post.vecCode}${st.post.vecReason ? ':' + st.post.vecReason : ''}\` · [/${activeProfile === 'fast' ? 'fp:precise' : 'fp:fast'}](command:mouselens.toggleProfile)`;

      md.appendMarkdown(`**mouselens** · ${preChip}  \n${postChip}\n\n![mouselens scope](${uri})`);
      return new vscode.Hover(md);
    }
  });

  // 2. Side WebviewView Provider (Full 30fps Shared Canvas)
  const webviewDisp = vscode.window.registerWebviewViewProvider('mouselens.scopeView', {
    resolveWebviewView(view) {
      scopeWebview = view.webview;
      view.webview.options = { enableScripts: true };
      const vizJs = fs.readFileSync(VIZ_JS_PATH, 'utf8').replace(/<\/script/gi, '<\\/script');
      view.webview.html = `<!DOCTYPE html><html><head><meta charset="UTF-8"/><style>
        :root { --soft:#F1F5F9; --muted:#64748B; --hair:#E2E8F0; --border:#CBD5E1; --navy:#13294B; --blue:#0B6E99; --blue-fill:#EDF6FB; --teal:#0F766E; --teal-fill:#ECF7F5; --plum:#5B4B8A; --plum-fill:#F3F1FA; --orange:#C2590A; --orange-fill:#FDF3EA; }
        body.vscode-dark { --soft:#1E293B; --muted:#94A3B8; --hair:#1E293B; --border:#334155; --navy:#E2E8F0; --blue:#38BDF8; --blue-fill:rgba(56,189,248,0.14); --teal:#2DD4BF; --teal-fill:rgba(45,212,191,0.14); --plum:#A78BFA; --plum-fill:rgba(167,139,250,0.15); --orange:#FB923C; --orange-fill:rgba(251,146,60,0.15); }
        body { margin:0; padding:8px; font:11px/1.4 ui-monospace,Consolas,monospace; color:var(--vscode-foreground); }
        .row { display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px; }
        button { border:1px solid var(--border); background:transparent; color:inherit; font:700 10px ui-monospace,monospace; padding:3px 7px; border-radius:4px; cursor:pointer; }
        canvas { width:100%; max-width:372px; height:118px; display:block; }
      </style></head><body>
        <div class="row"><span id="hdr">Place cursor in a C/C++ loop</span><button id="cBtn">⚡ Compile</button></div>
        <canvas id="cv" width="372" height="118"></canvas>
        <script>${vizJs}</script>
        <script>
          const vscodeApi = acquireVsCodeApi();
          const cv = document.getElementById('cv');
          const hdr = document.getElementById('hdr');
          let curState = null, raf = null, simT = 0, lastT = 0, lastD = 0;
          document.getElementById('cBtn').addEventListener('click', () => vscodeApi.postMessage({ type: 'compile' }));
          window.addEventListener('message', e => {
            if (e.data && e.data.type === 'state') {
              curState = e.data.state;
              simT = 0;
              hdr.textContent = curState ? (curState.dirty ? 'PRE · ' + curState.pre.shape + ' s' + curState.pre.strideElems + ' (compile)' : curState.post.lanes + '× · ' + curState.post.stepBytes + 'B · ' + curState.post.vecCode) : 'No loop at cursor';
              if (curState && !raf) { lastT = 0; lastD = 0; raf = requestAnimationFrame(tick); }
            }
          });
          function tick(ts) {
            if (!curState || document.hidden) { raf = null; return; }
            if (!lastT) lastT = ts;
            simT += Math.min(0.06, (ts - lastT) / 1000); lastT = ts;
            if (ts - lastD >= 33) { lastD = ts; window.MouseLensScope.drawMicroScope(cv, curState, simT); }
            raf = requestAnimationFrame(tick);
          }
        </script>
      </body></html>`;
      view.webview.onDidReceiveMessage(msg => {
        if (msg && msg.type === 'compile') vscode.commands.executeCommand('mouselens.compileCurrent');
      });
      pushToScopeWebview(vscode.window.activeTextEditor);
    }
  });

  // 3. Commands: Compile Current File & Toggle Profile
  const compileCmd = vscode.commands.registerCommand('mouselens.compileCurrent', async () => {
    const ed = vscode.window.activeTextEditor;
    if (!ed || !isCppDoc(ed.document)) return;
    try {
      const ir = core.analyzePost(ed.document.getText(), { fileName: path.basename(ed.document.fileName || 'file.cpp') });
      docCache.set(ed.document.uri.toString(), { pre: core.analyzePre(ed.document.getText()), compiledIr: ir });
      updateDecorations(ed);
      pushToScopeWebview(ed);
      vscode.window.setStatusBarMessage(`mouselens: compiled ${ir.loops.length} loops (${activeProfile})`, 3000);
    } catch (err) {
      vscode.window.showErrorMessage(`mouselens compile error: ${String(err.message || err).slice(0, 180)}`);
    }
  });

  const toggleCmd = vscode.commands.registerCommand('mouselens.toggleProfile', () => {
    activeProfile = activeProfile === 'precise' ? 'fast' : 'precise';
    const ed = vscode.window.activeTextEditor;
    if (ed) { updateDecorations(ed); pushToScopeWebview(ed); }
    vscode.window.setStatusBarMessage(`mouselens profile: /fp:${activeProfile}`, 2500);
  });

  // Live 0ms PRE updates on edit & cursor tracking
  const editDisp = vscode.workspace.onDidChangeTextDocument(ev => {
    refreshPre(ev.document);
    const ed = vscode.window.activeTextEditor;
    if (ed && ed.document === ev.document) { updateDecorations(ed); pushToScopeWebview(ed); }
  });
  const selDisp = vscode.window.onDidChangeTextEditorSelection(ev => pushToScopeWebview(ev.textEditor));
  const actDisp = vscode.window.onDidChangeActiveTextEditor(ed => {
    if (ed) { refreshPre(ed.document); updateDecorations(ed); pushToScopeWebview(ed); }
  });

  if (vscode.window.activeTextEditor) {
    refreshPre(vscode.window.activeTextEditor.document);
    updateDecorations(vscode.window.activeTextEditor);
  }

  context.subscriptions.push(hoverDisp, webviewDisp, compileCmd, toggleCmd, editDisp, selDisp, actDisp, okDeco, warnDeco, preDeco);
}

function deactivate() {}

module.exports = { activate, deactivate };
