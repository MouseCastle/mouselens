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
const { spawn } = require('node:child_process');
const { pathToFileURL } = require('node:url');

function runGitAsync(args, cwd) {
  return new Promise(resolve => {
    const child = spawn('git', args, { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
    let stdout = '';
    let stderr = '';
    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', d => { stdout += d; });
    child.stderr.on('data', d => { stderr += d; });
    child.on('error', err => resolve({ status: null, stdout, stderr, error: err }));
    child.on('close', code => resolve({ status: code, stdout, stderr, error: null }));
  });
}

async function readGitHeadFileAsync(filePath, cwdHint = null) {
  if (!filePath) return null;
  const cwd = cwdHint || path.dirname(path.resolve(filePath));
  const rootRes = await runGitAsync(['rev-parse', '--show-toplevel'], cwd);
  if (rootRes.error || rootRes.status !== 0) return null;
  const gitRoot = rootRes.stdout.trim();
  if (!gitRoot) return null;
  const rel = path.relative(gitRoot, path.resolve(filePath)).replace(/\\/g, '/');
  if (!rel || rel.startsWith('..')) return null;
  const showRes = await runGitAsync(['show', `HEAD:${rel}`], gitRoot);
  if (showRes.error || showRes.status !== 0) return null;
  return { gitRoot, relPath: rel, content: showRes.stdout };
}

/**
 * Filters line-level role phases according to `mouselens.phaseBadgesMode`:
 *   - 'activeLoopOnly' (default): expands phases ONLY for the loop/kernel containing `cursorLine`.
 *   - 'all': expands phases for all loops/kernels.
 *   - 'warningsOnly': expands only bottleneck-warning phase lines (`ph.warn === true`).
 *   - 'off': returns [].
 */
function filterPhasesForMode(loops, cursorLine = 0, mode = 'activeLoopOnly') {
  if (!Array.isArray(loops) || mode === 'off') return [];
  const out = [];
  for (const loop of loops) {
    const phases = Array.isArray(loop.phases) ? loop.phases : [];
    if (phases.length === 0) continue;
    if (mode === 'activeLoopOnly') {
      const [s, e] = loop.source?.loopLines || [0, 0];
      if (cursorLine >= s && cursorLine <= e) out.push(...phases);
    } else if (mode === 'warningsOnly') {
      out.push(...phases.filter(p => p.warn));
    } else if (mode === 'all') {
      out.push(...phases);
    }
  }
  return out;
}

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
  let basePost = null;
  if (core && entry.baselineIr && post && !dirty) {
    const baseLoop = core.findMatchingBaselineLoop(entry.baselineIr, loop);
    basePost = baseLoop && baseLoop.postCompile
      ? (targetKind === 'gpu'
        ? baseLoop.postCompile[Object.keys(baseLoop.postCompile)[0]]
        : baseLoop.postCompile[activeProfile])
      : null;
    if (basePost) {
      delta = typeof core.computeLoopDelta === 'function'
        ? core.computeLoopDelta(baseLoop, loop, { targetKind, activeProfile, basePost, currPost: post })
        : core.computePostDelta(basePost, post, targetKind);
    }
  }
  const hardware = (entry.compiledIr && entry.compiledIr.hardware) || (entry.pre && entry.pre.hardware) || null;
  return {
    id: loop.id,
    targetKind,
    loop,
    pre: loop.preCompile,
    post,
    basePost,
    hardware,
    delta,
    hasBaseline: Boolean(entry.baselineIr),
    baselineSource: entry.baselineSource || (entry.baselineIr ? 'manual' : null),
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
      showPhaseBadges: Boolean(cfg.get('showPhaseBadges', true)),
      phaseBadgesMode: String(cfg.get('phaseBadgesMode', 'activeLoopOnly') || 'activeLoopOnly'),
      lensDensity: String(cfg.get('lensDensity', 'smart') || 'smart')
    };
  }

  function resolvePhaseMode() {
    if (phaseModeOverride !== null) return phaseModeOverride;
    const cfg = getConfig();
    if (!cfg.showPhaseBadges) return 'off';
    return cfg.phaseBadgesMode || 'activeLoopOnly';
  }

  let activeProfile = getConfig().defaultCpuProfile;
  let phaseModeOverride = null;
  let lastActiveLoopId = null;
  let lastActiveFnKey = null;
  const densityStatusItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  densityStatusItem.tooltip = 'mouselens smart lens density (configure mouselens.lensDensity)';
  // Per-document state: { pre, compiledIr, baselineIr, baselineSource }
  const docCache = new Map();
  const BASELINE_STATE_KEY = 'mouselens.baselines.v1';
  const persistedBaselines = context.workspaceState.get(BASELINE_STATE_KEY, {});

  function saveBaselineToState(docKey, baselineIr, baselineSource) {
    const next = { ...context.workspaceState.get(BASELINE_STATE_KEY, {}) };
    if (baselineIr) next[docKey] = { baselineIr, baselineSource: baselineSource || 'manual' };
    else delete next[docKey];
    context.workspaceState.update(BASELINE_STATE_KEY, next);
  }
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
  const infoDeco = vscode.window.createTextEditorDecorationType({
    after: { margin: '0 0 0 16px', color: '#0B6E99', fontWeight: '500' }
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
    const persisted = persistedBaselines[key] || null;
    const prev = docCache.get(key) || {
      pre: null,
      compiledIr: null,
      baselineIr: persisted ? persisted.baselineIr : null,
      baselineSource: persisted ? persisted.baselineSource : null
    };
    const pre = core.analyzePre(doc.getText(), { fileName: path.basename(doc.fileName || 'file.cpp') });
    const next = { pre, compiledIr: prev.compiledIr, baselineIr: prev.baselineIr, baselineSource: prev.baselineSource };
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
    const okRanges = [], warnRanges = [], preRanges = [], infoRanges = [], critRanges = [], offCritRanges = [], phaseRanges = [], phaseWarnRanges = [];
    const ovCtx = getOverlayForDoc(editor.document);
    const overlay = ovCtx ? ovCtx.overlay : null;
    const wsRoot = ovCtx ? ovCtx.root : null;

    if (isPythonDoc(editor.document)) {
      if (overlay) {
        const entries = core.getOverlayEntriesForFile(overlay, editor.document.fileName, wsRoot, editor.document.getText());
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
      editor.setDecorations(infoDeco, infoRanges);
      editor.setDecorations(critDeco, critRanges);
      editor.setDecorations(offCritDeco, offCritRanges);
      editor.setDecorations(phaseDeco, phaseRanges);
      editor.setDecorations(phaseWarnDeco, phaseWarnRanges);
      return;
    }

    if (!isSupportedDoc(editor.document)) return;
    const entry = docCache.get(editor.document.uri.toString()) || refreshPre(editor.document);
    if (!entry || !entry.pre) return;

    const docText = editor.document.getText();
    const decoratedLines = new Set();
    const allLoops = getEffectiveLoops(entry, docText);
    const cursorLine = editor.selection ? (editor.selection.active.line + 1) : 0;
    const fileOverlayEntries = overlay
      ? core.getOverlayEntriesForFile(overlay, editor.document.fileName, wsRoot, docText)
      : [];
    const deltaById = new Map();
    const filterCandidates = allLoops.map(lp => {
      const stTmp = resolveLoopState(entry, lp);
      if (stTmp.delta) deltaById.set(lp.id, stTmp.delta);
      if (stTmp.post && !stTmp.dirty && !lp.postCompile) {
        const pKey = stTmp.targetKind === 'gpu' ? (stTmp.post.arch || getConfig().cudaArch || 'sm_86') : activeProfile;
        return { ...lp, postCompile: { [pKey]: stTmp.post } };
      }
      return lp;
    });
    const densityCfg = getConfig().lensDensity || 'smart';
    const { visibleLoops: loopsToRender, hiddenCount, totalCount } = core.filterLoopsForDisplay(filterCandidates, {
      mode: densityCfg,
      maxBadges: 14,
      cursorLine,
      overlayEntries: fileOverlayEntries,
      activeProfile,
      deltaById
    });
    if (hiddenCount > 0) {
      densityStatusItem.text = `$(eye) mouselens (${loopsToRender.length}/${totalCount} lenses)`;
      densityStatusItem.show();
    } else {
      densityStatusItem.hide();
    }

    function computeMeasuredUtilFromOverlay(ov) {
      if (!ov) return null;
      if (ov.runtimeUncoalesced) {
        if (ov.measuredSectorsPerReq && ov.measuredSectorsPerReq > 0) {
          return Math.min(1, Math.max(0.03125, 4 / ov.measuredSectorsPerReq));
        }
        return 0.125;
      }
      if (ov.runtimeCacheMiss) {
        return Math.min(0.5, Math.max(0.0625, 1 - Math.min(90, ov.pctTime || 50) / 100));
      }
      return null;
    }

    for (const loop of loopsToRender) {
      const st = resolveLoopState(entry, loop);
      const lnIdx = Math.max(0, Math.min(loop.source.innerLoopLine - 1, editor.document.lineCount - 1));
      decoratedLines.add(lnIdx + 1);
      const lineLen = editor.document.lineAt(lnIdx).text.length;
      const range = new vscode.Range(lnIdx, lineLen, lnIdx, lineLen);
      const ov = overlay ? core.matchOverlayForLine(overlay, editor.document.fileName, lnIdx + 1, wsRoot, docText) : null;
      const rtKind = st.pre?.runtimeStrideKind || st.post?.runtimeStrideKind || 'unit';
      const isRuntimeAmbiguous = rtKind === 'parametric-stride' || rtKind === 'indirect-gather';
      const isRuntimeBranch = st.targetKind === 'gpu' && st.post?.bottleneck?.primary === 'runtime-branch';
      const hasMeasuredRuntime = Boolean(ov && (ov.runtimeUncoalesced || ov.runtimeCacheMiss || ov.runtimeDiverged || (ov.dynamicSmemBytes > 0 && st.post?.hasDynamicSmem)));
      const measuredUtil = computeMeasuredUtilFromOverlay(ov);
      const measuredActiveLanes = (ov && ov.runtimeDiverged && ov.measuredActiveLanes > 0) ? ov.measuredActiveLanes : null;
      const measuredDynOcc = (ov && ov.dynamicSmemBytes > 0 && st.targetKind === 'gpu' && st.post)
        ? core.computeCudaOccupancy({
          arch: st.post.arch || getConfig().cudaArch || 'sm_86',
          registers: st.post.registers || 32,
          staticSmemBytes: st.post.smemBytes || 0,
          dynamicSmemBytes: ov.dynamicSmemBytes
        })
        : null;

      const [loopStart, loopEnd] = loop.source.loopLines || [lnIdx + 1, lnIdx + 1];
      const cursorInLoop = cursorLine >= loopStart && cursorLine <= loopEnd;
      const loopRole = st.pre?.loopRole || 'compute';
      const isObsGuarded = loopRole === 'observability-guarded';
      const isQuietCopy = loopRole === 'data-copy' && !((ov?.pctTime ?? 0) >= 15);
      const isLibcIdiom = Boolean(st.post?.isLibcCopyIdiom);

      if (isObsGuarded) {
        if (cursorInLoop) {
          offCritRanges.push({ range, renderOptions: { after: { contentText: '⚪ [sink:guarded]' } } });
        }
        continue;
      }

      if (ov && !ov.critical && !hasMeasuredRuntime) {
        offCritRanges.push({ range, renderOptions: { after: { contentText: core.formatOverlayBadge(ov) } } });
      } else if (st.dirty || !st.post) {
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        const preTxt = isQuietCopy
          ? `${ovPrefix}ℹ [copy/stage · s${st.pre.strideElems} · compile]`
          : `${ovPrefix}✎ PRE · ${st.pre.shape} · s${st.pre.strideElems} · compile`;
        (isQuietCopy ? infoRanges : preRanges).push({
          range,
          renderOptions: { after: { contentText: preTxt } }
        });
      } else if (isLibcIdiom) {
        const idiomName = String(st.post.vecCode || 'IDIOMS:memcpy').replace(/^IDIOMS:/, '');
        const pinTag = st.hasBaseline ? (st.baselineSource === 'git-head' ? ' · 📌HEAD' : ' · 📌') : '';
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        okRanges.push({
          range,
          renderOptions: { after: { contentText: `${ovPrefix}✓ libc ${idiomName} · [mem-bw]${pinTag}` } }
        });
      } else if (st.delta && st.delta.status !== 'unchanged') {
        const isWarn = st.delta.status === 'regressed' || st.delta.contractStatus === 'verify-contract';
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        (isWarn ? warnRanges : okRanges).push({ range, renderOptions: { after: { contentText: `${ovPrefix}${st.delta.inlineBadge}` } } });
      } else if (isQuietCopy) {
        const pinTag = st.hasBaseline ? (st.baselineSource === 'git-head' ? ' · 📌HEAD' : ' · 📌') : '';
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        const memPct = Math.round(((st.targetKind === 'gpu' ? st.post.sectorUtil : st.post.cacheUtil) ?? 1) * 100);
        const copyTxt = st.targetKind === 'gpu'
          ? `${ovPrefix}ℹ [copy/stage · ${st.post.activeLanes}/32w · mem ${memPct}%]${pinTag}`
          : `${ovPrefix}ℹ [copy/stage · ${st.post.lanes}× · ${st.post.stepBytes}B · mem ${memPct}%]${pinTag}`;
        infoRanges.push({ range, renderOptions: { after: { contentText: copyTxt } } });
      } else if (st.pre.intentionalContract) {
        const pinTag = st.hasBaseline ? (st.baselineSource === 'git-head' ? ' · 📌HEAD' : ' · 📌') : '';
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        const txt = st.targetKind === 'gpu'
          ? `${ovPrefix}ℹ ${st.post.activeLanes}/32w · ${st.post.registers}r · [strided:intentional · mem ${Math.round((st.post.sectorUtil ?? 1) * 100)}%]${pinTag}`
          : `${ovPrefix}ℹ ${st.post.lanes}× · ${st.post.stepBytes}B · [strided:intentional · mem ${Math.round((st.post.cacheUtil ?? 1) * 100)}%]${pinTag}`;
        infoRanges.push({ range, renderOptions: { after: { contentText: txt } } });
      } else if ((isRuntimeAmbiguous || isRuntimeBranch) && !hasMeasuredRuntime) {
        const pinTag = st.hasBaseline ? (st.baselineSource === 'git-head' ? ' · 📌HEAD' : ' · 📌') : '';
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        const sym = st.pre?.strideSymbol || 's';
        const rtTag = isRuntimeBranch
          ? 'runtime-branch'
          : (rtKind === 'indirect-gather' ? `runtime-gather:${sym}` : `runtime-stride:${sym}`);
        const txt = st.targetKind === 'gpu'
          ? `${ovPrefix}? ${st.post.activeLanes}/32w · ${st.post.registers}r · [${rtTag}]${pinTag}`
          : `${ovPrefix}? ${st.post.lanes}× · ${st.post.vecCode} · [${rtTag} · assume s=1|s>1]${pinTag}`;
        infoRanges.push({ range, renderOptions: { after: { contentText: txt } } });
      } else if (st.targetKind === 'gpu') {
        const bn = ov?.runtimeUncoalesced
          ? 'uncoalesced:measured'
          : (ov?.runtimeDiverged ? 'diverged:measured' : (st.post.bottleneck ? st.post.bottleneck.primary : 'mem-bw'));
        const pinTag = st.hasBaseline ? (st.baselineSource === 'git-head' ? ' · 📌HEAD' : ' · 📌') : '';
        const tcTag = st.post.usesTensorCore ? ' · TC' : '';
        const memTag = measuredUtil != null ? ` · mem ${Math.round(measuredUtil * 100)}%` : '';
        const occTag = measuredDynOcc
          ? ` · occ ${measuredDynOcc.occupancyPct}% (${Math.round(measuredDynOcc.totalSmemBytes / 1024)}KB)`
          : (st.post.hasDynamicSmem ? ` · occ ${st.post.occupancyPct}%*` : '');
        const warpTxt = measuredActiveLanes != null ? `${measuredActiveLanes.toFixed(1)}/32w` : `${st.post.activeLanes}/32w`;
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        const txt = `${ovPrefix}${isBadBottleneck(bn) ? '⚠' : '⚡'} ${warpTxt} · ${st.post.registers}r${tcTag}${occTag}${memTag} · [${bn}]${pinTag}`;
        (ov ? critRanges : (isBadBottleneck(bn) ? warnRanges : okRanges)).push({ range, renderOptions: { after: { contentText: txt } } });
      } else {
        const bn = hasMeasuredRuntime ? 'cache-miss:measured' : (st.post.bottleneck ? st.post.bottleneck.primary : '');
        const idealLanes = core.computeIdealLanes(st.hardware, st.pre.elemBytes || 4);
        const bad = hasMeasuredRuntime || st.post.lanes < idealLanes || isBadBottleneck(bn);
        const pinTag = st.hasBaseline ? (st.baselineSource === 'git-head' ? ' · 📌HEAD' : ' · 📌') : '';
        const memTag = measuredUtil != null ? ` · mem ${Math.round(measuredUtil * 100)}%` : '';
        const vl = st.post.versionedLoop;
        const guardTag = (st.post.lanes > 1 && vl && vl.dualLoop && (!st.pre.restrict || (vl.minVectorTripCount || 0) >= st.post.lanes * 2 || vl.aliasGuarded))
          ? ` · [guarded: N≥${vl.minVectorTripCount}${!st.pre.restrict ? ' · alias' : ''}]`
          : '';
        const ovPrefix = ov ? `${core.formatOverlayBadge(ov)} · ` : '';
        const txt = bad
          ? `${ovPrefix}⚠ ${st.post.lanes}× · ${st.post.stepBytes}B · ${st.post.vecCode}${st.post.vecReason ? ':' + st.post.vecReason : ''}${memTag} · [${bn}]${guardTag}${pinTag}`
          : `${ovPrefix}⚡ ${st.post.lanes}× · ${st.post.stepBytes}B · ${st.post.vecCode} · [${bn}]${guardTag}${pinTag}`;
        (ov ? critRanges : (bad ? warnRanges : okRanges)).push({ range, renderOptions: { after: { contentText: txt } } });
      }
    }

    if (overlay) {
      const extra = core.getOverlayEntriesForFile(overlay, editor.document.fileName, wsRoot, docText);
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

    const phaseMode = resolvePhaseMode();
    const activePhases = filterPhasesForMode(loopsToRender, cursorLine, phaseMode);
    for (const ph of activePhases) {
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

    editor.setDecorations(okDeco, okRanges);
    editor.setDecorations(warnDeco, warnRanges);
    editor.setDecorations(preDeco, preRanges);
    editor.setDecorations(infoDeco, infoRanges);
    editor.setDecorations(critDeco, critRanges);
    editor.setDecorations(offCritDeco, offCritRanges);
    editor.setDecorations(phaseDeco, phaseRanges);
    editor.setDecorations(phaseWarnDeco, phaseWarnRanges);
  }

  function resolveOverlayMeasuredUtil(ov) {
    if (!ov) return null;
    if (ov.runtimeUncoalesced) {
      return ov.measuredSectorsPerReq > 0 ? Math.min(1, Math.max(0.03125, 4 / ov.measuredSectorsPerReq)) : 0.125;
    }
    if (ov.runtimeCacheMiss) {
      return Math.min(0.5, Math.max(0.0625, 1 - Math.min(90, ov.pctTime || 50) / 100));
    }
    return null;
  }

  function pushToScopeWebview(editor) {
    if (!scopeWebview || !editor || !isSupportedDoc(editor.document)) return;
    const ln = editor.selection.active.line + 1;
    const st = findLoopAtLine(editor.document, ln);
    let measuredUtil = null;
    let measuredActiveLanes = null;
    let measuredDynamicSmemBytes = null;
    if (st) {
      const ovCtx = getOverlayForDoc(editor.document);
      const ov = ovCtx && ovCtx.overlay
        ? core.matchOverlayForLine(ovCtx.overlay, editor.document.fileName, st.loop?.source?.innerLoopLine || ln, ovCtx.root, editor.document.getText())
        : null;
      measuredUtil = resolveOverlayMeasuredUtil(ov);
      if (ov && ov.runtimeDiverged && ov.measuredActiveLanes > 0) measuredActiveLanes = ov.measuredActiveLanes;
      if (ov && ov.dynamicSmemBytes > 0) measuredDynamicSmemBytes = ov.dynamicSmemBytes;
    }
    scopeWebview.postMessage({
      type: 'state',
      profile: activeProfile,
      cursorLine: ln,
      state: st ? { ...st, measuredUtil, measuredActiveLanes, assumedDynamicSmemBytes: measuredDynamicSmemBytes } : null
    });
  }

  // 1. Hover Provider (C/C++/CUDA + Python Runtime Overlay Hover SVG)
  const hoverDisp = vscode.languages.registerHoverProvider(
    [{ language: 'c' }, { language: 'cpp' }, { language: 'cuda-cpp' }, { language: 'python' }, { pattern: '**/*.{cu,cuh,py}' }],
    {
      provideHover(doc, pos) {
        const isDark = vscode.window.activeColorTheme.kind === vscode.ColorThemeKind.Dark;
        const line1 = pos.line + 1;
        const ovCtx = getOverlayForDoc(doc);
        const ovEntry = ovCtx && ovCtx.overlay
          ? core.matchOverlayForLine(ovCtx.overlay, doc.fileName, line1, ovCtx.root, doc.getText())
          : null;

        if (isPythonDoc(doc)) {
          if (!ovEntry) return null;
          const uri = svgViz.renderOverlayHoverSvgDataUri({
            entry: ovEntry,
            source: ovCtx.overlay.source || 'overlay',
            dark: isDark
          });
          const md = new vscode.MarkdownString();
          md.isTrusted = true;
          md.supportHtml = true;
          md.appendMarkdown(`**mouselens** · \`${core.formatOverlayBadge(ovEntry)}\`  \n![mouselens runtime](${uri})`);
          return new vscode.Hover(md);
        }

        const st = findLoopAtLine(doc, line1);
        if (!st) {
          if (!ovEntry) return null;
          const uri = svgViz.renderOverlayHoverSvgDataUri({
            entry: ovEntry,
            source: ovCtx.overlay.source || 'overlay',
            dark: isDark
          });
          const md = new vscode.MarkdownString();
          md.isTrusted = true;
          md.supportHtml = true;
          md.appendMarkdown(`**mouselens** · \`${core.formatOverlayBadge(ovEntry)}\`  \n![mouselens runtime](${uri})`);
          return new vscode.Hover(md);
        }

        const uri = svgViz.renderHoverSvgDataUri({
          pre: st.pre,
          post: st.post,
          basePost: st.basePost,
          hardware: st.hardware,
          dirty: st.dirty,
          dark: isDark,
          targetKind: st.targetKind,
          measuredUtil: resolveOverlayMeasuredUtil(ovEntry),
          measuredActiveLanes: (ovEntry && ovEntry.runtimeDiverged && ovEntry.measuredActiveLanes > 0) ? ovEntry.measuredActiveLanes : null,
          assumedDynamicSmemBytes: (ovEntry && ovEntry.dynamicSmemBytes > 0) ? ovEntry.dynamicSmemBytes : null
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
          const occVal = (ovEntry && ovEntry.dynamicSmemBytes > 0)
            ? core.computeCudaOccupancy({ arch: st.gpuArch, registers: st.post.registers, staticSmemBytes: st.post.smemBytes, dynamicSmemBytes: ovEntry.dynamicSmemBytes }).occupancyPct
            : st.post.occupancyPct;
          const warpDisp = (ovEntry && ovEntry.runtimeDiverged && ovEntry.measuredActiveLanes > 0)
            ? `${ovEntry.measuredActiveLanes.toFixed(1)}/32w`
            : `${st.post.activeLanes}/32w`;
          postChip = `\`GPU ${st.gpuArch}: ${warpDisp} · ${st.post.registers} regs · occ ${occVal}%${st.post.hasDynamicSmem && !(ovEntry && ovEntry.dynamicSmemBytes > 0) ? '*' : ''} · [${bn}]\``;
        } else if (st.post.isLibcCopyIdiom) {
          const idiomName = String(st.post.vecCode || 'IDIOMS:memcpy').replace(/^IDIOMS:/, '');
          postChip = `\`POST: ✓ libc ${idiomName} · [mem-bw]\``;
        } else {
          const bn = st.post.bottleneck ? st.post.bottleneck.primary : 'mem-bw';
          const vl = st.post.versionedLoop;
          const guardChip = (st.post.lanes > 1 && vl && vl.dualLoop && (!st.pre.restrict || (vl.minVectorTripCount || 0) >= st.post.lanes * 2 || vl.aliasGuarded))
            ? ` · [guarded: N≥${vl.minVectorTripCount}${!st.pre.restrict ? ' · alias' : ''}]`
            : '';
          postChip = `\`POST: ${st.post.lanes}× (${st.post.regBits}b) · ${st.post.vecCode}${st.post.vecReason ? ':' + st.post.vecReason : ''} · [${bn}]${guardChip}\` · [/${activeProfile === 'fast' ? 'fp:precise' : 'fp:fast'}](command:mouselens.toggleProfile)`;
        }

        const deltaChip = st.delta
          ? `  \n\`${st.delta.inlineBadge}\`${st.baselineSource === 'git-head' ? ' *(vs Git HEAD)*' : ''} · [Clear Baseline](command:mouselens.clearBaseline)`
          : (st.post && !st.dirty ? ` · [📌 Pin](command:mouselens.pinBaseline) · [Git HEAD](command:mouselens.pinBaselineFromGitHead)` : '');
        const contractLine = (st.delta && Array.isArray(st.delta.contractWarnings) && st.delta.contractWarnings.length > 0)
          ? `  \n⚠ **Contract Check:** ${st.delta.contractWarnings.join(' · ')}`
          : '';
        const fixes = core.computeFixHints({ pre: st.pre, post: st.post, targetKind: st.targetKind, overlay: ovEntry });
        const fixLine = fixes.length > 0 ? `  \n**${fixes[0].labelPrefix || 'Fix'}:** \`${fixes[0].short}\`` : '';
        let specTable = '';
        if (st.post && !st.dirty && st.post.specSummary && st.post.specSummary.total > 1 && Array.isArray(st.post.specializations)) {
          const rows = st.post.specializations.slice(0, 5).map(s =>
            `| \`${s.label}\` | ${s.registers} | ${s.spillBytes}B | ${s.smemBytes}B | ${s.occupancyPct}% |`
          ).join('\n');
          specTable = `\n\n**Specs:** ${st.post.specSummary.total} instantiations · worst \`${st.post.specSummary.worstLabel}\`${st.post.specSummary.spilling > 0 ? ` (${st.post.specSummary.spilling} spilling)` : ''}\n\n| Spec | Regs | Spill | SMEM | Occ |\n|---|---:|---:|---:|---:|\n${rows}`;
        }
        md.appendMarkdown(`**mouselens** · ${preChip}  \n${postChip}${deltaChip}${contractLine}${fixLine}${specTable}\n\n![mouselens scope](${uri})`);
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
        const ovCtx = getOverlayForDoc(doc);
        const ovEntry = ovCtx && ovCtx.overlay
          ? core.matchOverlayForLine(ovCtx.overlay, doc.fileName, range.start.line + 1, ovCtx.root, doc.getText())
          : null;
        const fixes = core.computeFixHints({ pre: st.pre, post: st.post, targetKind: st.targetKind, overlay: ovEntry });
        const actions = [];
        for (const f of fixes) {
          if (f.editKind === 'pad-shared') {
            const [sLine, eLine] = st.loop.source.loopLines;
            for (let ln = sLine - 1; ln < Math.min(eLine, doc.lineCount); ln++) {
              const lineText = doc.lineAt(ln).text;
              const re = new RegExp(`(__shared__\\s+(?:float|double|int|half|__half|__nv_bfloat16|nv_bfloat16|uint16_t|int16_t)\\s+[A-Za-z_]\\w*\\s*\\[\\s*\\d+\\s*\\]\\s*\\[\\s*)(${f.fromCols})(\\s*\\])`);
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
        if (fixes.some(f => f.safety === 'CONTRACT_LAYOUT') && !st.pre?.intentionalContract) {
          const headerLn = Math.max(0, (st.loop.source?.loopLines?.[0] || 1) - 1);
          const headerText = doc.lineAt(Math.min(headerLn, doc.lineCount - 1)).text;
          const indent = (headerText.match(/^(\s*)/) || ['', ''])[1];
          const ackAction = new vscode.CodeAction(
            'mouselens: Mark stride/layout as intentional (// mouselens: intentional)',
            vscode.CodeActionKind.QuickFix
          );
          const edit = new vscode.WorkspaceEdit();
          edit.insert(doc.uri, new vscode.Position(headerLn, 0), `${indent}// mouselens: intentional\n`);
          ackAction.edit = edit;
          ackAction.isPreferred = false;
          actions.push(ackAction);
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
        .whatif { display:none; align-items:center; gap:4px; margin-bottom:6px; font-size:10px; }
        .whatif.show { display:flex; }
        .whatif span { color:var(--muted); font-weight:700; }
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
        <div class="whatif" id="whatifBar">
          <span>What-If:</span>
          <button data-s="1">s=1 Contig</button>
          <button data-s="8">s=8 Strided</button>
          <button data-s="16">Scatter</button>
        </div>
        <div class="whatif" id="smemBar">
          <span>Dyn SMEM:</span>
          <button data-smem="0">0KB</button>
          <button data-smem="32768">32KB</button>
          <button data-smem="65536">64KB</button>
          <button data-smem="98304">96KB</button>
        </div>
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
          const whatifBar = document.getElementById('whatifBar');
          const whatifBtns = Array.from(whatifBar.querySelectorAll('button[data-s]'));
          const smemBar = document.getElementById('smemBar');
          const smemBtns = Array.from(smemBar.querySelectorAll('button[data-smem]'));
          let curState = null, curProfile = 'precise', curLine = 0, showAsm = false, overlap = false, assumedStride = null, assumedDynSmem = null;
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
          whatifBtns.forEach(btn => {
            btn.addEventListener('click', () => {
              const s = parseInt(btn.getAttribute('data-s'), 10);
              assumedStride = (assumedStride === s) ? null : s;
              simT = 0;
              syncUi();
              if (curState) window.MouseLensScope.drawMicroScope(cv, { ...curState, overlap, assumedStrideElems: assumedStride, assumedDynamicSmemBytes: assumedDynSmem }, simT);
            });
          });
          smemBtns.forEach(btn => {
            btn.addEventListener('click', () => {
              const b = parseInt(btn.getAttribute('data-smem'), 10);
              assumedDynSmem = (assumedDynSmem === b) ? null : b;
              simT = 0;
              syncUi();
              if (curState) window.MouseLensScope.drawMicroScope(cv, { ...curState, overlap, assumedStrideElems: assumedStride, assumedDynamicSmemBytes: assumedDynSmem }, simT);
            });
          });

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
              whatifBar.classList.remove('show');
              smemBar.classList.remove('show');
              asmBox.classList.remove('open');
              cBtn.classList.remove('cta');
              return;
            }
            const { pre, post, dirty } = curState;
            const rtKind = (pre && pre.runtimeStrideKind) || (post && post.runtimeStrideKind) || 'unit';
            const showWhatIf = (rtKind === 'parametric-stride' || rtKind === 'indirect-gather') && curState.measuredUtil == null;
            const showDynSmem = Boolean(isGpu && ((pre && (pre.hasDynamicSmem || pre.shape === 'dynamic-shared')) || (post && post.hasDynamicSmem)));
            whatifBar.classList.toggle('show', showWhatIf);
            smemBar.classList.toggle('show', showDynSmem);
            whatifBtns.forEach(btn => btn.classList.toggle('on', parseInt(btn.getAttribute('data-s'), 10) === assumedStride));
            smemBtns.forEach(btn => btn.classList.toggle('on', parseInt(btn.getAttribute('data-smem'), 10) === assumedDynSmem));
            cBtn.classList.toggle('cta', dirty || !post);
            if (dirty || !post) {
              hdr.textContent = 'PRE · ' + pre.shape + (pre.dims === 2 ? ' 2D-' + pre.layoutOrder : ' s' + pre.strideElems);
              facts.innerHTML = '<span class="fc">PRE:' + esc(pre.shape) + ' s' + pre.strideElems + ' (' + pre.strideBytes + 'B)</span><span class="fc stale">POST: stale — compile</span>';
              aliasBtn.style.display = 'none';
              asmBtn.style.display = 'none';
              asmBox.classList.remove('open');
            } else if (isGpu) {
              const bn = post.bottleneck || { primary: 'mem-bw', arithIntensity: 0 };
              const dynOcc = assumedDynSmem != null
                ? window.MouseLensScope.computeDynamicSmemOccupancy({
                  arch: post.arch || 'sm_86',
                  registers: post.registers || 32,
                  staticSmemBytes: post.smemBytes || 0,
                  dynamicSmemBytes: assumedDynSmem
                })
                : null;
              const effOcc = dynOcc ? dynOcc.occupancyPct : post.occupancyPct;
              const effSmemText = dynOcc
                ? (Math.round(dynOcc.totalSmemBytes / 1024) + 'KB' + (dynOcc.requiresOptInSmem ? ' (>48KB opt-in)' : ''))
                : (post.smemBytes + 'B');
              hdr.textContent = post.activeLanes + '/32w · ' + post.registers + 'r · occ ' + effOcc + '%' + (dynOcc ? ' (dyn)' : '');
              facts.innerHTML = '<span class="fc ' + ((isBad(bn.primary) || (dynOcc && dynOcc.occupancyPct < 50)) ? 'stale' : 'ok') + '">[' + esc(bn.primary) + ']</span><span class="fc">AI ' + bn.arithIntensity + '</span><span class="fc' + (dynOcc && dynOcc.requiresOptInSmem ? ' stale' : '') + '">smem ' + esc(effSmemText) + '</span>';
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
              if (!curState || curState.id !== prevId) {
                simT = 0; overlap = false; assumedStride = null;
                assumedDynSmem = curState && curState.assumedDynamicSmemBytes != null ? curState.assumedDynamicSmemBytes : null;
              }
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
              window.MouseLensScope.drawMicroScope(cv, { ...curState, overlap, assumedStrideElems: assumedStride, assumedDynamicSmemBytes: assumedDynSmem }, simT);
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

  async function compileEditor(ed, { forceRecompile = false } = {}) {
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
        usePrebuiltFastPath: !forceRecompile,
        forceRecompile,
        signal: ctrl.signal
      });
      if (ctrl.signal.aborted) return;
      const prev = docCache.get(docKey) || { baselineIr: null, baselineSource: null };
      const latestText = ed.document.getText();
      docCache.set(docKey, {
        pre: core.analyzePre(latestText, { fileName }),
        compiledIr: ir,
        baselineIr: prev.baselineIr || null,
        baselineSource: prev.baselineSource || null
      });
      updateDecorations(ed);
      pushToScopeWebview(ed);
      const elapsed = Date.now() - t0;
      const label = ir.targetKind === 'gpu' ? `CUDA ${ir.profiles[0]}` : `${ir.adapter || 'cpu'}:${activeProfile}`;
      const dbTag = ir.cacheHit
        ? ' [cache]'
        : (ir.artifactFastPath
          ? ' [fast-path]'
          : (ir.compileCommandsUsed ? (ir.borrowedFromHostTu ? ' [header→host TU]' : ' [compile_commands.json]') : ''));
      output.appendLine(`[${new Date().toISOString()}] Compiled ${fileName} (${ir.loops.length} ${ir.targetKind === 'gpu' ? 'kernels' : 'loops'}, ${label}${dbTag}) in ${elapsed}ms [${runtime.mode}]`);
      if (ir.schemaHealth && ir.schemaHealth.status !== 'ok') {
        const warnText = (ir.schemaHealth.warnings || []).join(' ');
        output.appendLine(`[${new Date().toISOString()}] SCHEMA HEALTH (${ir.schemaHealth.status}): ${warnText}`);
        vscode.window.showWarningMessage(`mouselens (${ir.schemaHealth.status}): ${warnText.slice(0, 200)}`);
      }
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
    await compileEditor(vscode.window.activeTextEditor, { forceRecompile: true });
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
    entry.baselineSource = 'manual';
    docCache.set(key, entry);
    saveBaselineToState(key, entry.baselineIr, 'manual');
    updateDecorations(ed);
    pushToScopeWebview(ed);
    vscode.window.setStatusBarMessage(`mouselens: 📌 pinned baseline (${entry.compiledIr.loops.length} loops)`, 3000);
  });

  const pinGitHeadCmd = vscode.commands.registerCommand('mouselens.pinBaselineFromGitHead', async () => {
    const ed = vscode.window.activeTextEditor;
    if (!ed || !isSupportedDoc(ed.document)) return;
    const sourcePath = ed.document.fileName || '';
    const wsFolder = vscode.workspace.getWorkspaceFolder(ed.document.uri);
    const workspaceRoot = wsFolder ? wsFolder.uri.fsPath : null;
    const cfg = getConfig();
    const spinner = vscode.window.setStatusBarMessage('$(sync~spin) mouselens: compiling Git HEAD baseline...');
    try {
      const head = await readGitHeadFileAsync(sourcePath, workspaceRoot);
      if (!head) {
        vscode.window.showWarningMessage('mouselens: could not load Git HEAD version of this file.');
        return;
      }
      const headIr = await core.analyzePostAsync(head.content, {
        fileName: path.basename(sourcePath),
        sourcePath,
        workspaceRoot,
        compileCommandsPath: cfg.compileCommandsPath,
        compiler: cfg.compiler,
        cudaArch: cfg.cudaArch,
        msvcPath: cfg.msvcPath,
        clangPath: cfg.clangPath,
        gccPath: cfg.gccPath,
        nvccPath: cfg.nvccPath
      });
      const key = ed.document.uri.toString();
      const prev = docCache.get(key) || refreshPre(ed.document);
      prev.baselineIr = headIr;
      prev.baselineSource = 'git-head';
      docCache.set(key, prev);
      saveBaselineToState(key, headIr, 'git-head');
      if (!prev.compiledIr) await compileEditor(ed);
      else { updateDecorations(ed); pushToScopeWebview(ed); }
      vscode.window.setStatusBarMessage(`mouselens: 📌 pinned Git HEAD baseline (${headIr.loops.length} loops)`, 3500);
    } catch (err) {
      vscode.window.showErrorMessage(`mouselens Git HEAD baseline error: ${String(err.message || err).slice(0, 200)}`);
    } finally {
      spinner.dispose();
    }
  });

  const clearBaselineCmd = vscode.commands.registerCommand('mouselens.clearBaseline', () => {
    const ed = vscode.window.activeTextEditor;
    if (!ed) return;
    const key = ed.document.uri.toString();
    const entry = docCache.get(key);
    if (entry) {
      entry.baselineIr = null;
      entry.baselineSource = null;
      saveBaselineToState(key, null, null);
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
    const order = ['activeLoopOnly', 'all', 'warningsOnly', 'off'];
    const cur = resolvePhaseMode();
    phaseModeOverride = order[(order.indexOf(cur) + 1) % order.length];
    const ed = vscode.window.activeTextEditor;
    if (ed) updateDecorations(ed);
    vscode.window.setStatusBarMessage(`mouselens phase badges: ${phaseModeOverride}`, 2500);
  });

  const importReportCmd = vscode.commands.registerCommand('mouselens.importReport', async () => {
    const picked = await vscode.window.showOpenDialog({
      canSelectMany: false,
      openLabel: 'Import into .mouselens/overlay.json',
      filters: { 'Profiler Reports': ['csv', 'txt', 'json'], 'All Files': ['*'] }
    });
    if (!picked || picked.length === 0) return;
    const reportPath = picked[0].fsPath;
    const ed = vscode.window.activeTextEditor;
    const ws = (ed && vscode.workspace.getWorkspaceFolder(ed.document.uri)) || (vscode.workspace.workspaceFolders && vscode.workspace.workspaceFolders[0]);
    if (!ws) {
      vscode.window.showWarningMessage('mouselens: open a workspace folder before importing profiler reports.');
      return;
    }
    try {
      const content = fs.readFileSync(reportPath, 'utf8');
      const kernelLocations = {};
      if (ed && isSupportedDoc(ed.document)) {
        const pre = core.analyzePre(ed.document.getText(), { fileName: path.basename(ed.document.fileName) });
        for (const l of pre.loops) kernelLocations[l.fnName] = { file: ed.document.fileName, line: l.source.innerLoopLine };
      }
      const overlay = core.importProfilerReport(content, {
        format: 'auto',
        filePath: reportPath,
        kernelLocations,
        defaultFile: ed ? ed.document.fileName : ''
      });
      const outPath = path.join(ws.uri.fsPath, '.mouselens', 'overlay.json');
      core.writeOverlayJson(outPath, overlay);
      overlayCache.clear();
      if (ed) updateDecorations(ed);

      const health = overlay.schemaHealth;
      if ((health && health.status !== 'ok') || overlay.entries.length === 0) {
        const warnText = (health && health.warnings && health.warnings.length > 0)
          ? health.warnings.join(' ')
          : `Imported 0 entries from ${path.basename(reportPath)}.`;
        output.appendLine(`[${new Date().toISOString()}] IMPORT WARNING (${overlay.source}/${health ? health.status : 'empty'}): ${warnText}`);
        vscode.window.showWarningMessage(`mouselens import (${overlay.source}): ${warnText.slice(0, 220)}`);
      } else {
        vscode.window.setStatusBarMessage(`mouselens: imported ${overlay.entries.length} entries (${overlay.source}) -> .mouselens/overlay.json`, 3500);
      }
    } catch (err) {
      vscode.window.showErrorMessage(`mouselens import error: ${String(err.message || err).slice(0, 200)}`);
    }
  });

  // Live 0ms PRE updates on edit, optional auto-compile on save, & cursor-focus lens tracking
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
  const selDisp = vscode.window.onDidChangeTextEditorSelection(ev => {
    const ed = ev.textEditor;
    pushToScopeWebview(ed);
    if (!ed || !isSupportedDoc(ed.document)) return;
    const ln = ed.selection.active.line + 1;
    let needsRefresh = false;
    if (resolvePhaseMode() === 'activeLoopOnly') {
      const st = findLoopAtLine(ed.document, ln);
      const nextId = st ? st.id : null;
      if (nextId !== lastActiveLoopId) {
        lastActiveLoopId = nextId;
        needsRefresh = true;
      }
    }
    if ((getConfig().lensDensity || 'smart') !== 'all') {
      const entry = docCache.get(ed.document.uri.toString());
      const fns = entry?.pre?.functions || [];
      const curFn = fns.find(f => ln >= f.fnLines[0] && ln <= f.fnLines[1]);
      const fnKey = curFn ? `${curFn.name}@${curFn.fnLines[0]}` : null;
      if (fnKey !== lastActiveFnKey) {
        lastActiveFnKey = fnKey;
        needsRefresh = true;
      }
    }
    if (needsRefresh) updateDecorations(ed);
  });
  const actDisp = vscode.window.onDidChangeActiveTextEditor(ed => {
    lastActiveLoopId = null;
    lastActiveFnKey = null;
    if (ed) { refreshPre(ed.document); updateDecorations(ed); pushToScopeWebview(ed); }
    else densityStatusItem.hide();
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
    output, densityStatusItem, hoverDisp, codeActionDisp, webviewDisp,
    compileCmd, pinBaselineCmd, pinGitHeadCmd, clearBaselineCmd, toggleCmd, togglePhaseCmd, importReportCmd,
    editDisp, saveDisp, selDisp, actDisp, overlayWatcher,
    okDeco, warnDeco, preDeco, infoDeco, critDeco, offCritDeco, phaseDeco, phaseWarnDeco
  );
}

function deactivate() {}

module.exports = {
  activate,
  deactivate,
  resolveRuntimePaths,
  getEffectiveLoops,
  resolveLoopStateFor,
  filterPhasesForMode,
  readGitHeadFileAsync
};
