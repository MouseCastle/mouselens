/**
 * mouselens · Core Entrypoint
 * Exposes `analyzePre(srcText)` (0ms, zero compiler), sync `analyzePost(srcText, opts)`,
 * and non-blocking cancellable `analyzePostAsync(srcText, opts)` auto-dispatching
 * MSVC, Clang, GCC (CPU SIMD) and CUDA `nvcc`/`ptxas` (GPU SIMT/Warp) with
 * `compile_commands.json` flag inheritance, `.h/.hpp/.cuh` host TU borrowing,
 * Before/After deltas, deterministic fixes, and profiler overlay importers.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { IR_SCHEMA_VERSION, TARGET_PROFILES, detectTargetKind } from './ir.mjs';
import { parsePreCompile, parseCudaPreCompile } from './pre-ast.mjs';
import { compileWithMsvc, compileWithMsvcAsync, matchLoopPost, hasMsvc, resolveMsvcToolchain, parseMsvcVecReport } from './adapters/msvc.mjs';
import { compileWithClang, compileWithClangAsync, matchClangLoopPost, hasClang, resolveClangBin, parseClangRemarks } from './adapters/clang.mjs';
import { compileWithGcc, compileWithGccAsync, matchGccLoopPost, hasGcc, resolveGccBin, parseGccOptInfo } from './adapters/gcc.mjs';
import {
  compileWithCuda,
  compileWithCudaAsync,
  matchCudaKernelPost,
  hasNvcc,
  resolveNvccBin,
  resolvePtxasBin,
  parsePtxEntries,
  resolveKernelKey,
  resolveKernelSpecializations,
  formatTemplateSpecLabel
} from './adapters/cuda.mjs';
import { parseDwarfFileTable, parseDwarfAsm, analyzeLoopDwarfAsm } from './adapters/dwarf-asm.mjs';
import {
  parseCuobjdumpResourceUsage,
  parseObjdumpDisassembly,
  tryLoadPrebuiltArtifact,
  tryLoadPrebuiltArtifactAsync
} from './artifact-fastpath.mjs';
import { filterLoopsForDisplay } from './scope-filter.mjs';
import {
  resolveCompileContext,
  findCompileCommands,
  extractCompileFlags,
  formatFlagsForAdapter,
  tokenizeCommand,
  expandResponseFiles,
  isHeaderFile,
  buildLineDirective
} from './compile-db.mjs';
import { computePostDelta, computeContractDrift, computeLoopDelta, findMatchingBaselineLoop } from './delta.mjs';
import { loadOverlay, findOverlayFile, getOverlayEntriesForFile, matchOverlayForLine, reanchorOverlayEntries, formatOverlayBadge } from './overlay.mjs';
import { computeFixHints } from './fixes.mjs';
import {
  parseNcuCsv,
  parsePerfReport,
  parseKinetoTrace,
  parseSpeedscopeJson,
  parseScaleneJson,
  parseMousetrapReport,
  importProfilerReport,
  writeOverlayJson
} from './importers.mjs';
import { isAbortError } from './proc.mjs';

export { parsePreCompile, parseCudaPreCompile } from './pre-ast.mjs';
export { classifyMemoryAccessGeometry, collectCudaThreadAliases, extractSubscriptsLinear } from './affine-stride.mjs';
export { hasMsvc, resolveMsvcToolchain, parseMsvcVecReport } from './adapters/msvc.mjs';
export { hasClang, resolveClangBin, parseClangRemarks, matchClangLoopPost } from './adapters/clang.mjs';
export { hasGcc, resolveGccBin, parseGccOptInfo, matchGccLoopPost } from './adapters/gcc.mjs';
export {
  hasNvcc,
  resolveNvccBin,
  resolvePtxasBin,
  parsePtxEntries,
  resolveKernelKey,
  resolveKernelSpecializations,
  formatTemplateSpecLabel,
  matchCudaKernelPost
} from './adapters/cuda.mjs';
export { matchesTargetFile, parseDwarfFileTable, parseDwarfAsm, analyzeLoopDwarfAsm } from './adapters/dwarf-asm.mjs';
export {
  parseCuobjdumpResourceUsage,
  parseObjdumpDisassembly,
  tryLoadPrebuiltArtifact,
  tryLoadPrebuiltArtifactAsync
} from './artifact-fastpath.mjs';
export { filterLoopsForDisplay } from './scope-filter.mjs';
export {
  resolveCompileContext,
  findCompileCommands,
  extractCompileFlags,
  formatFlagsForAdapter,
  tokenizeCommand,
  expandResponseFiles,
  isHeaderFile,
  buildLineDirective
} from './compile-db.mjs';
export { computePostDelta, computeContractDrift, computeLoopDelta, findMatchingBaselineLoop } from './delta.mjs';
export { loadOverlay, findOverlayFile, getOverlayEntriesForFile, matchOverlayForLine, reanchorOverlayEntries, formatOverlayBadge } from './overlay.mjs';
export { computeFixHints } from './fixes.mjs';
export {
  parseNcuCsv,
  parsePerfReport,
  parseKinetoTrace,
  parseSpeedscopeJson,
  parseScaleneJson,
  parseMousetrapReport,
  importProfilerReport,
  writeOverlayJson
} from './importers.mjs';
export { isAbortError } from './proc.mjs';
export { IR_SCHEMA_VERSION, TARGET_PROFILES, CUDA_SM_SPECS, getCudaSmSpec, computeCudaOccupancy, computeIdealLanes, hashSource, computeMemUtil, isCudaFile, detectTargetKind } from './ir.mjs';

function selectCpuAdapter({ compiler = 'auto', compileCtx = null, msvcPath = '', clangPath = '', gccPath = '' } = {}) {
  if (compiler && compiler !== 'auto') return compiler;

  const preferred = compileCtx?.compilerFamily;
  if (preferred === 'clang' && hasClang(clangPath)) return 'clang';
  if (preferred === 'gcc' && hasGcc(gccPath)) return 'gcc';
  if (preferred === 'msvc' && hasMsvc(msvcPath)) return 'msvc';

  if (process.platform === 'win32') {
    if (hasMsvc(msvcPath)) return 'msvc';
    if (hasClang(clangPath)) return 'clang';
    if (hasGcc(gccPath)) return 'gcc';
    return 'msvc';
  }
  if (hasClang(clangPath)) return 'clang';
  if (hasGcc(gccPath)) return 'gcc';
  return 'clang';
}

export function analyzePre(srcText, { fileName = 'kernels.cpp', targetProfile = null } = {}) {
  const targetKind = targetProfile
    ? (TARGET_PROFILES[targetProfile]?.kind || detectTargetKind(srcText, fileName))
    : detectTargetKind(srcText, fileName);
  const resolvedProfile = targetProfile || (
    targetKind === 'gpu'
      ? 'gpu-cuda-sm'
      : (process.arch === 'arm64' ? 'cpu-arm-neon' : 'cpu-x86-avx2')
  );
  const parsed = targetKind === 'gpu'
    ? parseCudaPreCompile(srcText, fileName)
    : parsePreCompile(srcText, fileName);

  return {
    schemaVersion: IR_SCHEMA_VERSION,
    targetKind,
    targetProfile: resolvedProfile,
    hardware: TARGET_PROFILES[resolvedProfile] || TARGET_PROFILES['cpu-x86-avx2'],
    sourceFile: fileName,
    sourceCode: String(srcText || '').replace(/\r\n/g, '\n'),
    functions: parsed.functions,
    loops: parsed.loops
  };
}

/**
 * Finds the enclosing `for`/`while` loop range `[loopStart, loopEnd]` for a remark line,
 * preventing multi-line remarks (`L3` header + `L4` body) from generating duplicate badges.
 */
function findEnclosingLoopRange(srcLines, remarkLine) {
  let loopStart = remarkLine;
  for (let ln = remarkLine; ln >= Math.max(1, remarkLine - 6); ln--) {
    const txt = (srcLines[ln - 1] || '').trim();
    if (/\b(?:for|while)\s*\(/.test(txt)) {
      loopStart = ln;
      break;
    }
    // Stop walking past a function signature or closing block of an earlier loop
    if (/^\}$/.test(txt) && ln < remarkLine) break;
  }

  let loopEnd = Math.max(remarkLine, loopStart);
  const startLineText = srcLines[loopStart - 1] || '';
  if (startLineText.includes('{') || ((srcLines[loopStart] || '').trim().startsWith('{'))) {
    let depth = 0;
    let opened = false;
    for (let ln = loopStart; ln <= Math.min(srcLines.length, loopStart + 80); ln++) {
      const t = srcLines[ln - 1] || '';
      for (let i = 0; i < t.length; i++) {
        if (t[i] === '{') { depth++; opened = true; }
        else if (t[i] === '}') {
          depth--;
          if (opened && depth <= 0) {
            loopEnd = ln;
            return [loopStart, loopEnd];
          }
        }
      }
    }
  } else {
    // Single-statement loop (`for (...) a[i] += ...;` or next line body)
    if (loopStart === remarkLine && !/;\s*$/.test(startLineText.trim()) && loopStart < srcLines.length) {
      loopEnd = loopStart + 1;
    }
  }
  return [loopStart, Math.max(loopEnd, remarkLine)];
}

/**
 * Synthesizes deduplicated fallback loops for compiler remarks missed by `pre-ast`.
 */
function appendSyntheticRemarkLoops(pre, loops, builds, resolvedProfiles, adapter) {
  const coveredLine = ln => loops.some(l => ln >= l.source.loopLines[0] && ln <= l.source.loopLines[1]);
  const remarkLines = new Set();
  for (const b of Object.values(builds)) {
    if (b && b.vecByLine) {
      for (const ln of b.vecByLine.keys()) {
        if (ln > 0 && !coveredLine(ln)) remarkLines.add(ln);
      }
    }
  }
  if (remarkLines.size === 0) return loops;

  const srcLines = pre.sourceCode.split('\n');
  const rangeMap = new Map(); // key `${lStart}:${lEnd}` -> [lStart, lEnd]
  for (const ln of [...remarkLines].sort((a, b) => a - b)) {
    const [lStart, lEnd] = findEnclosingLoopRange(srcLines, ln);
    if (coveredLine(lStart)) continue;
    // Merge if overlapping an already-queued synthetic range
    let merged = false;
    for (const [k, existing] of rangeMap.entries()) {
      if (lStart <= existing[1] && lEnd >= existing[0]) {
        existing[0] = Math.min(existing[0], lStart);
        existing[1] = Math.max(existing[1], lEnd);
        merged = true;
        break;
      }
    }
    if (!merged) rangeMap.set(`${lStart}:${lEnd}`, [lStart, lEnd]);
  }

  const out = [...loops];
  for (const [lStart, lEnd] of [...rangeMap.values()].sort((a, b) => a[0] - b[0])) {
    const snippet = (srcLines[lStart - 1] || '').trim();
    const synthLoop = {
      id: `remark_L${lStart}`,
      fnName: `remark_L${lStart}`,
      loopIndex: 0,
      targetKind: 'cpu',
      syntheticFromRemark: true,
      sourceHash: pre.sourceCode.length.toString(36),
      loopHash: `L${lStart}-${lEnd}:${snippet}`,
      source: {
        fnLines: [lStart, lEnd],
        loopLines: [lStart, lEnd],
        innerLoopLine: lStart,
        snippet
      },
      phases: [],
      preCompile: {
        shape: 'loop',
        dims: 1,
        nestDepth: 1,
        layoutOrder: 'row',
        elemBytes: 4,
        strideElems: 1,
        strideBytes: 4,
        symbolicStride: false,
        hasBranch: false,
        inputs: [],
        output: null
      }
    };
    const postCompile = {};
    for (const pName of Object.keys(resolvedProfiles)) {
      if (adapter === 'clang') postCompile[pName] = matchClangLoopPost(synthLoop, builds[pName]);
      else if (adapter === 'gcc') postCompile[pName] = matchGccLoopPost(synthLoop, builds[pName]);
      else postCompile[pName] = matchLoopPost(synthLoop, builds[pName]);
    }
    out.push({ ...synthLoop, postCompile });
  }
  return out;
}

/**
 * Prepares temp compilation inputs:
 *   1. Writes raw source buffer to `tempSrc` (no `#line 1` virtual paths, avoiding Clang `-Rpass`
 *      SourceManager fallback bugs while preserving 1:1 line numbers and relative `#include` via `-iquote`/`-I`).
 *   2. Shadow include dir for `.h`/`.hpp`/`.cuh` headers so borrowed host TUs see unsaved header edits.
 */
function prepareCompileInputs({ pre, dir, fileName, sourcePath, workspaceRoot, compileCtx }) {
  const isHeader = isHeaderFile(sourcePath || fileName);
  const absSource = sourcePath ? path.resolve(sourcePath) : null;
  const sourceDir = absSource && fs.existsSync(path.dirname(absSource)) ? path.dirname(absSource) : null;
  const targetFile = absSource || fileName;

  if (!isHeader) {
    const defaultBase = pre.targetKind === 'gpu' ? 'kernels.cu' : 'kernels.cpp';
    const tempSrc = path.join(dir, path.basename(fileName || defaultBase));
    fs.writeFileSync(tempSrc, pre.sourceCode, 'utf8');
    return {
      isHeader: false,
      compileSrc: tempSrc,
      fallbackHostSrc: null,
      shadowIncludeDirs: [],
      sourceDir,
      targetFile: [targetFile, tempSrc]
    };
  }

  // Header mode: mirror unsaved buffer into a shadow include dir so -I <shadowDir> wins over disk header
  const shadowDir = path.join(dir, 'shadow_inc');
  fs.mkdirSync(shadowDir, { recursive: true });
  const headerBase = path.basename(absSource || fileName);
  const shadowedContent = pre.sourceCode;
  const primaryShadowPath = path.join(shadowDir, headerBase);
  fs.writeFileSync(primaryShadowPath, shadowedContent, 'utf8');

  const shadowIncludeDirs = [shadowDir];
  const shadowTargetFiles = [targetFile, primaryShadowPath];
  if (absSource) {
    const roots = [
      ...(compileCtx?.includeDirs || []),
      ...(compileCtx?.quoteIncludeDirs || []),
      ...(workspaceRoot ? [path.resolve(workspaceRoot)] : []),
      ...(compileCtx?.hostTuFile ? [path.dirname(compileCtx.hostTuFile)] : [])
    ];
    for (const root of roots) {
      if (!root) continue;
      const rel = path.relative(root, absSource);
      if (rel && !rel.startsWith('..') && !path.isAbsolute(rel) && rel !== headerBase) {
        const dest = path.join(shadowDir, rel);
        fs.mkdirSync(path.dirname(dest), { recursive: true });
        fs.writeFileSync(dest, shadowedContent, 'utf8');
        shadowTargetFiles.push(dest);
      }
    }
  }

  const wrapperExt = pre.targetKind === 'gpu' ? '.cu' : '.cpp';
  const wrapperSrc = path.join(dir, `_mouselens_header_wrap${wrapperExt}`);
  fs.writeFileSync(wrapperSrc, `#include "${headerBase}"\n`, 'utf8');

  const hostTuExists = Boolean(compileCtx?.hostTuFile && fs.existsSync(compileCtx.hostTuFile));
  const needsHostTuFirst = hostTuExists && /\btemplate\s*</.test(pre.sourceCode);

  return {
    isHeader: true,
    compileSrc: needsHostTuFirst ? compileCtx.hostTuFile : wrapperSrc,
    fallbackHostSrc: (!needsHostTuFirst && hostTuExists) ? compileCtx.hostTuFile : (needsHostTuFirst ? wrapperSrc : null),
    shadowIncludeDirs,
    sourceDir,
    targetFile: shadowTargetFiles
  };
}

function buildAdapterBaseFlags(adapter, { shadowIncludeDirs, sourceDir, compileCtx }) {
  const flags = [];
  for (const sDir of shadowIncludeDirs) {
    if (adapter === 'msvc') flags.push(`/I${sDir}`);
    else flags.push('-I', sDir);
  }
  if (sourceDir) {
    if (adapter === 'msvc') flags.push(`/I${sourceDir}`);
    else if (adapter === 'nvcc') flags.push('-I', sourceDir);
    else flags.push('-iquote', sourceDir, '-I', sourceDir);
  }
  flags.push(...formatFlagsForAdapter(compileCtx, adapter));
  return flags;
}

function hasAnyObservedMatch(loops, profilesList) {
  return loops.some(l => profilesList.some(p => l.postCompile?.[p]?.status === 'observed'));
}

function computeCompileSchemaHealth(pre, loops, profilesList, adapter) {
  if (pre.loops.length > 0 && !hasAnyObservedMatch(loops, profilesList)) {
    return {
      status: 'degraded',
      warnings: [
        `Compiler (${adapter}) exited 0, but compiler remarks/debug locations matched 0 of ${pre.loops.length} detected loops (check optimization flags, inlining, or localized compiler output).`
      ]
    };
  }
  return { status: 'ok', warnings: [] };
}

const MAX_CACHE_ENTRIES = 32;

function resolveCacheDir(cacheDir, workspaceRoot) {
  if (cacheDir) return path.resolve(cacheDir);
  if (workspaceRoot) return path.join(path.resolve(workspaceRoot), '.mouselens', 'cache');
  return null;
}

function stripShadowIncludeFlags(flags = [], shadowIncludeDirs = []) {
  if (!shadowIncludeDirs || shadowIncludeDirs.length === 0) return flags || [];
  const shadowSet = new Set(shadowIncludeDirs.map(d => path.resolve(d).toLowerCase()));
  const out = [];
  for (let i = 0; i < flags.length; i++) {
    const f = String(flags[i] || '');
    if ((f === '-I' || f === '-iquote' || f === '-isystem') && i + 1 < flags.length) {
      if (shadowSet.has(path.resolve(flags[i + 1]).toLowerCase())) {
        i++;
        continue;
      }
    }
    if (f.startsWith('/I') && shadowSet.has(path.resolve(f.slice(2)).toLowerCase())) continue;
    if (f.startsWith('-I') && f.length > 2 && shadowSet.has(path.resolve(f.slice(2)).toLowerCase())) continue;
    out.push(f);
  }
  return out;
}

function fingerprintFileFast(filePath) {
  try {
    const st = fs.statSync(filePath);
    if (!st.isFile()) return null;
    if (st.size <= 262144) {
      const contentHash = crypto.createHash('sha256').update(fs.readFileSync(filePath)).digest('hex').slice(0, 16);
      return `${st.size}:${contentHash}`;
    }
    return `${st.size}:${Math.trunc(st.mtimeMs)}`;
  } catch {
    return null;
  }
}

function computeLocalDepsFingerprint({ sourceCode = '', sourceDir = null, compileCtx = null } = {}) {
  const searchDirs = [];
  if (sourceDir) searchDirs.push(sourceDir);
  if (compileCtx?.includeDirs) {
    for (const d of compileCtx.includeDirs) {
      if (d && !searchDirs.includes(d)) searchDirs.push(d);
    }
  }
  const parts = [];
  if (compileCtx?.hostTuFile) {
    const fp = fingerprintFileFast(compileCtx.hostTuFile);
    if (fp) parts.push(`host:${path.basename(compileCtx.hostTuFile)}:${fp}`);
  }
  if (searchDirs.length > 0 && sourceCode) {
    const incRe = /^\s*#\s*include\s+"([^"]+)"/gm;
    let m;
    let count = 0;
    const seen = new Set();
    while ((m = incRe.exec(sourceCode)) !== null && count < 16) {
      const rel = m[1];
      if (seen.has(rel)) continue;
      seen.add(rel);
      for (const dir of searchDirs) {
        const cand = path.resolve(dir, rel);
        const fp = fingerprintFileFast(cand);
        if (fp) {
          parts.push(`inc:${rel}:${fp}`);
          count++;
          break;
        }
      }
    }
  }
  return parts.join('|');
}

function buildCacheKey({
  adapter,
  flags,
  shadowIncludeDirs = [],
  resolvedProfiles = null,
  preferLiveRemarks = false,
  sourceCode,
  sourceDir = null,
  compileCtx = null,
  arch = ''
}) {
  const cleanFlags = stripShadowIncludeFlags(flags, shadowIncludeDirs);
  const profileSig = resolvedProfiles
    ? Object.entries(resolvedProfiles)
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([k, v]) => `${k}=${(Array.isArray(v) ? v : []).join(',')}`)
      .join(';')
    : '';
  const depsSig = computeLocalDepsFingerprint({ sourceCode, sourceDir, compileCtx });
  const h = crypto.createHash('sha256');
  h.update(`${IR_SCHEMA_VERSION}|${adapter}|${arch}|${preferLiveRemarks ? 'live' : 'fast'}|${profileSig}|${cleanFlags.join(' ')}|${depsSig}|${sourceCode}`);
  return h.digest('hex').slice(0, 32);
}

function readDiskCache(dir, key) {
  if (!dir || !key) return null;
  const p = path.join(dir, `${key}.json`);
  if (!fs.existsSync(p)) return null;
  try {
    const parsed = JSON.parse(fs.readFileSync(p, 'utf8'));
    if (parsed && parsed.schemaVersion === IR_SCHEMA_VERSION) {
      const now = new Date();
      try { fs.utimesSync(p, now, now); } catch {}
      return { ...parsed, cacheHit: true };
    }
  } catch {
    // Ignore corrupted cache file
  }
  return null;
}

function writeDiskCache(dir, key, ir) {
  if (!dir || !key || !ir) return;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const p = path.join(dir, `${key}.json`);
    fs.writeFileSync(p, JSON.stringify({ ...ir, cacheHit: false }), 'utf8');
    // Evict oldest files beyond MAX_CACHE_ENTRIES
    const entries = fs.readdirSync(dir)
      .filter(f => f.endsWith('.json'))
      .map(f => {
        const fp = path.join(dir, f);
        try { return { fp, mtime: fs.statSync(fp).mtimeMs }; } catch { return null; }
      })
      .filter(Boolean);
    if (entries.length > MAX_CACHE_ENTRIES) {
      entries.sort((a, b) => a.mtime - b.mtime);
      for (const old of entries.slice(0, entries.length - MAX_CACHE_ENTRIES)) {
        try { fs.unlinkSync(old.fp); } catch {}
      }
    }
  } catch {
    // Non-fatal cache write failure
  }
}

export function analyzePost(srcText, {
  fileName = 'kernels.cpp',
  sourcePath = '',
  workspaceRoot = null,
  compileCommandsPath = '',
  compiler = 'auto',
  targetProfile = null,
  profiles = null,
  cudaArch = 'sm_86',
  msvcPath = '',
  clangPath = '',
  gccPath = '',
  nvccPath = '',
  workDir = null,
  cacheDir = null,
  usePrebuiltFastPath = true,
  preferLiveRemarks = false,
  forceRecompile = false
} = {}) {
  const pre = analyzePre(srcText, { fileName, targetProfile });
  const dir = workDir || fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-'));
  const cleanup = !workDir;
  fs.mkdirSync(dir, { recursive: true });

  const compileCtx = (sourcePath || compileCommandsPath)
    ? resolveCompileContext(sourcePath || fileName, { workspaceRoot, compileCommandsPath })
    : null;

  const adapter = pre.targetKind === 'gpu'
    ? 'cuda'
    : selectCpuAdapter({ compiler, compileCtx, msvcPath, clangPath, gccPath });
  const prep = prepareCompileInputs({ pre, dir, fileName, sourcePath, workspaceRoot, compileCtx });
  const resolvedCacheDir = resolveCacheDir(cacheDir, workspaceRoot);

  try {
    if (pre.targetKind === 'gpu') {
      const resolvedArch = compileCtx?.cudaArch || cudaArch;
      const extraFlags = buildAdapterBaseFlags('nvcc', { ...prep, compileCtx });
      const cacheKey = buildCacheKey({
        adapter: 'cuda',
        flags: extraFlags,
        shadowIncludeDirs: prep.shadowIncludeDirs,
        preferLiveRemarks,
        sourceCode: pre.sourceCode,
        sourceDir: prep.sourceDir,
        compileCtx,
        arch: resolvedArch
      });
      if (!forceRecompile) {
        const cached = readDiskCache(resolvedCacheDir, cacheKey);
        if (cached) return cached;
        if (usePrebuiltFastPath && !preferLiveRemarks) {
          const fast = tryLoadPrebuiltArtifact({ pre, sourcePath, compileCtx, targetFile: prep.targetFile, cudaArch: resolvedArch, nvccPath });
          if (fast) { writeDiskCache(resolvedCacheDir, cacheKey, fast); return fast; }
        }
      }
      const runGpu = src => {
        const build = compileWithCuda(src, dir, resolvedArch, { nvccPath, msvcPath, extraFlags, targetFile: prep.targetFile });
        return pre.loops.map(kernel => ({
          ...kernel,
          postCompile: { [resolvedArch]: matchCudaKernelPost(kernel, build) }
        }));
      };

      let loops;
      try {
        loops = runGpu(prep.compileSrc);
        if (prep.isHeader && prep.fallbackHostSrc && !hasAnyObservedMatch(loops, [resolvedArch])) {
          loops = runGpu(prep.fallbackHostSrc);
        }
      } catch (err) {
        if (prep.isHeader && prep.fallbackHostSrc) loops = runGpu(prep.fallbackHostSrc);
        else throw err;
      }

      const result = {
        ...pre,
        compiledAt: new Date().toISOString(),
        adapter: 'cuda',
        compileCommandsUsed: Boolean(compileCtx),
        borrowedFromHostTu: Boolean(compileCtx?.borrowedFromHostTu),
        cacheHit: false,
        artifactFastPath: false,
        profiles: [resolvedArch],
        schemaHealth: computeCompileSchemaHealth(pre, loops, [resolvedArch], 'cuda'),
        loops
      };
      writeDiskCache(resolvedCacheDir, cacheKey, result);
      return result;
    }

    const defaultProfiles = adapter === 'msvc'
      ? { precise: [], fast: ['/fp:fast'] }
      : { precise: [], fast: ['-ffast-math'] };
    const resolvedProfiles = !profiles
      ? defaultProfiles
      : (Array.isArray(profiles)
        ? Object.fromEntries(profiles.map(p => [p, defaultProfiles[p] || []]))
        : profiles);
    const baseFlags = buildAdapterBaseFlags(adapter, { ...prep, compileCtx });
    const profileNames = Object.keys(resolvedProfiles);
    const cacheKey = buildCacheKey({
      adapter,
      flags: baseFlags,
      shadowIncludeDirs: prep.shadowIncludeDirs,
      resolvedProfiles,
      preferLiveRemarks,
      sourceCode: pre.sourceCode,
      sourceDir: prep.sourceDir,
      compileCtx
    });
    if (!forceRecompile) {
      const cached = readDiskCache(resolvedCacheDir, cacheKey);
      if (cached) return cached;
      if (usePrebuiltFastPath && !preferLiveRemarks) {
        const fast = tryLoadPrebuiltArtifact({ pre, sourcePath, compileCtx, targetFile: prep.targetFile, profileNames });
        if (fast) { writeDiskCache(resolvedCacheDir, cacheKey, fast); return fast; }
      }
    }

    const runCpu = src => {
      const builds = {};
      for (const [pName, pFlags] of Object.entries(resolvedProfiles)) {
        const combined = [...baseFlags, ...pFlags];
        if (adapter === 'clang') {
          builds[pName] = compileWithClang(src, dir, pName, combined, { clangPath, cwd: compileCtx?.directory || null, targetFile: prep.targetFile });
        } else if (adapter === 'gcc') {
          builds[pName] = compileWithGcc(src, dir, pName, combined, { gccPath, cwd: compileCtx?.directory || null, targetFile: prep.targetFile });
        } else {
          builds[pName] = compileWithMsvc(src, dir, pName, combined, { msvcPath, targetFile: prep.targetFile });
        }
      }
      let loops = pre.loops.map(loop => {
        const postCompile = {};
        for (const pName of profileNames) {
          if (adapter === 'clang') postCompile[pName] = matchClangLoopPost(loop, builds[pName]);
          else if (adapter === 'gcc') postCompile[pName] = matchGccLoopPost(loop, builds[pName]);
          else postCompile[pName] = matchLoopPost(loop, builds[pName]);
        }
        return { ...loop, postCompile };
      });
      loops = appendSyntheticRemarkLoops(pre, loops, builds, resolvedProfiles, adapter);
      return loops;
    };

    let loops;
    try {
      loops = runCpu(prep.compileSrc);
      if (prep.isHeader && prep.fallbackHostSrc && !hasAnyObservedMatch(loops, profileNames)) {
        loops = runCpu(prep.fallbackHostSrc);
      }
    } catch (err) {
      if (prep.isHeader && prep.fallbackHostSrc) loops = runCpu(prep.fallbackHostSrc);
      else throw err;
    }

    const result = {
      ...pre,
      compiledAt: new Date().toISOString(),
      adapter,
      compileCommandsUsed: Boolean(compileCtx),
      borrowedFromHostTu: Boolean(compileCtx?.borrowedFromHostTu),
      cacheHit: false,
      artifactFastPath: false,
      profiles: profileNames,
      schemaHealth: computeCompileSchemaHealth(pre, loops, profileNames, adapter),
      loops
    };
    writeDiskCache(resolvedCacheDir, cacheKey, result);
    return result;
  } finally {
    if (cleanup) fs.rmSync(dir, { recursive: true, force: true });
  }
}

/**
 * Non-blocking, cancellable (`AbortSignal`) post-compile analysis with disk LRU cache
 * and prebuilt CMake artifact fast-path (`<100ms` when object file is fresh).
 */
export async function analyzePostAsync(srcText, {
  fileName = 'kernels.cpp',
  sourcePath = '',
  workspaceRoot = null,
  compileCommandsPath = '',
  compiler = 'auto',
  targetProfile = null,
  profiles = null,
  cudaArch = 'sm_86',
  msvcPath = '',
  clangPath = '',
  gccPath = '',
  nvccPath = '',
  workDir = null,
  cacheDir = null,
  usePrebuiltFastPath = true,
  preferLiveRemarks = false,
  forceRecompile = false,
  signal = null
} = {}) {
  if (signal?.aborted) {
    const err = new Error('Compilation aborted');
    err.name = 'AbortError';
    err.code = 'ABORT_ERR';
    throw err;
  }

  const pre = analyzePre(srcText, { fileName, targetProfile });
  const dir = workDir || fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-'));
  const cleanup = !workDir;
  fs.mkdirSync(dir, { recursive: true });

  const compileCtx = (sourcePath || compileCommandsPath)
    ? resolveCompileContext(sourcePath || fileName, { workspaceRoot, compileCommandsPath })
    : null;

  const adapter = pre.targetKind === 'gpu'
    ? 'cuda'
    : selectCpuAdapter({ compiler, compileCtx, msvcPath, clangPath, gccPath });
  const prep = prepareCompileInputs({ pre, dir, fileName, sourcePath, workspaceRoot, compileCtx });
  const resolvedCacheDir = resolveCacheDir(cacheDir, workspaceRoot);

  try {
    if (pre.targetKind === 'gpu') {
      const resolvedArch = compileCtx?.cudaArch || cudaArch;
      const extraFlags = buildAdapterBaseFlags('nvcc', { ...prep, compileCtx });
      const cacheKey = buildCacheKey({
        adapter: 'cuda',
        flags: extraFlags,
        shadowIncludeDirs: prep.shadowIncludeDirs,
        preferLiveRemarks,
        sourceCode: pre.sourceCode,
        sourceDir: prep.sourceDir,
        compileCtx,
        arch: resolvedArch
      });
      if (!forceRecompile) {
        const cached = readDiskCache(resolvedCacheDir, cacheKey);
        if (cached) return cached;
        if (usePrebuiltFastPath && !preferLiveRemarks) {
          const fast = await tryLoadPrebuiltArtifactAsync({ pre, sourcePath, compileCtx, targetFile: prep.targetFile, cudaArch: resolvedArch, nvccPath, signal });
          if (fast) { writeDiskCache(resolvedCacheDir, cacheKey, fast); return fast; }
        }
      }
      const runGpuAsync = async src => {
        const build = await compileWithCudaAsync(src, dir, resolvedArch, {
          nvccPath, msvcPath, extraFlags, targetFile: prep.targetFile, signal
        });
        return pre.loops.map(kernel => ({
          ...kernel,
          postCompile: { [resolvedArch]: matchCudaKernelPost(kernel, build) }
        }));
      };

      let loops;
      try {
        loops = await runGpuAsync(prep.compileSrc);
        if (prep.isHeader && prep.fallbackHostSrc && !hasAnyObservedMatch(loops, [resolvedArch])) {
          loops = await runGpuAsync(prep.fallbackHostSrc);
        }
      } catch (err) {
        if (isAbortError(err)) throw err;
        if (prep.isHeader && prep.fallbackHostSrc) loops = await runGpuAsync(prep.fallbackHostSrc);
        else throw err;
      }

      const result = {
        ...pre,
        compiledAt: new Date().toISOString(),
        adapter: 'cuda',
        compileCommandsUsed: Boolean(compileCtx),
        borrowedFromHostTu: Boolean(compileCtx?.borrowedFromHostTu),
        cacheHit: false,
        artifactFastPath: false,
        profiles: [resolvedArch],
        schemaHealth: computeCompileSchemaHealth(pre, loops, [resolvedArch], 'cuda'),
        loops
      };
      writeDiskCache(resolvedCacheDir, cacheKey, result);
      return result;
    }

    const defaultProfiles = adapter === 'msvc'
      ? { precise: [], fast: ['/fp:fast'] }
      : { precise: [], fast: ['-ffast-math'] };
    const resolvedProfiles = !profiles
      ? defaultProfiles
      : (Array.isArray(profiles)
        ? Object.fromEntries(profiles.map(p => [p, defaultProfiles[p] || []]))
        : profiles);
    const baseFlags = buildAdapterBaseFlags(adapter, { ...prep, compileCtx });
    const profileEntries = Object.entries(resolvedProfiles);
    const profileNames = profileEntries.map(([k]) => k);
    const cacheKey = buildCacheKey({
      adapter,
      flags: baseFlags,
      shadowIncludeDirs: prep.shadowIncludeDirs,
      resolvedProfiles,
      preferLiveRemarks,
      sourceCode: pre.sourceCode,
      sourceDir: prep.sourceDir,
      compileCtx
    });
    if (!forceRecompile) {
      const cached = readDiskCache(resolvedCacheDir, cacheKey);
      if (cached) return cached;
      if (usePrebuiltFastPath && !preferLiveRemarks) {
        const fast = await tryLoadPrebuiltArtifactAsync({ pre, sourcePath, compileCtx, targetFile: prep.targetFile, profileNames, signal });
        if (fast) { writeDiskCache(resolvedCacheDir, cacheKey, fast); return fast; }
      }
    }

    const runCpuAsync = async src => {
      const results = await Promise.all(profileEntries.map(async ([pName, pFlags]) => {
        const combined = [...baseFlags, ...pFlags];
        let build;
        if (adapter === 'clang') {
          build = await compileWithClangAsync(src, dir, pName, combined, {
            clangPath, cwd: compileCtx?.directory || null, targetFile: prep.targetFile, signal
          });
        } else if (adapter === 'gcc') {
          build = await compileWithGccAsync(src, dir, pName, combined, {
            gccPath, cwd: compileCtx?.directory || null, targetFile: prep.targetFile, signal
          });
        } else {
          build = await compileWithMsvcAsync(src, dir, pName, combined, {
            msvcPath, targetFile: prep.targetFile, signal
          });
        }
        return [pName, build];
      }));
      const builds = Object.fromEntries(results);

      let loops = pre.loops.map(loop => {
        const postCompile = {};
        for (const pName of profileNames) {
          if (adapter === 'clang') postCompile[pName] = matchClangLoopPost(loop, builds[pName]);
          else if (adapter === 'gcc') postCompile[pName] = matchGccLoopPost(loop, builds[pName]);
          else postCompile[pName] = matchLoopPost(loop, builds[pName]);
        }
        return { ...loop, postCompile };
      });
      loops = appendSyntheticRemarkLoops(pre, loops, builds, resolvedProfiles, adapter);
      return loops;
    };

    let loops;
    try {
      loops = await runCpuAsync(prep.compileSrc);
      if (prep.isHeader && prep.fallbackHostSrc && !hasAnyObservedMatch(loops, profileNames)) {
        loops = await runCpuAsync(prep.fallbackHostSrc);
      }
    } catch (err) {
      if (isAbortError(err)) throw err;
      if (prep.isHeader && prep.fallbackHostSrc) loops = await runCpuAsync(prep.fallbackHostSrc);
      else throw err;
    }

    const result = {
      ...pre,
      compiledAt: new Date().toISOString(),
      adapter,
      compileCommandsUsed: Boolean(compileCtx),
      borrowedFromHostTu: Boolean(compileCtx?.borrowedFromHostTu),
      cacheHit: false,
      artifactFastPath: false,
      profiles: profileNames,
      schemaHealth: computeCompileSchemaHealth(pre, loops, profileNames, adapter),
      loops
    };
    writeDiskCache(resolvedCacheDir, cacheKey, result);
    return result;
  } finally {
    if (cleanup) fs.rmSync(dir, { recursive: true, force: true });
  }
}
