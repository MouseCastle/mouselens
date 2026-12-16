/**
 * mouselens · Core Entrypoint
 * Exposes `analyzePre(srcText)` (0ms, zero compiler), sync `analyzePost(srcText, opts)`,
 * and non-blocking cancellable `analyzePostAsync(srcText, opts)` auto-dispatching
 * MSVC, Clang, GCC (CPU SIMD) and CUDA `nvcc`/`ptxas` (GPU SIMT/Warp) with
 * `compile_commands.json` flag inheritance, `.h/.hpp/.cuh` host TU borrowing,
 * Before/After deltas, deterministic fixes, and profiler overlay importers.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { IR_SCHEMA_VERSION, TARGET_PROFILES, detectTargetKind } from './ir.mjs';
import { parsePreCompile, parseCudaPreCompile } from './pre-ast.mjs';
import { compileWithMsvc, compileWithMsvcAsync, matchLoopPost, hasMsvc, resolveMsvcToolchain, parseMsvcVecReport } from './adapters/msvc.mjs';
import { compileWithClang, compileWithClangAsync, matchClangLoopPost, hasClang, resolveClangBin, parseClangRemarks } from './adapters/clang.mjs';
import { compileWithGcc, compileWithGccAsync, matchGccLoopPost, hasGcc, resolveGccBin, parseGccOptInfo } from './adapters/gcc.mjs';
import { compileWithCuda, compileWithCudaAsync, matchCudaKernelPost, hasNvcc, resolveNvccBin, resolvePtxasBin, parsePtxEntries, resolveKernelKey } from './adapters/cuda.mjs';
import { parseDwarfFileTable, parseDwarfAsm, analyzeLoopDwarfAsm } from './adapters/dwarf-asm.mjs';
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
export { hasMsvc, resolveMsvcToolchain, parseMsvcVecReport } from './adapters/msvc.mjs';
export { hasClang, resolveClangBin, parseClangRemarks, matchClangLoopPost } from './adapters/clang.mjs';
export { hasGcc, resolveGccBin, parseGccOptInfo, matchGccLoopPost } from './adapters/gcc.mjs';
export { hasNvcc, resolveNvccBin, resolvePtxasBin, parsePtxEntries, resolveKernelKey } from './adapters/cuda.mjs';
export { parseDwarfFileTable, parseDwarfAsm, analyzeLoopDwarfAsm } from './adapters/dwarf-asm.mjs';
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
export { IR_SCHEMA_VERSION, TARGET_PROFILES, CUDA_SM_SPECS, getCudaSmSpec, computeIdealLanes, hashSource, computeMemUtil, isCudaFile, detectTargetKind } from './ir.mjs';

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
  workDir = null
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

  try {
    if (pre.targetKind === 'gpu') {
      const resolvedArch = compileCtx?.cudaArch || cudaArch;
      const extraFlags = buildAdapterBaseFlags('nvcc', { ...prep, compileCtx });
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

      return {
        ...pre,
        compiledAt: new Date().toISOString(),
        adapter: 'cuda',
        compileCommandsUsed: Boolean(compileCtx),
        borrowedFromHostTu: Boolean(compileCtx?.borrowedFromHostTu),
        profiles: [resolvedArch],
        schemaHealth: computeCompileSchemaHealth(pre, loops, [resolvedArch], 'cuda'),
        loops
      };
    }

    const resolvedProfiles = profiles || (
      adapter === 'msvc'
        ? { precise: [], fast: ['/fp:fast'] }
        : { precise: [], fast: ['-ffast-math'] }
    );
    const baseFlags = buildAdapterBaseFlags(adapter, { ...prep, compileCtx });
    const profileNames = Object.keys(resolvedProfiles);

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

    return {
      ...pre,
      compiledAt: new Date().toISOString(),
      adapter,
      compileCommandsUsed: Boolean(compileCtx),
      borrowedFromHostTu: Boolean(compileCtx?.borrowedFromHostTu),
      profiles: profileNames,
      schemaHealth: computeCompileSchemaHealth(pre, loops, profileNames, adapter),
      loops
    };
  } finally {
    if (cleanup) fs.rmSync(dir, { recursive: true, force: true });
  }
}

/**
 * Non-blocking, cancellable (`AbortSignal`) post-compile analysis.
 * Runs CPU `precise`/`fast` profiles in parallel via `Promise.all` and uses single-pass
 * `nvcc -ptx -lineinfo` + `ptxas -v` for CUDA so VS Code & web servers never freeze.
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

  try {
    if (pre.targetKind === 'gpu') {
      const resolvedArch = compileCtx?.cudaArch || cudaArch;
      const extraFlags = buildAdapterBaseFlags('nvcc', { ...prep, compileCtx });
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

      return {
        ...pre,
        compiledAt: new Date().toISOString(),
        adapter: 'cuda',
        compileCommandsUsed: Boolean(compileCtx),
        borrowedFromHostTu: Boolean(compileCtx?.borrowedFromHostTu),
        profiles: [resolvedArch],
        schemaHealth: computeCompileSchemaHealth(pre, loops, [resolvedArch], 'cuda'),
        loops
      };
    }

    const resolvedProfiles = profiles || (
      adapter === 'msvc'
        ? { precise: [], fast: ['/fp:fast'] }
        : { precise: [], fast: ['-ffast-math'] }
    );
    const baseFlags = buildAdapterBaseFlags(adapter, { ...prep, compileCtx });
    const profileEntries = Object.entries(resolvedProfiles);
    const profileNames = profileEntries.map(([k]) => k);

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

    return {
      ...pre,
      compiledAt: new Date().toISOString(),
      adapter,
      compileCommandsUsed: Boolean(compileCtx),
      borrowedFromHostTu: Boolean(compileCtx?.borrowedFromHostTu),
      profiles: profileNames,
      schemaHealth: computeCompileSchemaHealth(pre, loops, profileNames, adapter),
      loops
    };
  } finally {
    if (cleanup) fs.rmSync(dir, { recursive: true, force: true });
  }
}
