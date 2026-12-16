/**
 * mouselens · Core Entrypoint
 * Exposes `analyzePre(srcText)` (0ms, zero compiler) and `analyzePost(srcText, opts)`
 * auto-dispatching MSVC, Clang, GCC (CPU SIMD) and CUDA `nvcc`/`ptxas` (GPU SIMT/Warp),
 * with automatic `compile_commands.json` flag inheritance and Before/After delta helpers.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { IR_SCHEMA_VERSION, TARGET_PROFILES, detectTargetKind } from './ir.mjs';
import { parsePreCompile, parseCudaPreCompile } from './pre-ast.mjs';
import { compileWithMsvc, matchLoopPost, hasMsvc, resolveMsvcToolchain } from './adapters/msvc.mjs';
import { compileWithClang, matchClangLoopPost, hasClang, resolveClangBin, parseClangRemarks } from './adapters/clang.mjs';
import { compileWithGcc, matchGccLoopPost, hasGcc, resolveGccBin, parseGccOptInfo } from './adapters/gcc.mjs';
import { compileWithCuda, matchCudaKernelPost, hasNvcc, resolveNvccBin } from './adapters/cuda.mjs';
import {
  resolveCompileContext,
  findCompileCommands,
  extractCompileFlags,
  formatFlagsForAdapter,
  tokenizeCommand
} from './compile-db.mjs';
import { computePostDelta, findMatchingBaselineLoop } from './delta.mjs';
import { loadOverlay, findOverlayFile, getOverlayEntriesForFile, matchOverlayForLine, formatOverlayBadge } from './overlay.mjs';
import { computeFixHints } from './fixes.mjs';
import { parseNcuCsv, parsePerfReport, parseMousetrapReport, writeOverlayJson } from './importers.mjs';

export { parsePreCompile, parseCudaPreCompile } from './pre-ast.mjs';
export { hasMsvc, resolveMsvcToolchain } from './adapters/msvc.mjs';
export { hasClang, resolveClangBin, parseClangRemarks } from './adapters/clang.mjs';
export { hasGcc, resolveGccBin, parseGccOptInfo } from './adapters/gcc.mjs';
export { hasNvcc, resolveNvccBin } from './adapters/cuda.mjs';
export {
  resolveCompileContext,
  findCompileCommands,
  extractCompileFlags,
  formatFlagsForAdapter,
  tokenizeCommand
} from './compile-db.mjs';
export { computePostDelta, findMatchingBaselineLoop } from './delta.mjs';
export { loadOverlay, findOverlayFile, getOverlayEntriesForFile, matchOverlayForLine, formatOverlayBadge } from './overlay.mjs';
export { computeFixHints } from './fixes.mjs';
export { parseNcuCsv, parsePerfReport, parseMousetrapReport, writeOverlayJson } from './importers.mjs';
export { IR_SCHEMA_VERSION, TARGET_PROFILES, hashSource, computeMemUtil, isCudaFile, detectTargetKind } from './ir.mjs';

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
  const sourceDir = sourcePath && fs.existsSync(sourcePath) ? path.dirname(path.resolve(sourcePath)) : null;

  const defaultBase = pre.targetKind === 'gpu' ? 'kernels.cu' : 'kernels.cpp';
  const tempSrc = path.join(dir, path.basename(fileName || defaultBase));
  fs.writeFileSync(tempSrc, pre.sourceCode, 'utf8');

  try {
    if (pre.targetKind === 'gpu') {
      const resolvedArch = compileCtx?.cudaArch || cudaArch;
      const extraFlags = [
        ...(sourceDir ? ['-I', sourceDir] : []),
        ...formatFlagsForAdapter(compileCtx, 'nvcc')
      ];
      const build = compileWithCuda(tempSrc, dir, resolvedArch, { nvccPath, msvcPath, extraFlags });
      const loops = pre.loops.map(kernel => ({
        ...kernel,
        postCompile: {
          [resolvedArch]: matchCudaKernelPost(kernel, build)
        }
      }));
      return {
        ...pre,
        compiledAt: new Date().toISOString(),
        adapter: 'cuda',
        compileCommandsUsed: Boolean(compileCtx),
        profiles: [resolvedArch],
        loops
      };
    }

    const adapter = selectCpuAdapter({ compiler, compileCtx, msvcPath, clangPath, gccPath });
    const resolvedProfiles = profiles || (
      adapter === 'msvc'
        ? { precise: [], fast: ['/fp:fast'] }
        : { precise: [], fast: ['-ffast-math'] }
    );
    const baseFlags = [
      ...(sourceDir ? (adapter === 'msvc' ? [`/I${sourceDir}`] : ['-I', sourceDir]) : []),
      ...formatFlagsForAdapter(compileCtx, adapter)
    ];

    const builds = {};
    for (const [pName, pFlags] of Object.entries(resolvedProfiles)) {
      const combined = [...baseFlags, ...pFlags];
      if (adapter === 'clang') {
        builds[pName] = compileWithClang(tempSrc, dir, pName, combined, { clangPath, cwd: compileCtx?.directory || null });
      } else if (adapter === 'gcc') {
        builds[pName] = compileWithGcc(tempSrc, dir, pName, combined, { gccPath, cwd: compileCtx?.directory || null });
      } else {
        builds[pName] = compileWithMsvc(tempSrc, dir, pName, combined, { msvcPath });
      }
    }

    const loops = pre.loops.map(loop => {
      const postCompile = {};
      for (const pName of Object.keys(resolvedProfiles)) {
        if (adapter === 'clang') postCompile[pName] = matchClangLoopPost(loop, builds[pName]);
        else if (adapter === 'gcc') postCompile[pName] = matchGccLoopPost(loop, builds[pName]);
        else postCompile[pName] = matchLoopPost(loop, builds[pName]);
      }
      return { ...loop, postCompile };
    });

    // POST-line Source-of-Truth fallback: if compiler remarks report loops that pre-ast missed
    // (e.g. templates, lambdas, macros), synthesize loop entries anchored at the exact remark line.
    const coveredLine = ln => loops.some(l => ln >= l.source.loopLines[0] && ln <= l.source.loopLines[1]);
    const remarkLines = new Set();
    for (const b of Object.values(builds)) {
      if (b && b.vecByLine) {
        for (const ln of b.vecByLine.keys()) {
          if (ln > 0 && !coveredLine(ln)) remarkLines.add(ln);
        }
      }
    }
    const srcLines = pre.sourceCode.split('\n');
    for (const ln of [...remarkLines].sort((a, b) => a - b)) {
      const snippet = (srcLines[ln - 1] || '').trim();
      const synthLoop = {
        id: `remark_L${ln}`,
        fnName: `remark_L${ln}`,
        loopIndex: 0,
        targetKind: 'cpu',
        syntheticFromRemark: true,
        sourceHash: pre.sourceCode.length.toString(36),
        loopHash: `L${ln}:${snippet.length}`,
        source: {
          fnLines: [ln, ln],
          loopLines: [ln, ln],
          innerLoopLine: ln,
          snippet
        },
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
      loops.push({ ...synthLoop, postCompile });
    }

    return {
      ...pre,
      compiledAt: new Date().toISOString(),
      adapter,
      compileCommandsUsed: Boolean(compileCtx),
      profiles: Object.keys(resolvedProfiles),
      loops
    };
  } finally {
    if (cleanup) fs.rmSync(dir, { recursive: true, force: true });
  }
}
