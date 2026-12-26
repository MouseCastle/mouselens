/**
 * mouselens · Clang Post-Compile Adapter (`clang++ -O2 -g1 -Rpass=loop-vectorize -S`)
 * Supports Linux x86_64 (AVX2/AVX-512), macOS Apple Silicon (ARM NEON), and Windows Clang.
 * - Filters remarks and DWARF `.file`/`.loc` instructions strictly to the target source/header file.
 * - Merges multi-line `-Rpass` / `-Rpass-missed` / `-Rpass-analysis` remarks across the full loop range.
 * - Computes loop-local `stackSpills`, `gatherScatterOps`, `arithIntensity`, `guardBranches`, and `asmLines`.
 */
import fs from 'node:fs';
import path from 'node:path';
import { computeMemUtil } from '../ir.mjs';
import { runProcessSync, runProcessAsync } from '../proc.mjs';
import { parseDwarfAsm, analyzeLoopDwarfAsm, matchesTargetFile } from './dwarf-asm.mjs';

let cachedClangBin = null;

export function resolveClangBin(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) return explicitPath;
  if (cachedClangBin) return cachedClangBin;
  for (const bin of ['clang++', 'clang']) {
    const res = runProcessSync(bin, ['--version']);
    if (!res.error && res.status === 0) {
      cachedClangBin = bin;
      return cachedClangBin;
    }
  }
  return null;
}

export function hasClang(explicitPath = '') {
  return Boolean(resolveClangBin(explicitPath));
}

function summarizeClangReason(msg) {
  const s = String(msg || '').toLowerCase();
  if (s.includes('floating-point') || (s.includes('reorder') && s.includes('float')) || (s.includes('reduction') && s.includes('fp'))) {
    return 'fp-reduction';
  }
  if (s.includes('unsafe dependent memory') || s.includes('cannot identify array bounds') || s.includes('alias')) {
    return 'alias-dep';
  }
  if (s.includes('control flow') || s.includes('branch') || s.includes('switch')) {
    return 'control-flow';
  }
  if (s.includes('not beneficial') || s.includes('cost')) {
    return 'cost-model';
  }
  if (s.includes('call') && s.includes('cannot be vectorized')) {
    return 'fn-call';
  }
  if (/^loop not vectorized\b/i.test(s)) {
    return 'loop not vectorized';
  }
  return msg.slice(0, 36);
}

function isGenericMissedReason(reason) {
  return !reason || /^loop not vectorized$/i.test(String(reason).trim());
}

/**
 * Parses Clang `-Rpass=loop-vectorize`, `-Rpass-missed=loop-vectorize`, and
 * `-Rpass-analysis=loop-vectorize` output keyed by 1-based source line number.
 * Optionally filters remarks strictly to `targetFile`.
 */
export function parseClangRemarks(output, targetFile = null) {
  const byLine = new Map();
  for (const rawLine of String(output || '').split(/\r?\n/)) {
    const m = rawLine.match(/^(.+?):(\d+):(?:\d+:)?\s+(remark|warning):\s+(.+?)\s+\[-Rpass(?:-(missed|analysis))?=loop-vectorize\]/);
    if (!m) continue;
    const remarkFile = m[1].trim();
    if (targetFile && !matchesTargetFile(remarkFile, targetFile)) continue;

    const line = parseInt(m[2], 10);
    const msg = m[4].trim();
    const kind = m[5] || 'pass'; // 'pass' | 'missed' | 'analysis'
    const prev = byLine.get(line) || {
      code: 'NONE',
      reason: null,
      lanes: 1,
      interleave: 1,
      messages: []
    };
    prev.messages.push(msg);

    if (kind === 'pass') {
      const vecM = msg.match(/vectorization width:\s*(\d+)/i);
      const ilvM = msg.match(/interleaved count:\s*(\d+)/i);
      prev.code = 'VEC';
      prev.reason = null;
      if (vecM) prev.lanes = Math.max(prev.lanes, parseInt(vecM[1], 10));
      if (ilvM) prev.interleave = Math.max(prev.interleave, parseInt(ilvM[1], 10));
    } else if (kind === 'analysis' && prev.code !== 'VEC') {
      prev.code = 'NOVEC';
      const summarized = summarizeClangReason(msg);
      if (!isGenericMissedReason(summarized) || !prev.reason) {
        prev.reason = summarized;
      }
    } else if (kind === 'missed' && prev.code !== 'VEC') {
      prev.code = 'NOVEC';
      const summarized = summarizeClangReason(msg);
      if (!prev.reason || (isGenericMissedReason(prev.reason) && !isGenericMissedReason(summarized))) {
        prev.reason = summarized;
      }
    }
    byLine.set(line, prev);
  }
  return byLine;
}

function buildClangArgs(srcFile, asmPath, extraFlags = []) {
  const hasExplicitArch = extraFlags.some(f => /^-m(?:arch|cpu|avx)=?/i.test(f));
  const archFlags = (process.arch === 'arm64' || hasExplicitArch) ? [] : ['-mavx2', '-mfma'];
  return [
    '-O2',
    '-g1',
    ...archFlags,
    '-Rpass=loop-vectorize',
    '-Rpass-missed=loop-vectorize',
    '-Rpass-analysis=loop-vectorize',
    '-S',
    '-o', asmPath,
    ...extraFlags,
    srcFile
  ];
}

function finishClangBuild(bin, profileName, res, asmPath, targetFile) {
  if (res.error || res.status !== 0) {
    const detail = (res.stderr || res.stdout || res.error?.message || 'clang++ failed').trim();
    throw new Error(`clang++ (${profileName}) failed: ${detail.slice(0, 260)}`);
  }
  const remarksText = `${res.stderr || ''}\n${res.stdout || ''}`;
  const asmText = fs.existsSync(asmPath) ? fs.readFileSync(asmPath, 'utf8') : '';
  return {
    adapter: 'clang',
    profile: profileName,
    compiler: `${path.basename(bin)} -O2 (${profileName})`,
    vecByLine: parseClangRemarks(remarksText, targetFile),
    parsedAsm: parseDwarfAsm(asmText, targetFile)
  };
}

export function compileWithClang(srcFile, workDir, profileName, extraFlags = [], { clangPath = '', cwd = null, targetFile = null } = {}) {
  const bin = resolveClangBin(clangPath);
  if (!bin) {
    throw new Error('Clang compiler not found. Install clang++ or set "mouselens.clangPath" in VS Code settings.');
  }
  const asmPath = path.join(workDir, `out_${profileName}.s`);
  const args = buildClangArgs(srcFile, asmPath, extraFlags);
  const res = runProcessSync(bin, args, { cwd: cwd || workDir });
  return finishClangBuild(bin, profileName, res, asmPath, targetFile || path.basename(srcFile));
}

export async function compileWithClangAsync(srcFile, workDir, profileName, extraFlags = [], { clangPath = '', cwd = null, targetFile = null, signal = null } = {}) {
  const bin = resolveClangBin(clangPath);
  if (!bin) {
    throw new Error('Clang compiler not found. Install clang++ or set "mouselens.clangPath" in VS Code settings.');
  }
  const asmPath = path.join(workDir, `out_${profileName}.s`);
  const args = buildClangArgs(srcFile, asmPath, extraFlags);
  const res = await runProcessAsync(bin, args, { cwd: cwd || workDir, signal });
  return finishClangBuild(bin, profileName, res, asmPath, targetFile || path.basename(srcFile));
}

/**
 * Merges all Clang remarks inside `[lStart, lEnd]` so `-Rpass` wins over missed,
 * and specific `-Rpass-analysis` reasons (e.g. `fp-reduction`) beat generic `"loop not vectorized"`.
 */
function mergeRemarksInRange(vecByLine, lStart, lEnd) {
  let merged = null;
  for (let ln = lStart; ln <= lEnd; ln++) {
    const r = vecByLine.get(ln);
    if (!r) continue;
    if (!merged) {
      merged = { ...r };
      continue;
    }
    if (r.code === 'VEC') {
      merged.code = 'VEC';
      merged.reason = null;
      merged.lanes = Math.max(merged.lanes, r.lanes);
      merged.interleave = Math.max(merged.interleave, r.interleave);
    } else if (merged.code !== 'VEC' && r.code === 'NOVEC') {
      merged.code = 'NOVEC';
      if (isGenericMissedReason(merged.reason) && !isGenericMissedReason(r.reason)) {
        merged.reason = r.reason;
      }
    }
  }
  return merged;
}

export function matchClangLoopPost(loopEntry, buildResult) {
  const [lStart, lEnd] = loopEntry.source.loopLines;
  const innerLine = loopEntry.source.innerLoopLine;

  const vec = mergeRemarksInRange(buildResult.vecByLine, lStart, lEnd);
  const elemBytes = loopEntry.preCompile.elemBytes || 4;
  const strideElems = loopEntry.preCompile.strideElems || 1;
  const stepBytes = strideElems * elemBytes;
  const cacheUtil = computeMemUtil(strideElems, elemBytes, 64);

  const loopAsm = analyzeLoopDwarfAsm(buildResult.parsedAsm, [lStart, lEnd], elemBytes, {
    restrict: loopEntry.preCompile?.restrict !== false
  });

  const hasSymbolicStride = loopEntry.preCompile?.runtimeStrideKind === 'parametric-stride';
  const hasConditionalIdiom = Boolean(loopAsm?.libcCopyIdiom && loopAsm?.hasConditionalIdiom);
  const isUnconditionalIdiom = Boolean(loopAsm?.libcCopyIdiom) && !hasConditionalIdiom;
  const lanes = (isUnconditionalIdiom || hasConditionalIdiom)
    ? 1
    : (vec ? vec.lanes : (loopAsm ? loopAsm.observedLanes : 1));
  const unroll = vec ? vec.interleave : 1;
  const regBits = loopAsm ? Math.max(loopAsm.regBits, lanes * elemBytes * 8) : Math.max(32, lanes * elemBytes * 8);
  const vecCode = isUnconditionalIdiom
    ? `IDIOMS:${loopAsm.libcCopyIdiom}`
    : (hasConditionalIdiom
      ? `IDIOMS:${loopAsm.libcCopyIdiom} (conditional)`
      : (vec ? vec.code : 'NONE'));
  const hasConditionalVec = Boolean(
    hasSymbolicStride && !isUnconditionalIdiom && !hasConditionalIdiom &&
    (vecCode === 'VEC' || lanes > 1 || loopAsm?.versionedLoop?.dualLoop)
  );
  const isScopedRuntimeStride = Boolean(hasSymbolicStride && !isUnconditionalIdiom);
  const vecReason = isUnconditionalIdiom
    ? null
    : (hasConditionalIdiom
      ? (hasSymbolicStride ? 'conditional-idiom:stride==1-fastpath+scalar-strided-fallback' : 'conditional-idiom:fastpath+scalar-fallback')
      : (vec ? vec.reason : null));
  const effCacheUtil = isUnconditionalIdiom
    ? 1.0
    : (isScopedRuntimeStride ? null : cacheUtil);
  const effStrideElems = isUnconditionalIdiom
    ? 1
    : (isScopedRuntimeStride ? null : strideElems);
  const effStepBytes = isUnconditionalIdiom
    ? elemBytes
    : (isScopedRuntimeStride ? null : stepBytes);
  const hasFastPathEstimate = hasConditionalIdiom || hasConditionalVec;
  const cacheUtilScope = hasFastPathEstimate
    ? 'fast-path-only'
    : (isScopedRuntimeStride ? 'undetermined' : 'loop');
  const fastPathCacheUtil = hasFastPathEstimate ? 1.0 : null;

  const stackSpills = loopAsm ? loopAsm.stackSpills : 0;
  const gatherScatterOps = loopAsm ? loopAsm.gatherScatterOps : 0;
  const guardBranches = (hasConditionalIdiom || (hasConditionalVec && loopAsm?.hasStrideOneGuard))
    ? Math.max(1, loopAsm?.guardBranches || 0)
    : (loopAsm ? loopAsm.guardBranches : 0);
  const depChain = loopAsm ? loopAsm.depChain : 0;
  const arithIntensity = loopAsm ? loopAsm.arithIntensity : 0;

  const aliasCond = Boolean(loopAsm?.versionedLoop?.aliasGuarded || loopEntry.preCompile?.restrict === false);
  const vecGuardCondition = loopAsm?.hasStrideOneGuard
    ? (aliasCond ? 'stride==1 && no-alias' : 'stride==1')
    : (aliasCond ? 'runtime-stride && no-alias' : 'runtime-guard');

  const versionedLoop = isUnconditionalIdiom
    ? null
    : (hasConditionalIdiom
      ? {
        ...(loopAsm.versionedLoop || { dualLoop: true, conditionalIdiom: loopAsm.libcCopyIdiom }),
        fallbackPath: hasSymbolicStride ? 'scalar-strided-loop' : (loopAsm.versionedLoop?.fallbackPath || 'scalar-loop'),
        fastPathStrideElems: 1,
        fastPathCacheUtil: 1.0,
        estimateScope: 'fast-path-only'
      }
      : (hasConditionalVec && loopAsm?.versionedLoop
        ? {
          ...loopAsm.versionedLoop,
          fastPath: vecCode === 'VEC' ? 'VEC' : `${lanes}x-simd`,
          fallbackPath: 'scalar-strided-loop',
          guardCondition: vecGuardCondition,
          fastPathStrideElems: 1,
          fastPathCacheUtil: 1.0,
          estimateScope: 'fast-path-only'
        }
        : (loopAsm?.versionedLoop || null)));

  let primary = 'mem-bw';
  if (isUnconditionalIdiom) primary = 'mem-bw';
  else if (isScopedRuntimeStride) primary = 'runtime-stride';
  else if (hasConditionalIdiom) primary = 'scalar-fallback';
  else if (gatherScatterOps >= 2 || (loopEntry.preCompile.layoutOrder === 'aos' && lanes > 1)) primary = 'gather-scatter';
  else if (effCacheUtil !== null && effCacheUtil < 0.5) primary = 'cache-waste';
  else if (vecCode === 'NOVEC' && lanes === 1) primary = 'scalar-fallback';
  else if (depChain >= 2 && lanes === 1) primary = 'latency-chain';
  else if (stackSpills > 0) primary = 'reg-spill';
  else if (arithIntensity >= 1.5) primary = 'compute';

  return {
    status: (vec || loopAsm) ? 'observed' : 'unmatched',
    compiler: buildResult.compiler,
    vecCode,
    vecReason,
    isLibcCopyIdiom: isUnconditionalIdiom,
    isConditionalLibcIdiom: hasConditionalIdiom,
    idiomFastPath: (isUnconditionalIdiom || hasConditionalIdiom) ? loopAsm.libcCopyIdiom : null,
    cacheUtilScope,
    fastPathCacheUtil,
    regBits,
    lanes,
    unroll,
    elemsPerIter: lanes * unroll,
    stepBytes: effStepBytes,
    strideElems: effStrideElems,
    cacheUtil: effCacheUtil,
    guardBranches,
    versionedLoop,
    hasFma: Boolean(loopAsm?.hasFma),
    hasBranchlessMask: Boolean(loopAsm?.hasBranchlessMask),
    hasHorizontalMerge: loopEntry.preCompile.shape === 'reduce' && lanes > 1,
    hotLabel: (vec || loopAsm) ? `L${innerLine}` : 'unmatched',
    hotLoopAsm: loopAsm ? loopAsm.hotLoopAsm : [],
    asmLines: loopAsm ? loopAsm.asmLines : [],
    epilogueAsm: [],
    bottleneck: {
      primary,
      arithIntensity,
      memUtil: effCacheUtil,
      gatherScatterOps,
      depChain,
      stackSpills,
      occupancyPct: null
    }
  };
}
