/**
 * mouselens · GCC Post-Compile Adapter (`g++ -O3 -g1 -fopt-info-vec-all -S`)
 * Supports Linux x86_64 (AVX2/AVX-512) and ARM64 (NEON) toolchains.
 * - Filters opt-info remarks and DWARF `.file`/`.loc` instructions strictly to the target file.
 * - Computes loop-local `stackSpills`, `gatherScatterOps`, `arithIntensity`, `guardBranches`, and `asmLines`.
 */
import fs from 'node:fs';
import path from 'node:path';
import { computeMemUtil } from '../ir.mjs';
import { runProcessSync, runProcessAsync } from '../proc.mjs';
import { parseDwarfAsm, analyzeLoopDwarfAsm, matchesTargetFile } from './dwarf-asm.mjs';

let cachedGccBin = null;

export function resolveGccBin(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) return explicitPath;
  if (cachedGccBin) return cachedGccBin;
  for (const bin of ['g++', 'gcc']) {
    const res = runProcessSync(bin, ['--version']);
    if (!res.error && res.status === 0) {
      cachedGccBin = bin;
      return cachedGccBin;
    }
  }
  return null;
}

export function hasGcc(explicitPath = '') {
  return Boolean(resolveGccBin(explicitPath));
}

function summarizeGccReason(msg) {
  const s = String(msg || '').toLowerCase();
  if (s.includes('reduction') && (s.includes('float') || s.includes('unsafe'))) return 'fp-reduction';
  if (s.includes('data ref') || s.includes('alias')) return 'alias-dep';
  if (s.includes('control flow')) return 'control-flow';
  if (s.includes('not profitable') || s.includes('cost')) return 'cost-model';
  return msg.slice(0, 36);
}

/**
 * Parses GCC `-fopt-info-vec-all` output keyed by 1-based source line number.
 */
export function parseGccOptInfo(output, targetFile = null) {
  const byLine = new Map();
  for (const rawLine of String(output || '').split(/\r?\n/)) {
    const m = rawLine.match(/^(.+?):(\d+):(?:\d+:)?\s+(optimized|missed):\s+(.+)$/);
    if (!m) continue;
    const remarkFile = m[1].trim();
    if (targetFile && !matchesTargetFile(remarkFile, targetFile)) continue;

    const line = parseInt(m[2], 10);
    const kind = m[3];
    const msg = m[4].trim();
    const prev = byLine.get(line) || { code: 'NONE', reason: null, vecBytes: null, lanes: 1, messages: [] };
    prev.messages.push(msg);

    if (kind === 'optimized' && /loop vectorized/i.test(msg)) {
      prev.code = 'VEC';
      prev.reason = null;
      const bytesM = msg.match(/using\s+(\d+)\s+byte\s+vectors/i);
      if (bytesM) {
        const vb = parseInt(bytesM[1], 10);
        prev.vecBytes = Math.max(prev.vecBytes || 0, vb);
        prev.lanes = Math.max(prev.lanes, Math.max(1, Math.round(vb / 4)));
      } else {
        prev.lanes = Math.max(prev.lanes, 4);
      }
    } else if (kind === 'missed' && prev.code !== 'VEC') {
      prev.code = 'NOVEC';
      const summarized = summarizeGccReason(msg);
      if (!prev.reason || /^not vectorized/i.test(prev.reason)) {
        prev.reason = summarized;
      }
    }
    byLine.set(line, prev);
  }
  return byLine;
}

function buildGccArgs(srcFile, asmPath, extraFlags = []) {
  const hasExplicitArch = extraFlags.some(f => /^-m(?:arch|cpu|avx)=?/i.test(f));
  const archFlags = (process.arch === 'arm64' || hasExplicitArch) ? [] : ['-mavx2', '-mfma'];
  return [
    '-O3',
    '-g1',
    ...archFlags,
    '-fopt-info-vec-all',
    '-S',
    '-o', asmPath,
    ...extraFlags,
    srcFile
  ];
}

function finishGccBuild(bin, profileName, res, asmPath, targetFile) {
  if (res.error || res.status !== 0) {
    const detail = (res.stderr || res.stdout || res.error?.message || 'g++ failed').trim();
    throw new Error(`g++ (${profileName}) failed: ${detail.slice(0, 260)}`);
  }
  const optText = `${res.stderr || ''}\n${res.stdout || ''}`;
  const asmText = fs.existsSync(asmPath) ? fs.readFileSync(asmPath, 'utf8') : '';
  return {
    adapter: 'gcc',
    profile: profileName,
    compiler: `${path.basename(bin)} -O3 (${profileName})`,
    vecByLine: parseGccOptInfo(optText, targetFile),
    parsedAsm: parseDwarfAsm(asmText, targetFile)
  };
}

export function compileWithGcc(srcFile, workDir, profileName, extraFlags = [], { gccPath = '', cwd = null, targetFile = null } = {}) {
  const bin = resolveGccBin(gccPath);
  if (!bin) {
    throw new Error('GCC compiler not found. Install g++ or set "mouselens.gccPath" in VS Code settings.');
  }
  const asmPath = path.join(workDir, `out_${profileName}.s`);
  const args = buildGccArgs(srcFile, asmPath, extraFlags);
  const res = runProcessSync(bin, args, { cwd: cwd || workDir });
  return finishGccBuild(bin, profileName, res, asmPath, targetFile || path.basename(srcFile));
}

export async function compileWithGccAsync(srcFile, workDir, profileName, extraFlags = [], { gccPath = '', cwd = null, targetFile = null, signal = null } = {}) {
  const bin = resolveGccBin(gccPath);
  if (!bin) {
    throw new Error('GCC compiler not found. Install g++ or set "mouselens.gccPath" in VS Code settings.');
  }
  const asmPath = path.join(workDir, `out_${profileName}.s`);
  const args = buildGccArgs(srcFile, asmPath, extraFlags);
  const res = await runProcessAsync(bin, args, { cwd: cwd || workDir, signal });
  return finishGccBuild(bin, profileName, res, asmPath, targetFile || path.basename(srcFile));
}

function mergeGccRemarksInRange(vecByLine, lStart, lEnd) {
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
      if (r.vecBytes) merged.vecBytes = Math.max(merged.vecBytes || 0, r.vecBytes);
      merged.lanes = Math.max(merged.lanes, r.lanes);
    } else if (merged.code !== 'VEC' && r.code === 'NOVEC') {
      merged.code = 'NOVEC';
      if (!merged.reason || /^not vectorized/i.test(merged.reason)) merged.reason = r.reason;
    }
  }
  return merged;
}

export function matchGccLoopPost(loopEntry, buildResult) {
  const [lStart, lEnd] = loopEntry.source.loopLines;
  const innerLine = loopEntry.source.innerLoopLine;

  const vec = mergeGccRemarksInRange(buildResult.vecByLine, lStart, lEnd);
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
    : (vec?.vecBytes
      ? Math.max(1, Math.round(vec.vecBytes / elemBytes))
      : (loopAsm?.observedLanes || (vec?.code === 'VEC' ? Math.max(1, Math.round(16 / elemBytes)) : 1)));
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
  const regBits = loopAsm ? Math.max(loopAsm.regBits, lanes * elemBytes * 8) : Math.max(32, lanes * elemBytes * 8);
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
    unroll: 1,
    elemsPerIter: lanes,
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
