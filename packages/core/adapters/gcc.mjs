/**
 * mouselens · GCC Post-Compile Adapter (`g++ -O3 -fopt-info-vec-all -S`)
 * Supports Linux x86_64 (AVX2/AVX-512) and ARM64 (NEON) toolchains.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { computeMemUtil } from '../ir.mjs';

let cachedGccBin = null;

export function resolveGccBin(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) return explicitPath;
  if (cachedGccBin) return cachedGccBin;
  for (const bin of ['g++', 'gcc']) {
    const res = spawnSync(bin, ['--version'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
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

/**
 * Parses GCC `-fopt-info-vec-all` output keyed by 1-based source line number.
 */
export function parseGccOptInfo(output) {
  const byLine = new Map();
  for (const rawLine of String(output || '').split(/\r?\n/)) {
    const m = rawLine.match(/:(\d+):(?:\d+:)?\s+(optimized|missed):\s+(.+)$/);
    if (!m) continue;
    const line = parseInt(m[1], 10);
    const kind = m[2];
    const msg = m[3].trim();
    const prev = byLine.get(line) || { code: 'NONE', reason: null, lanes: 1, messages: [] };
    prev.messages.push(msg);

    if (kind === 'optimized' && /loop vectorized/i.test(msg)) {
      prev.code = 'VEC';
      prev.reason = null;
      const bytesM = msg.match(/using\s+(\d+)\s+byte\s+vectors/i);
      if (bytesM) {
        const vecBytes = parseInt(bytesM[1], 10);
        prev.lanes = Math.max(prev.lanes, Math.max(1, Math.round(vecBytes / 4)));
      } else {
        prev.lanes = Math.max(prev.lanes, 4);
      }
    } else if (kind === 'missed' && prev.code !== 'VEC') {
      prev.code = 'NOVEC';
      if (!prev.reason) prev.reason = msg.slice(0, 36);
    }
    byLine.set(line, prev);
  }
  return byLine;
}

export function compileWithGcc(srcFile, workDir, profileName, extraFlags = [], { gccPath = '', cwd = null } = {}) {
  const bin = resolveGccBin(gccPath);
  if (!bin) {
    throw new Error('GCC compiler not found. Install g++ or set "mouselens.gccPath" in VS Code settings.');
  }

  const asmPath = path.join(workDir, `out_${profileName}.s`);
  const archFlags = process.arch === 'arm64' ? [] : ['-mavx2', '-mfma'];
  const args = [
    '-O3',
    ...archFlags,
    '-fopt-info-vec-all',
    '-S',
    '-o', asmPath,
    ...extraFlags,
    srcFile
  ];

  const res = spawnSync(bin, args, {
    cwd: cwd || workDir,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe']
  });
  if (res.error || res.status !== 0) {
    const detail = (res.stderr || res.stdout || res.error?.message || 'g++ failed').trim();
    throw new Error(`g++ (${profileName}) failed: ${detail.slice(0, 260)}`);
  }

  const optText = `${res.stderr || ''}\n${res.stdout || ''}`;
  const asmText = fs.existsSync(asmPath) ? fs.readFileSync(asmPath, 'utf8') : '';
  const snippet = asmText
    .split(/\r?\n/)
    .map(l => l.trim())
    .filter(l => l && !l.startsWith('.') && !l.startsWith('#'))
    .slice(0, 28);

  return {
    adapter: 'gcc',
    profile: profileName,
    compiler: `${path.basename(bin)} -O3 (${profileName})`,
    vecByLine: parseGccOptInfo(optText),
    asmSummary: {
      hasFma: /\bv?fmadd\w*|\bfmla\b/i.test(asmText),
      snippet
    }
  };
}

export function matchGccLoopPost(loopEntry, buildResult) {
  const [lStart, lEnd] = loopEntry.source.loopLines;
  const innerLine = loopEntry.source.innerLoopLine;

  let vec = buildResult.vecByLine.get(innerLine) || null;
  if (!vec) {
    for (let ln = lEnd; ln >= lStart; ln--) {
      if (buildResult.vecByLine.has(ln)) { vec = buildResult.vecByLine.get(ln); break; }
    }
  }

  const elemBytes = loopEntry.preCompile.elemBytes || 4;
  const strideElems = loopEntry.preCompile.strideElems || 1;
  const stepBytes = strideElems * elemBytes;
  const cacheUtil = computeMemUtil(strideElems, elemBytes, 64);
  const lanes = vec ? vec.lanes : 1;
  const vecCode = vec ? vec.code : 'NONE';
  const vecReason = vec ? vec.reason : null;

  let primary = 'mem-bw';
  if (cacheUtil < 0.5) primary = 'cache-waste';
  else if (vecCode === 'NOVEC' && lanes === 1) primary = 'scalar-fallback';

  return {
    status: vec ? 'observed' : 'unmatched',
    compiler: buildResult.compiler,
    vecCode,
    vecReason,
    regBits: Math.max(32, lanes * elemBytes * 8),
    lanes,
    unroll: 1,
    elemsPerIter: lanes,
    stepBytes,
    strideElems,
    cacheUtil,
    guardBranches: 0,
    hasFma: Boolean(buildResult.asmSummary?.hasFma),
    hasBranchlessMask: false,
    hasHorizontalMerge: loopEntry.preCompile.shape === 'reduce' && lanes > 1,
    hotLabel: vec ? `L${innerLine}` : 'unmatched',
    hotLoopAsm: buildResult.asmSummary?.snippet || [],
    epilogueAsm: [],
    bottleneck: {
      primary,
      arithIntensity: 0,
      memUtil: cacheUtil,
      gatherScatterOps: 0,
      depChain: 0,
      stackSpills: 0,
      occupancyPct: null
    }
  };
}
