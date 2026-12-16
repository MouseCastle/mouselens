/**
 * mouselens · Clang Post-Compile Adapter (`clang++ -O2 -Rpass=loop-vectorize -S`)
 * Supports Linux x86_64 (AVX2/AVX-512), macOS Apple Silicon (ARM NEON), and Windows Clang.
 * Extracts vectorization width, interleaving factor, missed reasons, and assembly snippet.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { computeMemUtil } from '../ir.mjs';

let cachedClangBin = null;

export function resolveClangBin(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) return explicitPath;
  if (cachedClangBin) return cachedClangBin;
  for (const bin of ['clang++', 'clang']) {
    const res = spawnSync(bin, ['--version'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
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

/**
 * Parses Clang `-Rpass=loop-vectorize`, `-Rpass-missed=loop-vectorize`, and
 * `-Rpass-analysis=loop-vectorize` output keyed by 1-based source line number.
 */
export function parseClangRemarks(output) {
  const byLine = new Map();
  for (const rawLine of String(output || '').split(/\r?\n/)) {
    const m = rawLine.match(/:(\d+):(?:\d+:)?\s+(remark|warning):\s+(.+?)\s+\[-Rpass(?:-(missed|analysis))?=loop-vectorize\]/);
    if (!m) continue;
    const line = parseInt(m[1], 10);
    const msg = m[3].trim();
    const kind = m[4] || 'pass'; // 'pass' | 'missed' | 'analysis'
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
    } else if (kind === 'missed' && prev.code !== 'VEC') {
      prev.code = 'NOVEC';
      if (!prev.reason) prev.reason = summarizeClangReason(msg);
    } else if (kind === 'analysis' && prev.code !== 'VEC') {
      prev.code = 'NOVEC';
      prev.reason = summarizeClangReason(msg);
    }
    byLine.set(line, prev);
  }
  return byLine;
}

function summarizeClangReason(msg) {
  const s = String(msg || '').toLowerCase();
  if (s.includes('floating-point') || s.includes('cannot identify array bounds') === false && s.includes('reduction') && s.includes('fp')) return 'fp-reduction';
  if (s.includes('unsafe dependent memory') || s.includes('alias')) return 'alias-dep';
  if (s.includes('control flow') || s.includes('branch')) return 'control-flow';
  if (s.includes('not beneficial') || s.includes('cost')) return 'cost-model';
  if (s.includes('call')) return 'fn-call';
  return msg.slice(0, 36);
}

function extractAsmSummary(asmText) {
  const lines = String(asmText || '').split(/\r?\n/);
  const hasFma = /\bv?fmadd\w*|\bfmla\b/i.test(asmText);
  const hasAvx512 = /\b%zmm\d+\b|\bzmm\d+\b/i.test(asmText);
  const hasAvx2 = /\b%ymm\d+\b|\bymm\d+\b/i.test(asmText);
  const hasNeon = /\bv\d+\.4s\b|\bv\d+\.2d\b/i.test(asmText);
  const stackSpills = (asmText.match(/#\s*\d+-byte\s+(?:Folded\s+)?(?:Spill|Reload)/gi) || []).length;
  const snippet = lines
    .map(l => l.trim())
    .filter(l => l && !l.startsWith('.') && !l.startsWith('#') && !l.startsWith(';'))
    .slice(0, 28);
  return { hasFma, hasAvx512, hasAvx2, hasNeon, stackSpills, snippet };
}

export function compileWithClang(srcFile, workDir, profileName, extraFlags = [], { clangPath = '', cwd = null } = {}) {
  const bin = resolveClangBin(clangPath);
  if (!bin) {
    throw new Error('Clang compiler not found. Install clang++ or set "mouselens.clangPath" in VS Code settings.');
  }

  const asmPath = path.join(workDir, `out_${profileName}.s`);
  const archFlags = process.arch === 'arm64' ? [] : ['-mavx2', '-mfma'];
  const args = [
    '-O2',
    ...archFlags,
    '-Rpass=loop-vectorize',
    '-Rpass-missed=loop-vectorize',
    '-Rpass-analysis=loop-vectorize',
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
    const detail = (res.stderr || res.stdout || res.error?.message || 'clang++ failed').trim();
    throw new Error(`clang++ (${profileName}) failed: ${detail.slice(0, 260)}`);
  }

  const remarksText = `${res.stderr || ''}\n${res.stdout || ''}`;
  const asmText = fs.existsSync(asmPath) ? fs.readFileSync(asmPath, 'utf8') : '';

  return {
    adapter: 'clang',
    profile: profileName,
    compiler: `${path.basename(bin)} -O2 (${profileName})`,
    vecByLine: parseClangRemarks(remarksText),
    asmSummary: extractAsmSummary(asmText)
  };
}

export function matchClangLoopPost(loopEntry, buildResult) {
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
  const asm = buildResult.asmSummary || { hasFma: false, stackSpills: 0, snippet: [] };

  const lanes = vec ? vec.lanes : 1;
  const unroll = vec ? vec.interleave : 1;
  const regBits = lanes * elemBytes * 8;
  const vecCode = vec ? vec.code : 'NONE';
  const vecReason = vec ? vec.reason : null;

  let primary = 'mem-bw';
  if (cacheUtil < 0.5) primary = 'cache-waste';
  else if (asm.stackSpills > 0) primary = 'reg-spill';
  else if (vecCode === 'NOVEC' && lanes === 1) primary = 'scalar-fallback';

  return {
    status: vec ? 'observed' : 'unmatched',
    compiler: buildResult.compiler,
    vecCode,
    vecReason,
    regBits: Math.max(32, regBits),
    lanes,
    unroll,
    elemsPerIter: lanes * unroll,
    stepBytes,
    strideElems,
    cacheUtil,
    guardBranches: 0,
    hasFma: asm.hasFma,
    hasBranchlessMask: false,
    hasHorizontalMerge: loopEntry.preCompile.shape === 'reduce' && lanes > 1,
    hotLabel: vec ? `L${innerLine}` : 'unmatched',
    hotLoopAsm: asm.snippet,
    epilogueAsm: [],
    bottleneck: {
      primary,
      arithIntensity: 0,
      memUtil: cacheUtil,
      gatherScatterOps: 0,
      depChain: 0,
      stackSpills: asm.stackSpills,
      occupancyPct: null
    }
  };
}
