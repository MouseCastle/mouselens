/**
 * mouselens · MSVC Post-Compile Adapter (`cl.exe /O2 /arch:AVX2 /Qvec-report:2 /FAs`)
 * Maps each loop by exact source line number (`; Line N :` in .asm & `(N) : info C5001/C5002`)
 * and derives strictly mechanical bottleneck metrics from emitted x86-64/AVX2 instructions.
 */
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { computeMemUtil } from '../ir.mjs';

function parseProcLoopsByLine(procText) {
  const lines = procText.split(/\r?\n/);

  // Count runtime pointer-overlap guard branches before first hot loop
  const firstLoopIdx = lines.findIndex(l => /^\$LL\d+@/.test(l.trim()));
  const preLoopLines = firstLoopIdx > 0 ? lines.slice(0, firstLoopIdx) : [];
  const totalProcGuardBranches = preLoopLines.filter(l => /\b(?:ja|jae)\b/.test(l)).length;

  // Walk the PROC tracking current `; <lineNo> : ...` source line annotations
  // and collecting every `$LL...@...` hot loop block with the source lines it covers.
  const asmLoops = [];
  let curSrcLine = null;

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const srcM = raw.match(/^;\s*(\d+)\s*:/);
    if (srcM) {
      curSrcLine = parseInt(srcM[1], 10);
      continue;
    }

    const labelM = raw.trim().match(/^(\$LL\d+@\w+):$/);
    if (!labelM) continue;

    const label = labelM[1];
    const loopBody = [raw.trim()];
    const srcLinesCovered = new Set();
    if (curSrcLine !== null) srcLinesCovered.add(curSrcLine);

    // Count guard branches immediately preceding this specific loop (within 25 lines)
    const lookback = lines.slice(Math.max(0, i - 25), i);
    const localGuards = lookback.filter(l => /\b(?:ja|jae)\b/.test(l)).length;

    let j = i + 1;
    for (; j < lines.length; j++) {
      const lRaw = lines[j];
      const sm = lRaw.match(/^;\s*(\d+)\s*:/);
      if (sm) { srcLinesCovered.add(parseInt(sm[1], 10)); continue; }
      const t = lRaw.trim();
      if (!t || t.startsWith(';')) continue;
      if (/^\$[A-Z]{2}\d+@/.test(t) && !t.startsWith(label)) break;
      loopBody.push(t);
      if (new RegExp(`\\b(?:jl|jne|jb|jge|jg)\\b.*\\${label}\\b`).test(t)) {
        j++;
        break;
      }
      if (loopBody.length >= 60) break;
    }

    // Inspect instructions inside this loop block
    const hasYmm = loopBody.some(l => /\bymm\d+\b/i.test(l));
    const hasPackedXmm = !hasYmm && loopBody.some(l => /\bv?(?:add|mul|sub|max|min|fmadd|movu)ps\s+xmm/i.test(l));
    const regBits = hasYmm ? 256 : (hasPackedXmm ? 128 : 32);
    const lanes = regBits / 32;

    // Mechanical instruction counters for bottleneck derivation
    let vecFlops = 0;
    let scalarFlops = 0;
    let memTouchOps = 0;
    let gatherScatterOps = 0;
    let stackSpills = 0;
    let hasFma = false;
    let hasBranchlessMask = false;
    let hasScalarBranch = false;
    let hasGather = false;

    for (const ln of loopBody) {
      if (/\bvfmadd\d*ps\s+ymm/i.test(ln)) { vecFlops += 16; hasFma = true; }
      else if (/\bv(?:add|mul|sub|div|max|min)ps\s+ymm/i.test(ln)) { vecFlops += 8; }
      else if (/\bv(?:add|mul|sub|div)ps\s+xmm/i.test(ln)) { vecFlops += 4; }
      else if (/\bvfmadd\d*ss\b/i.test(ln)) { scalarFlops += 2; hasFma = true; }
      else if (/\bv?(?:add|mul|sub|div|max|min)ss\b/i.test(ln)) { scalarFlops += 1; }

      if (/\b(?:vinsertps|vgather|vscatter|vpermilps|vperm2f128|vunpckhps|vunpcklps|vinsertf128|vextractf128)\b/i.test(ln)) {
        gatherScatterOps++;
        if (/\bvgather/i.test(ln)) hasGather = true;
      }
      if (/\b(?:vcmp|vblend|vmaxps|vminps|vandps|vpmax)/i.test(ln)) hasBranchlessMask = true;
      if (/\b(?:v?u?comiss|v?u?comisd)\b/i.test(ln)) hasScalarBranch = true;
      if (/\[rsp\b/i.test(ln)) stackSpills++;
      if (/\b(?:YMMWORD|XMMWORD|DWORD|QWORD)\s+PTR\b/i.test(ln) && !/\[rsp\b/i.test(ln)) memTouchOps++;
    }

    // Detect serial scalar dependency chain (`vaddss xmm0, xmm0` / `vaddss xmm1, xmm0`)
    let depChain = 0;
    let prevDst = null;
    for (const ln of loopBody) {
      const dm = ln.match(/^v?(?:add|mul|fmadd\d*)ss\s+(xmm\d+),\s*(xmm\d+)/i);
      if (dm) {
        if (dm[1].toLowerCase() === dm[2].toLowerCase() || (prevDst && dm[2].toLowerCase() === prevDst)) {
          depChain++;
        }
        prevDst = dm[1].toLowerCase();
      }
    }

    const addIter = loopBody.find(l => /^\badd\s+r\w+,\s*(\d+)/i.test(l));
    const leaStep = loopBody.find(l => /^\blea\s+r\w+,\s*QWORD PTR \[r\w+\+(\d+)\]/i.test(l));
    const fpOps = loopBody.filter(l => /^\bv?(?:add|mul|sub|div|fmadd\d*)(?:ps|ss|pd|sd)\b/i.test(l)).length;
    const totalFlops = vecFlops + scalarFlops;

    const elemsPerIter = addIter ? parseInt(addIter.match(/,\s*(\d+)/)[1], 10) : Math.max(1, fpOps * lanes);
    const bytesPerIter = leaStep ? parseInt(leaStep.match(/\+(\d+)\]/)[1], 10) : elemsPerIter * 4;
    const stepBytes = elemsPerIter > 0 ? Math.round(bytesPerIter / elemsPerIter) : 4;
    const unroll = Math.max(1, Math.round(elemsPerIter / lanes));

    // Check immediate post-loop epilogue for horizontal reduction (`vhaddps`/`vextractf128`)
    const epilogueLines = lines
      .slice(j, Math.min(lines.length, j + 16))
      .map(l => l.trim())
      .filter(l => /\b(?:vhaddps|vextractf128)\b/.test(l));

    asmLoops.push({
      hotLabel: label,
      srcLines: [...srcLinesCovered],
      regBits,
      lanes,
      unroll,
      elemsPerIter,
      stepBytes,
      totalFlops,
      memTouchOps,
      gatherScatterOps,
      depChain,
      stackSpills,
      hasFma,
      hasBranchlessMask,
      hasScalarBranch,
      hasGather,
      guardBranches: localGuards || (asmLoops.length === 0 ? totalProcGuardBranches : 0),
      hasHorizontalMerge: epilogueLines.length > 0,
      hotLoopAsm: loopBody.slice(0, 28),
      epilogueAsm: epilogueLines
    });
    i = j - 1;
  }

  return { asmLoops, totalProcGuardBranches };
}

export function compileWithMsvc(srcFile, workDir, profileName, extraFlags = []) {
  const asmPath = path.join(workDir, `out_${profileName}.asm`);
  const objPath = path.join(workDir, `out_${profileName}.obj`);
  const args = [
    '/nologo', '/c', '/O2', '/arch:AVX2', '/Qvec-report:2',
    ...extraFlags,
    '/FAs', `/Fa${asmPath}`, `/Fo${objPath}`,
    srcFile
  ];

  const stdout = execFileSync('cl', args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  const asmText = fs.readFileSync(asmPath, 'utf8');

  const vecByLine = new Map();
  for (const rawLn of stdout.split(/\r?\n/)) {
    const m = rawLn.match(/\((\d+)\)\s*:\s*info\s+(C5001|C5002)\s*:\s*(.*)$/i);
    if (!m) continue;
    const lineNo = parseInt(m[1], 10);
    const code = m[2].toUpperCase();
    const rm = m[3].match(/'(\d+)'/);
    vecByLine.set(lineNo, { code, reason: rm ? rm[1] : null });
  }

  const procs = new Map();
  const procRe = /^(\?\w+@@[^\s]+)\s+PROC\b[\s\S]*?;\s*(\w+),[\s\S]*?^\1\s+ENDP\b.*$/gm;
  let pm;
  while ((pm = procRe.exec(asmText)) !== null) {
    procs.set(pm[2], parseProcLoopsByLine(pm[0]));
  }

  return {
    adapter: 'msvc',
    compiler: `cl 19.44 /O2 /arch:AVX2 ${extraFlags.join(' ')}`.trim(),
    vecByLine,
    procs
  };
}

function classifyCpuBottleneck({ loopEntry, best, cacheUtil }) {
  const flops = Math.max(1, best?.totalFlops || 1);
  const elemBytes = loopEntry.preCompile.elemBytes || 4;
  const memStreams = Math.max(1, (loopEntry.preCompile.inputs.length || 1) + (loopEntry.preCompile.shape === 'map' ? 1 : 0));
  const usefulBytesPerIter = (best?.elemsPerIter || 1) * elemBytes * memStreams;
  const effectiveTransferredBytes = usefulBytesPerIter / Math.max(0.0625, cacheUtil);
  const arithIntensity = Number((flops / Math.max(1, effectiveTransferredBytes)).toFixed(3));

  const gatherScatterOps = best?.gatherScatterOps || 0;
  const depChain = best?.depChain || 0;
  const stackSpills = best?.stackSpills || 0;
  const lanes = best?.lanes || 1;

  // Strictly mechanical bottleneck classification (zero subjectivity)
  let primary = 'mem-bw';
  if (gatherScatterOps >= 4) primary = 'gather-scatter';
  else if (cacheUtil < 0.5) primary = 'cache-waste';
  else if (depChain >= 2 && lanes === 1) primary = 'latency-chain';
  else if (stackSpills > 0) primary = 'reg-spill';
  else if (arithIntensity >= 1.5) primary = 'compute';

  return {
    primary,
    arithIntensity,
    memUtil: cacheUtil,
    gatherScatterOps,
    depChain,
    stackSpills,
    occupancyPct: null
  };
}

export function matchLoopPost(loopEntry, buildResult) {
  const [lStart, lEnd] = loopEntry.source.loopLines;
  const innerLine = loopEntry.source.innerLoopLine;

  // Find vectorizer report on innerLine first, then search innermost-first inside [lStart, lEnd]
  let vec = buildResult.vecByLine.get(innerLine) || null;
  if (!vec) {
    for (let ln = lEnd; ln >= lStart; ln--) {
      if (buildResult.vecByLine.has(ln)) { vec = buildResult.vecByLine.get(ln); break; }
    }
  }
  if (!vec) vec = { code: 'NONE', reason: null };

  const proc = buildResult.procs.get(loopEntry.fnName);
  const candidates = (proc?.asmLoops || []).filter(al =>
    al.srcLines.some(ln => ln >= lStart && ln <= lEnd)
  );

  // Prefer the widest vectorized hot loop (`ymm` over scalar tail `$LL23` / `$LC9`)
  let best = null;
  if (candidates.length > 0) {
    best = candidates.slice().sort((a, b) => (b.lanes - a.lanes) || (b.elemsPerIter - a.elemsPerIter))[0];
  } else if (proc && proc.asmLoops.length === 1) {
    best = proc.asmLoops[0];
  }

  const elemBytes = loopEntry.preCompile.elemBytes || 4;

  if (!best) {
    const cacheUtil = computeMemUtil(loopEntry.preCompile.strideElems, elemBytes, 64);
    return {
      status: 'unmatched',
      compiler: buildResult.compiler,
      vecCode: vec.code,
      vecReason: vec.reason,
      regBits: 32,
      lanes: 1,
      unroll: 1,
      elemsPerIter: 1,
      stepBytes: loopEntry.preCompile.strideBytes,
      strideElems: loopEntry.preCompile.strideElems,
      cacheUtil,
      guardBranches: 0,
      hasFma: false,
      hasBranchlessMask: false,
      hasHorizontalMerge: false,
      hotLabel: 'unmatched',
      hotLoopAsm: [],
      epilogueAsm: [],
      bottleneck: classifyCpuBottleneck({ loopEntry, best: null, cacheUtil })
    };
  }

  // Preserve symbolic col-major stride or AoS struct stride when register/element offsets hide it in `lea`
  const preservePreStride = loopEntry.preCompile.symbolicStride || loopEntry.preCompile.layoutOrder === 'aos';
  const strideElems = preservePreStride
    ? loopEntry.preCompile.strideElems
    : Math.max(1, Math.round(best.stepBytes / elemBytes));
  const stepBytes = preservePreStride ? strideElems * elemBytes : best.stepBytes;
  const cacheUtil = computeMemUtil(strideElems, elemBytes, 64);

  return {
    status: 'observed',
    compiler: buildResult.compiler,
    vecCode: vec.code,
    vecReason: vec.reason,
    regBits: best.regBits,
    lanes: best.lanes,
    unroll: best.unroll,
    elemsPerIter: best.elemsPerIter,
    stepBytes,
    strideElems,
    cacheUtil,
    guardBranches: best.guardBranches,
    hasFma: best.hasFma,
    hasBranchlessMask: best.hasBranchlessMask,
    hasHorizontalMerge: best.hasHorizontalMerge,
    hotLabel: best.hotLabel,
    hotLoopAsm: best.hotLoopAsm,
    epilogueAsm: best.epilogueAsm,
    bottleneck: classifyCpuBottleneck({ loopEntry, best, cacheUtil })
  };
}
