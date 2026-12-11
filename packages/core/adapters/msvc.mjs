/**
 * mouselens · MSVC Post-Compile Adapter (`cl.exe /O2 /arch:AVX2 /Qvec-report:2 /FAs`)
 * Maps each loop by exact source line number (`; Line N :` in .asm & `(N) : info C5001/C5002`)
 * so a single function containing multiple independent loops gets exact per-loop POST facts.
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
      if (loopBody.length >= 28) break;
    }

    // Inspect instructions inside this loop block
    const hasYmm = loopBody.some(l => /\bymm\d+\b/i.test(l));
    const hasPackedXmm = !hasYmm && loopBody.some(l => /\bv?(?:add|mul|sub|max|min|fmadd|movu)ps\s+xmm/i.test(l));
    const hasFma = loopBody.some(l => /\bvfmadd/i.test(l));
    const hasBranchlessMask = loopBody.some(l => /\b(?:vmaxps|vminps|vblendvps|vcmp|vpmax)/i.test(l));
    const hasScalarBranch = loopBody.some(l => /\b(?:v?u?comiss|v?u?comisd)\b/i.test(l));
    const hasGather = loopBody.some(l => /\bvgather/i.test(l));

    const regBits = hasYmm ? 256 : (hasPackedXmm ? 128 : 32);
    const lanes = regBits / 32;

    const addIter = loopBody.find(l => /^\badd\s+r\w+,\s*(\d+)/i.test(l));
    const leaStep = loopBody.find(l => /^\blea\s+r\w+,\s*QWORD PTR \[r\w+\+(\d+)\]/i.test(l));
    const fpOps = loopBody.filter(l => /^\bv?(?:add|mul|sub|div|fmadd\d*)(?:ps|ss|pd|sd)\b/i.test(l)).length;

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
      hasFma,
      hasBranchlessMask,
      hasScalarBranch,
      hasGather,
      guardBranches: localGuards || (asmLoops.length === 0 ? totalProcGuardBranches : 0),
      hasHorizontalMerge: epilogueLines.length > 0,
      hotLoopAsm: loopBody,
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

export function matchLoopPost(loopEntry, buildResult) {
  const [lStart, lEnd] = loopEntry.source.loopLines;
  const innerLine = loopEntry.source.innerLoopLine;

  // Find vectorizer report on innerLine first, then any line inside [lStart, lEnd]
  let vec = buildResult.vecByLine.get(innerLine) || null;
  if (!vec) {
    for (let ln = lStart; ln <= lEnd; ln++) {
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

  if (!best) {
    // Honest uncertainty: loop was fused, unrolled away, or eliminated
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
      cacheUtil: computeMemUtil(loopEntry.preCompile.strideElems, loopEntry.preCompile.elemBytes, 64),
      guardBranches: 0,
      hasFma: false,
      hasBranchlessMask: false,
      hasHorizontalMerge: false,
      hotLabel: 'unmatched',
      hotLoopAsm: [],
      epilogueAsm: []
    };
  }

  // If MSVC used symbolic column-major register stride (`lea rax, [rax + rdx*4]`), preserve symbolic stride
  const strideElems = loopEntry.preCompile.symbolicStride
    ? loopEntry.preCompile.strideElems
    : Math.max(1, Math.round(best.stepBytes / loopEntry.preCompile.elemBytes));
  const stepBytes = loopEntry.preCompile.symbolicStride ? strideElems * loopEntry.preCompile.elemBytes : best.stepBytes;
  const cacheUtil = computeMemUtil(strideElems, loopEntry.preCompile.elemBytes, 64);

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
    epilogueAsm: best.epilogueAsm
  };
}
