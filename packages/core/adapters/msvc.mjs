/**
 * mouselens · MSVC Post-Compile Adapter (`cl.exe /O2 /arch:AVX2 /Qvec-report:2 /FAs`)
 * - Auto-discovers MSVC via PATH, explicit `compilerPath`, or Windows `vswhere.exe` + `vcvars64.bat`
 *   so installed VS Code `.vsix` works even when launched outside a Developer Command Prompt.
 * - Maps each loop by exact source line number and derives strictly mechanical bottleneck metrics.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { computeMemUtil } from '../ir.mjs';
import { runProcessSync, runProcessAsync } from '../proc.mjs';
import { matchesTargetFile } from './dwarf-asm.mjs';

let cachedMsvcEnv = null;
let cachedMsvcBin = null;
let cachedMsvcVersion = null;

function findVsInstallViaVswhere() {
  if (process.platform !== 'win32') return null;
  const vswhere = path.join(
    process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)',
    'Microsoft Visual Studio', 'Installer', 'vswhere.exe'
  );
  if (fs.existsSync(vswhere)) {
    const res = spawnSync(
      vswhere,
      ['-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }
    );
    const installDir = (res.stdout || '').trim().split(/\r?\n/)[0];
    if (installDir && fs.existsSync(installDir)) return installDir;
  }
  const pf = process.env.ProgramFiles || 'C:\\Program Files';
  for (const year of ['2022', '2019']) {
    for (const ed of ['Community', 'Professional', 'Enterprise', 'BuildTools']) {
      const dir = path.join(pf, 'Microsoft Visual Studio', year, ed);
      if (fs.existsSync(path.join(dir, 'VC', 'Auxiliary', 'Build', 'vcvars64.bat'))) {
        return dir;
      }
    }
  }
  return null;
}

function captureVcvars64Env(vsInstallDir) {
  const vcvars = path.join(vsInstallDir, 'VC', 'Auxiliary', 'Build', 'vcvars64.bat');
  if (!fs.existsSync(vcvars)) return null;
  const res = spawnSync(
    'cmd.exe',
    ['/d', '/s', '/c', `"call "${vcvars}" >nul 2>&1 && set"`],
    { encoding: 'utf8', windowsVerbatimArguments: true, stdio: ['ignore', 'pipe', 'pipe'] }
  );
  if (res.status !== 0 || !res.stdout) return null;
  const env = { ...process.env };
  for (const line of res.stdout.split(/\r?\n/)) {
    const idx = line.indexOf('=');
    if (idx > 0) env[line.slice(0, idx)] = line.slice(idx + 1);
  }
  return env;
}

function findClExeInVsInstall(vsInstallDir) {
  const msvcRoot = path.join(vsInstallDir, 'VC', 'Tools', 'MSVC');
  if (!fs.existsSync(msvcRoot)) return null;
  const vers = fs.readdirSync(msvcRoot).sort().reverse();
  for (const v of vers) {
    const candidate = path.join(msvcRoot, v, 'bin', 'Hostx64', 'x64', 'cl.exe');
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

function probeClVersion(bin, env) {
  const res = spawnSync(bin, [], { env, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  if (res.error) return null;
  const text = `${res.stderr || ''}\n${res.stdout || ''}`;
  // Locale-agnostic match (works across English "Version", Korean "버전", Japanese, etc.)
  const m = text.match(/\b(\d{2}\.\d+(?:\.\d+)?)\b/);
  if (m) return m[1];
  return /Microsoft/i.test(text) ? 'cl' : null;
}

export function resolveMsvcToolchain(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) {
    const binDir = path.dirname(explicitPath);
    const env = { ...process.env, PATH: `${binDir}${path.delimiter}${process.env.PATH || ''}` };
    const ver = probeClVersion(explicitPath, env);
    return { bin: explicitPath, binDir, env, version: ver || 'cl' };
  }

  if (cachedMsvcBin && cachedMsvcEnv) {
    return {
      bin: cachedMsvcBin,
      binDir: path.isAbsolute(cachedMsvcBin) ? path.dirname(cachedMsvcBin) : null,
      env: cachedMsvcEnv,
      version: cachedMsvcVersion || 'cl'
    };
  }

  // Fast path: `cl` already on PATH AND INCLUDE/LIB configured (Developer Prompt)
  const hasIncludeEnv = Boolean((process.env.INCLUDE || process.env.Include || '').trim());
  const hasLibEnv = Boolean((process.env.LIB || process.env.Lib || '').trim());
  const directVer = (hasIncludeEnv && hasLibEnv) ? probeClVersion('cl', process.env) : null;
  if (directVer) {
    // Also locate absolute cl.exe path via `where cl` for CUDA `-ccbin` if needed
    let resolvedBin = 'cl';
    if (process.platform === 'win32') {
      const w = spawnSync('where', ['cl'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
      const first = (w.stdout || '').trim().split(/\r?\n/)[0];
      if (first && fs.existsSync(first)) resolvedBin = first;
    }
    cachedMsvcBin = resolvedBin;
    cachedMsvcEnv = process.env;
    cachedMsvcVersion = directVer;
    return {
      bin: resolvedBin,
      binDir: path.isAbsolute(resolvedBin) ? path.dirname(resolvedBin) : null,
      env: process.env,
      version: directVer
    };
  }

  // Fallback: locate Visual Studio Build Tools via vswhere.exe + vcvars64.bat
  const vsDir = findVsInstallViaVswhere();
  if (vsDir) {
    const vcEnv = captureVcvars64Env(vsDir);
    const clBin = findClExeInVsInstall(vsDir) || 'cl';
    const env = vcEnv || (path.isAbsolute(clBin)
      ? { ...process.env, PATH: `${path.dirname(clBin)}${path.delimiter}${process.env.PATH || ''}` }
      : process.env);
    const ver = probeClVersion(clBin, env);
    if (ver) {
      cachedMsvcBin = clBin;
      cachedMsvcEnv = env;
      cachedMsvcVersion = ver;
      return {
        bin: clBin,
        binDir: path.isAbsolute(clBin) ? path.dirname(clBin) : null,
        env,
        version: ver
      };
    }
  }

  throw new Error(
    'MSVC cl.exe not found. Install Visual Studio C++ Build Tools or set "mouselens.msvcPath" in VS Code settings.'
  );
}

export function hasMsvc(explicitPath = '') {
  try {
    resolveMsvcToolchain(explicitPath);
    return true;
  } catch {
    return false;
  }
}

function parseProcLoopsByLine(procText) {
  const lines = procText.split(/\r?\n/);

  const firstLoopIdx = lines.findIndex(l => /^\$LL\d+@/.test(l.trim()));
  const preLoopLines = firstLoopIdx > 0 ? lines.slice(0, firstLoopIdx) : [];
  const totalProcGuardBranches = preLoopLines.filter(l => /\b(?:ja|jae)\b/.test(l)).length;

  const asmLoops = [];
  const idiomCalls = [];
  let curSrcLine = null;

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const srcM = raw.match(/^;\s*(\d+)\s*:/);
    if (srcM) {
      curSrcLine = parseInt(srcM[1], 10);
      continue;
    }

    const trimmed = raw.trim();
    if (trimmed && !trimmed.startsWith(';')) {
      if (/\b(?:call|jmp)\s+(?:QWORD PTR\s+)?(?:__imp_)?(?:memcpy|memmove|__memcpy_chk)\b|\brep\s+movs[bwdq]\b/i.test(trimmed)) {
        idiomCalls.push({ idiom: 'memcpy', srcLine: curSrcLine, text: trimmed });
      } else if (/\b(?:call|jmp)\s+(?:QWORD PTR\s+)?(?:__imp_)?(?:memset|bzero)\b|\brep\s+stos[bwdq]\b/i.test(trimmed)) {
        idiomCalls.push({ idiom: 'memset', srcLine: curSrcLine, text: trimmed });
      }
    }

    const labelM = trimmed.match(/^(\$LL\d+@[^\s:]+):$/);
    if (!labelM) continue;

    const label = labelM[1];
    const escLabel = label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const loopBody = [raw.trim()];
    const srcLinesCovered = new Set();
    if (curSrcLine !== null) srcLinesCovered.add(curSrcLine);

    const lookback = lines.slice(Math.max(0, i - 25), i);
    const localGuards = lookback.filter(l => /\b(?:ja|jae)\b/.test(l)).length;

    let j = i + 1;
    let loopSrcLine = curSrcLine;
    const loopAsmLines = [];
    for (; j < lines.length; j++) {
      const lRaw = lines[j];
      const sm = lRaw.match(/^;\s*(\d+)\s*:/);
      if (sm) {
        loopSrcLine = parseInt(sm[1], 10);
        srcLinesCovered.add(loopSrcLine);
        continue;
      }
      const t = lRaw.trim();
      if (!t || t.startsWith(';')) continue;
      if (/^\$[A-Z]{2}\d+@/.test(t) && !t.startsWith(label)) break;
      loopBody.push(t);
      loopAsmLines.push({ srcLine: loopSrcLine, text: t });
      if (new RegExp(`\\b(?:jl|jne|jb|jge|jg)\\b.*${escLabel}(?![\\w$@])`).test(t)) {
        j++;
        break;
      }
      if (loopBody.length >= 60) break;
    }

    const hasYmm = loopBody.some(l => /\bymm\d+\b/i.test(l));
    const hasPackedXmm = !hasYmm && loopBody.some(l => /\bv?(?:add|mul|sub|max|min|fmadd|movu)ps\s+xmm/i.test(l));
    const regBits = hasYmm ? 256 : (hasPackedXmm ? 128 : 32);
    const lanes = regBits / 32;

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

    // Detect pointer-bump `add rX, N` where rX is used directly as a memory base `[rX...]` (no index scaling)
    let ptrAddBytes = null;
    for (const ln of loopBody) {
      const am = ln.match(/^add\s+(r\w+),\s*(\d+)/i);
      if (!am) continue;
      const reg = am[1].toLowerCase();
      const imm = parseInt(am[2], 10);
      const usedAsBase = loopBody.some(mLn => new RegExp(`PTR\\s*\\[${reg}(?:[+-]\\d+)?\\]`, 'i').test(mLn));
      if (usedAsBase) { ptrAddBytes = imm; break; }
    }

    const rawAddImm = addIter ? parseInt(addIter.match(/,\s*(\d+)/)[1], 10) : 0;
    const isAddOnlyPtrBump = Boolean(ptrAddBytes !== null && addIter && rawAddImm === ptrAddBytes);
    const elemsPerIter = (!isAddOnlyPtrBump && addIter)
      ? rawAddImm
      : Math.max(1, fpOps * lanes);

    let observedStepBytes = null;
    if (leaStep) {
      const bytesPerIter = parseInt(leaStep.match(/\+(\d+)\]/)[1], 10);
      observedStepBytes = elemsPerIter > 0 ? Math.round(bytesPerIter / elemsPerIter) : null;
    } else if (ptrAddBytes !== null) {
      observedStepBytes = Math.round(ptrAddBytes / Math.max(1, fpOps * lanes));
    }
    const stepBytes = observedStepBytes || 4;
    const unroll = Math.max(1, Math.round(elemsPerIter / lanes));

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
      observedStepBytes,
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
      asmLines: loopAsmLines.slice(0, 28),
      epilogueAsm: epilogueLines
    });
    i = j - 1;
  }

  return { asmLoops, idiomCalls, totalProcGuardBranches };
}

/**
 * Parses MSVC `/Qvec-report:2` output across English (`info C5001:`) and localized
 * Visual Studio installations (e.g. Korean `정보 C5002:`, Japanese `情報 C5002:`).
 */
export function parseMsvcVecReport(stdout, targetFile = null) {
  const vecByLine = new Map();
  for (const rawLn of String(stdout || '').split(/\r?\n/)) {
    const m = rawLn.match(/^(.+?)\((\d+)\)\s*:\s*(?:info|[^:\s]+)\s+(C5001|C5002)\s*:\s*(.*)$/i);
    if (!m) continue;
    if (targetFile && !matchesTargetFile(m[1].trim(), targetFile)) continue;
    const lineNo = parseInt(m[2], 10);
    const code = m[3].toUpperCase();
    const rm = m[4].match(/'(\d+)'/);
    const prev = vecByLine.get(lineNo);
    if (!prev || (prev.code !== 'C5001' && code === 'C5001')) {
      vecByLine.set(lineNo, { code, reason: rm ? rm[1] : null });
    }
  }
  return vecByLine;
}

function finishMsvcBuild(tc, extraFlags, res, asmPath, targetFile) {
  if (res.error || res.status !== 0) {
    const detail = (res.stdout || res.stderr || res.error?.message || 'cl.exe compile failed').trim();
    throw new Error(`MSVC compile failed: ${detail.slice(0, 300)}`);
  }

  const stdout = res.stdout || '';
  const asmText = fs.readFileSync(asmPath, 'utf8');
  const vecByLine = parseMsvcVecReport(stdout, targetFile);

  const procs = new Map();
  const procRe = /^(\?[^\s]+)\s+PROC\b[\s\S]*?;\s*(\w+)(?:<[^>]*>)?,[\s\S]*?^\1\s+ENDP\b.*$/gm;
  let pm;
  while ((pm = procRe.exec(asmText)) !== null) {
    const procParsed = parseProcLoopsByLine(pm[0]);
    const existing = procs.get(pm[2]);
    if (existing) {
      existing.asmLoops.push(...procParsed.asmLoops);
      existing.totalProcGuardBranches += procParsed.totalProcGuardBranches;
    } else {
      procs.set(pm[2], procParsed);
    }
  }

  return {
    adapter: 'msvc',
    compiler: `cl ${tc.version} /O2 /arch:AVX2 ${extraFlags.join(' ')}`.trim(),
    vecByLine,
    procs
  };
}

function buildMsvcArgs(srcFile, asmPath, objPath, extraFlags = []) {
  const hasArch = extraFlags.some(f => /^\/arch:/i.test(f));
  return [
    '/nologo', '/c', '/O2', ...(hasArch ? [] : ['/arch:AVX2']), '/Qvec-report:2',
    ...extraFlags,
    '/FAs', `/Fa${asmPath}`, `/Fo${objPath}`,
    srcFile
  ];
}

export function compileWithMsvc(srcFile, workDir, profileName, extraFlags = [], { msvcPath = '', targetFile = null } = {}) {
  const tc = resolveMsvcToolchain(msvcPath);
  const asmPath = path.join(workDir, `out_${profileName}.asm`);
  const objPath = path.join(workDir, `out_${profileName}.obj`);
  const args = buildMsvcArgs(srcFile, asmPath, objPath, extraFlags);
  const res = runProcessSync(tc.bin, args, { env: tc.env });
  return finishMsvcBuild(tc, extraFlags, res, asmPath, targetFile);
}

export async function compileWithMsvcAsync(srcFile, workDir, profileName, extraFlags = [], { msvcPath = '', targetFile = null, signal = null } = {}) {
  const tc = resolveMsvcToolchain(msvcPath);
  const asmPath = path.join(workDir, `out_${profileName}.asm`);
  const objPath = path.join(workDir, `out_${profileName}.obj`);
  const args = buildMsvcArgs(srcFile, asmPath, objPath, extraFlags);
  const res = await runProcessAsync(tc.bin, args, { env: tc.env, signal });
  return finishMsvcBuild(tc, extraFlags, res, asmPath, targetFile);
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

  let vec = buildResult.vecByLine.get(innerLine) || null;
  if (!vec) {
    for (let ln = lEnd; ln >= lStart; ln--) {
      if (buildResult.vecByLine.has(ln)) { vec = buildResult.vecByLine.get(ln); break; }
    }
  }
  if (!vec) vec = { code: 'NONE', reason: null };

  const proc = buildResult.procs.get(loopEntry.fnName);
  let candidates = (proc?.asmLoops || []).filter(al =>
    al.srcLines.some(ln => ln >= lStart && ln <= lEnd)
  );
  // Fallback: when a header template or inlined loop lives in another TU proc, search across all procs by exact line range
  if (candidates.length === 0) {
    for (const p of buildResult.procs.values()) {
      for (const al of (p.asmLoops || [])) {
        if (al.srcLines.some(ln => ln >= lStart && ln <= lEnd)) candidates.push(al);
      }
    }
  }

  let best = null;
  if (candidates.length > 0) {
    best = candidates.slice().sort((a, b) => (b.lanes - a.lanes) || (b.elemsPerIter - a.elemsPerIter))[0];
  } else if (proc && proc.asmLoops.length === 1) {
    best = proc.asmLoops[0];
  }

  const elemBytes = loopEntry.preCompile.elemBytes || 4;

  if (!best) {
    const idiomHit = (proc?.idiomCalls || []).find(ic =>
      (ic.srcLine !== null && ic.srcLine >= lStart && ic.srcLine <= lEnd) ||
      (proc && proc.asmLoops.length === 0 && loopEntry.preCompile.isPureCopy)
    );
    if (idiomHit) {
      return {
        status: 'observed',
        compiler: buildResult.compiler,
        vecCode: `IDIOMS:${idiomHit.idiom}`,
        vecReason: null,
        isLibcCopyIdiom: true,
        regBits: elemBytes * 8,
        lanes: 1,
        unroll: 1,
        elemsPerIter: 1,
        stepBytes: elemBytes,
        strideElems: 1,
        cacheUtil: 1.0,
        guardBranches: 0,
        hasFma: false,
        hasBranchlessMask: false,
        hasHorizontalMerge: false,
        hotLabel: `L${innerLine}`,
        hotLoopAsm: [idiomHit.text],
        asmLines: [{ srcLine: idiomHit.srcLine || innerLine, text: idiomHit.text }],
        epilogueAsm: [],
        bottleneck: {
          primary: 'mem-bw',
          arithIntensity: 0,
          memUtil: 1.0,
          gatherScatterOps: 0,
          depChain: 0,
          stackSpills: 0,
          occupancyPct: null
        }
      };
    }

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
      asmLines: [],
      epilogueAsm: [],
      bottleneck: classifyCpuBottleneck({ loopEntry, best: null, cacheUtil })
    };
  }

  const preservePreStride = loopEntry.preCompile.symbolicStride
    || loopEntry.preCompile.layoutOrder === 'aos'
    || (loopEntry.preCompile.strideElems > 1 && (!best.observedStepBytes || best.observedStepBytes <= elemBytes));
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
    asmLines: best.asmLines || [],
    epilogueAsm: best.epilogueAsm,
    bottleneck: classifyCpuBottleneck({ loopEntry, best, cacheUtil })
  };
}
