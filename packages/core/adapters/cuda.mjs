/**
 * mouselens · CUDA Post-Compile Adapter (`nvcc -ptx -lineinfo` + `ptxas -v`)
 * - Auto-discovers `nvcc` & sibling `ptxas` via explicit `nvccPath`, PATH, `CUDA_PATH`, or standard dirs.
 * - Single-pass frontend: runs `nvcc -ptx -lineinfo` once, then `ptxas -v` on the emitted PTX
 *   (falling back to `nvcc -cubin -Xptxas -v` only if `ptxas` cannot be located).
 * - Resolves non-`extern "C"` C++ mangled & templated kernels via exact match -> `.loc` line overlap
 *   (filtered by `.file` table) -> Itanium length-prefixed mangling token.
 */
import fs from 'node:fs';
import path from 'node:path';
import { computeMemUtil, getCudaSmSpec } from '../ir.mjs';
import { runProcessSync, runProcessAsync } from '../proc.mjs';
import { resolveMsvcToolchain } from './msvc.mjs';
import { matchesTargetFile } from './dwarf-asm.mjs';

let cachedNvccBin = null;
let cachedPtxasBin = undefined;

export function resolveNvccBin(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) return explicitPath;
  if (cachedNvccBin) return cachedNvccBin;

  const direct = runProcessSync('nvcc', ['--version']);
  if (!direct.error && direct.status === 0) {
    cachedNvccBin = 'nvcc';
    return cachedNvccBin;
  }

  if (process.env.CUDA_PATH) {
    const ext = process.platform === 'win32' ? '.exe' : '';
    const candidate = path.join(process.env.CUDA_PATH, 'bin', `nvcc${ext}`);
    if (fs.existsSync(candidate)) {
      cachedNvccBin = candidate;
      return cachedNvccBin;
    }
  }

  if (process.platform === 'win32') {
    const cudaBase = path.join(process.env.ProgramFiles || 'C:\\Program Files', 'NVIDIA GPU Computing Toolkit', 'CUDA');
    if (fs.existsSync(cudaBase)) {
      const vers = fs.readdirSync(cudaBase).sort().reverse();
      for (const v of vers) {
        const candidate = path.join(cudaBase, v, 'bin', 'nvcc.exe');
        if (fs.existsSync(candidate)) {
          cachedNvccBin = candidate;
          return cachedNvccBin;
        }
      }
    }
  }

  return null;
}

export function resolvePtxasBin(nvccBin = '') {
  const ext = process.platform === 'win32' ? '.exe' : '';
  if (nvccBin && path.isAbsolute(nvccBin)) {
    const sibling = path.join(path.dirname(nvccBin), `ptxas${ext}`);
    if (fs.existsSync(sibling)) return sibling;
  }
  if (cachedPtxasBin !== undefined) return cachedPtxasBin;

  const direct = runProcessSync('ptxas', ['--version']);
  if (!direct.error && direct.status === 0) {
    cachedPtxasBin = 'ptxas';
    return cachedPtxasBin;
  }

  if (process.env.CUDA_PATH) {
    const candidate = path.join(process.env.CUDA_PATH, 'bin', `ptxas${ext}`);
    if (fs.existsSync(candidate)) {
      cachedPtxasBin = candidate;
      return cachedPtxasBin;
    }
  }

  cachedPtxasBin = null;
  return null;
}

export function hasNvcc(explicitPath = '') {
  return Boolean(resolveNvccBin(explicitPath));
}

export function parsePtxasReport(output) {
  const map = new Map();
  let curKernel = null;
  for (const ln of String(output || '').split(/\r?\n/)) {
    const km = ln.match(/Compiling entry function '([^']+)'/);
    if (km) {
      curKernel = km[1];
      map.set(curKernel, { registers: 0, spillStores: 0, spillLoads: 0, smemBytes: 0, barriers: 0 });
      continue;
    }
    if (!curKernel) continue;
    const rec = map.get(curKernel);
    const sp = ln.match(/(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads/);
    if (sp) { rec.spillStores = parseInt(sp[1], 10); rec.spillLoads = parseInt(sp[2], 10); }
    const rg = ln.match(/Used\s+(\d+)\s+registers/);
    if (rg) rec.registers = parseInt(rg[1], 10);
    const br = ln.match(/used\s+(\d+)\s+barriers/);
    if (br) rec.barriers = parseInt(br[1], 10);
    const sm = ln.match(/(\d+)\s+bytes smem/);
    if (sm) rec.smemBytes = parseInt(sm[1], 10);
  }
  return map;
}

export function parsePtxFileTable(ptxText) {
  const table = new Map();
  for (const raw of String(ptxText || '').split(/\r?\n/)) {
    const m = raw.trim().match(/^\.file\s+(\d+)\s+"([^"]+)"/);
    if (m) table.set(parseInt(m[1], 10), m[2]);
  }
  return table;
}

export function parsePtxEntries(ptxText, targetFile = null) {
  const fileTable = parsePtxFileTable(ptxText);
  let targetIds = null;
  if (targetFile && fileTable.size > 0) {
    const ids = new Set();
    for (const [id, fPath] of fileTable.entries()) {
      if (matchesTargetFile(fPath, targetFile)) ids.add(id);
    }
    if (ids.size > 0) targetIds = ids;
  }

  const blocks = new Map();
  const entryRe = /\.visible\s+\.entry\s+([A-Za-z_][\w$]*)\s*\([\s\S]*?^\}/gm;
  let em;
  while ((em = entryRe.exec(ptxText)) !== null) {
    const kName = em[1];
    const body = em[0];
    const ptxLines = [];
    const asmLines = [];
    const srcLines = new Set();
    const lineDiagnostics = new Map();
    let curSrcLine = null;
    let curBelongs = targetIds === null;

    const touchDiag = ln => {
      if (!lineDiagnostics.has(ln)) {
        lineDiagnostics.set(ln, {
          localSpillOps: 0,
          fp64Ops: 0,
          narrowGlobalLoads: 0,
          vecGlobalLoads: 0,
          asyncCopyOps: 0,
          tensorCoreOps: 0,
          dp4aOps: 0
        });
      }
      return lineDiagnostics.get(ln);
    };

    for (const rawL of body.split(/\r?\n/)) {
      const l = rawL.trim();
      if (!l || l.startsWith('//')) continue;
      const locM = l.match(/^\.loc\s+(\d+)\s+(\d+)\s+\d+/);
      if (locM) {
        const fId = parseInt(locM[1], 10);
        const ln = parseInt(locM[2], 10);
        curBelongs = targetIds === null || targetIds.has(fId);
        if (curBelongs) {
          curSrcLine = ln;
          srcLines.add(ln);
        }
        continue;
      }
      if (l.startsWith('.loc')) continue;
      ptxLines.push(l);
      if (curBelongs) {
        asmLines.push({ srcLine: curSrcLine, text: l });
        if (curSrcLine !== null) {
          const d = touchDiag(curSrcLine);
          if (/\b(?:ld|st)\.local\b/.test(l)) d.localSpillOps++;
          if (/\b(?:fma|add|mul|div|rcp|sqrt|cvt)\.(?:rn\.|rz\.|rm\.|rp\.)?f64\b/.test(l)) d.fp64Ops++;
          if (/\bld\.global\.(?:nc\.)?v[24]\b/.test(l)) d.vecGlobalLoads++;
          else if (/\bld\.global\.(?:nc\.)?(?:[usbf](?:8|16)|b8|b16)\b/.test(l)) d.narrowGlobalLoads++;
          if (/\bcp\.async(?:\.bulk)?\b/.test(l)) d.asyncCopyOps++;
          if (/\b(?:mma\.sync|wgmma\.mma_async|tcgen05\.mma)\b/.test(l)) d.tensorCoreOps++;
          if (/\bdp4a\.[us]32\.[us]32\b/.test(l)) d.dp4aOps++;
        }
      }
    }

    const ldGlobal = (body.match(/\bld\.global\b/g) || []).length;
    const vecGlobalLoads = (body.match(/\bld\.global\.(?:nc\.)?v[24]\b/g) || []).length;
    const narrowGlobalLoads = (body.match(/\bld\.global\.(?:nc\.)?(?:[usbf](?:8|16)|b8|b16)\b/g) || []).length;
    const stGlobal = (body.match(/\bst\.global\b/g) || []).length;
    const ldShared = (body.match(/\bld\.shared\b/g) || []).length;
    const stShared = (body.match(/\bst\.shared\b/g) || []).length;
    const fmaOps = (body.match(/\bfma\.rn\.f32\b/g) || []).length;
    const halfFmaOps = (body.match(/\bfma\.rn\.(?:f16x2|bf16x2|f16|bf16)\b/g) || []).length;
    const fp64Ops = (body.match(/\b(?:fma|add|mul|div|rcp|sqrt|cvt)\.(?:rn\.|rz\.|rm\.|rp\.)?f64\b/g) || []).length;
    const localSpillOps = (body.match(/\b(?:ld|st)\.local\b/g) || []).length;
    const tensorCoreOps = (body.match(/\b(?:mma\.sync|wgmma\.mma_async|tcgen05\.mma)\b/g) || []).length;
    const asyncCopyOps = (body.match(/\bcp\.async(?:\.bulk)?\b/g) || []).length;
    const dp4aOps = (body.match(/\bdp4a\.[us]32\.[us]32\b/g) || []).length;
    const addMulOps = (body.match(/\b(?:add|mul|sub)\.(?:f32|f16|f16x2|bf16|bf16x2)\b/g) || []).length;
    const condBranches = (body.match(/@%p\d+\s+bra\b/g) || []).length;
    const shlStrideM = body.match(/shl\.b32\s+%r\d+,\s*%r\d+,\s*(\d+)/);
    const ptxStrideElems = shlStrideM ? (1 << parseInt(shlStrideM[1], 10)) : 1;

    blocks.set(kName, {
      mangledName: kName,
      srcLines: [...srcLines],
      lineDiagnostics,
      ldGlobal,
      vecGlobalLoads,
      narrowGlobalLoads,
      stGlobal,
      ldShared,
      stShared,
      fmaOps,
      halfFmaOps,
      fp64Ops,
      localSpillOps,
      tensorCoreOps,
      asyncCopyOps,
      dp4aOps,
      addMulOps,
      condBranches,
      ptxStrideElems,
      ptxAsm: ptxLines.slice(0, 30),
      asmLines: (asmLines.length > 0 ? asmLines : ptxLines.map(text => ({ srcLine: null, text }))).slice(0, 64)
    });
  }
  return blocks;
}

/**
 * Matches a CUDA kernel name to its (possibly C++-mangled) PTX / ptxas entry key.
 * Priority: 1. Exact match -> 2. `.loc` line overlap with `[fnStart, fnEnd]` -> 3. Itanium length-prefixed mangling token.
 */
export function resolveKernelKey(name, [fnStart, fnEnd] = [0, 0], ptxBlocks = new Map(), ptxasMap = new Map()) {
  if (ptxBlocks.has(name) || ptxasMap.has(name)) return name;

  // Priority 2: PTX `.loc` source line overlap with kernel `[fnStart, fnEnd]`
  if (fnStart > 0 && fnEnd >= fnStart) {
    let bestKey = null;
    let bestHits = 0;
    for (const [k, blk] of ptxBlocks.entries()) {
      const hits = (blk.srcLines || []).filter(ln => ln >= fnStart && ln <= fnEnd).length;
      if (hits > bestHits) {
        bestHits = hits;
        bestKey = k;
      }
    }
    if (bestKey) return bestKey;
  }

  // Priority 3: Itanium C++ mangling token (`_Z<len><name>...`, nested `_ZN...<len><name>...`, templated `_Z<len><name>I...`)
  const esc = String(name || '').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const mangledRe = new RegExp(`^_Z(?:N?(?:\\d+[A-Za-z_]\\w*)*)?${name.length}${esc}(?=[A-Z]|$)`);
  for (const k of ptxBlocks.keys()) {
    if (mangledRe.test(k)) return k;
  }
  for (const k of ptxasMap.keys()) {
    if (mangledRe.test(k)) return k;
  }
  return name;
}

/**
 * Decodes Itanium C++ template arguments (`I...E`) into concise human-readable labels
 * such as `<fp16, 128, 64>` or `<bf16, 128>` with zero external dependencies.
 */
export function formatTemplateSpecLabel(mangledName = '', baseName = '') {
  const s = String(mangledName || '');
  if (!s.startsWith('_Z')) return baseName || s;

  let start = -1;
  const shortBase = String(baseName || '').split('::').pop();
  if (shortBase) {
    const token = `${shortBase.length}${shortBase}I`;
    const idx = s.indexOf(token);
    if (idx !== -1) start = idx + token.length;
  }
  if (start === -1) {
    const m = s.match(/\d+[A-Za-z_]\w*I/);
    if (m) start = m.index + m[0].length;
  }
  if (start === -1) {
    return shortBase ? shortBase : s.slice(0, 24);
  }

  const BUILTIN = {
    f: 'fp32', d: 'fp64', h: 'u8', a: 'i8', c: 'char', s: 'i16', t: 'u16',
    i: 'i32', j: 'u32', l: 'long', m: 'ulong', x: 'i64', y: 'u64', b: 'bool', v: 'void'
  };
  const ALIAS = {
    __half: 'fp16', half: 'fp16', __half2: 'fp16x2', half2: 'fp16x2',
    __nv_bfloat16: 'bf16', nv_bfloat16: 'bf16', __nv_bfloat162: 'bf16x2'
  };

  const args = [];
  let p = start;
  while (p < s.length && s[p] !== 'E' && args.length < 8) {
    if (s[p] === 'L') {
      // Literal template arg: `Li128E`, `Lj64E`, `Lb0E`, `Lb1E`, `Lin1E`
      const endE = s.indexOf('E', p + 2);
      if (endE === -1) break;
      const tCode = s[p + 1];
      let val = s.slice(p + 2, endE);
      if (tCode === 'b') args.push(val === '0' ? 'false' : 'true');
      else args.push(val.startsWith('n') ? `-${val.slice(1)}` : val);
      p = endE + 1;
      continue;
    }
    if (/\d/.test(s[p])) {
      let numEnd = p;
      while (numEnd < s.length && /\d/.test(s[numEnd])) numEnd++;
      const nLen = parseInt(s.slice(p, numEnd), 10);
      const ident = s.slice(numEnd, numEnd + nLen);
      args.push(ALIAS[ident] || ident);
      p = numEnd + nLen;
      continue;
    }
    if (BUILTIN[s[p]]) {
      args.push(BUILTIN[s[p]]);
      p++;
      continue;
    }
    p++;
  }
  return args.length > 0 ? `<${args.join(', ')}>` : s.slice(Math.max(0, start - 1), start + 18);
}

/**
 * Collects ALL matching PTX / ptxas entry keys for a CUDA kernel or inlined `__device__` helper.
 */
export function resolveKernelSpecializations(name, [fnStart, fnEnd] = [0, 0], ptxBlocks = new Map(), ptxasMap = new Map(), { cudaRole = 'global' } = {}) {
  const matched = new Set();
  const shortName = String(name || '').split('::').pop();

  if (cudaRole === 'device') {
    if (fnStart > 0 && fnEnd >= fnStart) {
      for (const [k, blk] of ptxBlocks.entries()) {
        if ((blk.srcLines || []).some(ln => ln >= fnStart && ln <= fnEnd)) {
          matched.add(k);
        }
      }
    }
    return [...matched];
  }

  if (ptxBlocks.has(name) || ptxasMap.has(name)) matched.add(name);
  if (ptxBlocks.has(shortName) || ptxasMap.has(shortName)) matched.add(shortName);

  if (fnStart > 0 && fnEnd >= fnStart) {
    for (const [k, blk] of ptxBlocks.entries()) {
      if ((blk.srcLines || []).some(ln => ln >= fnStart && ln <= fnEnd)) {
        matched.add(k);
      }
    }
  }

  const esc = shortName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const mangledRe = new RegExp(`^_Z(?:N?(?:\\d+[A-Za-z_]\\w*)*)?${shortName.length}${esc}(?=[A-Z]|$)`);
  for (const k of ptxBlocks.keys()) {
    if (mangledRe.test(k)) matched.add(k);
  }
  for (const k of ptxasMap.keys()) {
    if (mangledRe.test(k)) matched.add(k);
  }

  return [...matched];
}

function prepareCudaEnv(msvcPath = '') {
  let env = process.env;
  const hostArgs = [];
  if (process.platform === 'win32') {
    try {
      const msvc = resolveMsvcToolchain(msvcPath);
      env = msvc.env;
      if (msvc.binDir) hostArgs.push('-ccbin', msvc.binDir);
    } catch {
      // Let nvcc attempt default host compiler discovery
    }
  }
  return { env, hostArgs };
}

export function compileWithCuda(srcFile, workDir, arch = 'sm_86', { nvccPath = '', msvcPath = '', extraFlags = [], targetFile = null } = {}) {
  const nvccBin = resolveNvccBin(nvccPath);
  if (!nvccBin) {
    throw new Error('CUDA nvcc not found. Install CUDA Toolkit or set "mouselens.nvccPath" in VS Code settings.');
  }

  const { env, hostArgs } = prepareCudaEnv(msvcPath);
  const cubinPath = path.join(workDir, `out_${arch}.cubin`);
  const ptxPath = path.join(workDir, `out_${arch}.ptx`);

  // Single frontend pass: compile to PTX with -lineinfo first
  const ptxRes = runProcessSync(
    nvccBin,
    [...hostArgs, '-ptx', `-arch=${arch}`, '-lineinfo', ...extraFlags, '-o', ptxPath, srcFile],
    { env }
  );
  if (ptxRes.error || ptxRes.status !== 0) {
    const detail = (ptxRes.stderr || ptxRes.stdout || ptxRes.error?.message || 'nvcc -ptx failed').trim();
    throw new Error(`nvcc -ptx failed: ${detail.slice(0, 260)}`);
  }

  // Run ptxas -v directly on PTX (avoids parsing C++/CUDA frontend twice); fallback to nvcc -cubin if ptxas unavailable
  const ptxasBin = resolvePtxasBin(nvccBin);
  let ptxasCombined = '';
  if (ptxasBin) {
    const asRes = runProcessSync(ptxasBin, ['-v', `-arch=${arch}`, ptxPath, '-o', cubinPath], { env });
    if (asRes.error || asRes.status !== 0) {
      const detail = (asRes.stderr || asRes.stdout || asRes.error?.message || 'ptxas failed').trim();
      throw new Error(`ptxas -v failed: ${detail.slice(0, 260)}`);
    }
    ptxasCombined = `${asRes.stdout || ''}\n${asRes.stderr || ''}`;
  } else {
    const cubinRes = runProcessSync(
      nvccBin,
      [...hostArgs, '-cubin', `-arch=${arch}`, '-Xptxas', '-v', ...extraFlags, '-o', cubinPath, srcFile],
      { env }
    );
    if (cubinRes.error || cubinRes.status !== 0) {
      const detail = (cubinRes.stderr || cubinRes.stdout || cubinRes.error?.message || 'nvcc failed').trim();
      throw new Error(`nvcc -cubin failed: ${detail.slice(0, 260)}`);
    }
    ptxasCombined = `${cubinRes.stdout || ''}\n${cubinRes.stderr || ''}`;
  }

  const ptxText = fs.readFileSync(ptxPath, 'utf8');
  return {
    adapter: 'cuda',
    arch,
    compiler: `nvcc -arch=${arch} (ptxas -v)`,
    ptxasMap: parsePtxasReport(ptxasCombined),
    ptxBlocks: parsePtxEntries(ptxText, targetFile || path.basename(srcFile))
  };
}

export async function compileWithCudaAsync(srcFile, workDir, arch = 'sm_86', { nvccPath = '', msvcPath = '', extraFlags = [], targetFile = null, signal = null } = {}) {
  const nvccBin = resolveNvccBin(nvccPath);
  if (!nvccBin) {
    throw new Error('CUDA nvcc not found. Install CUDA Toolkit or set "mouselens.nvccPath" in VS Code settings.');
  }

  const { env, hostArgs } = prepareCudaEnv(msvcPath);
  const cubinPath = path.join(workDir, `out_${arch}.cubin`);
  const ptxPath = path.join(workDir, `out_${arch}.ptx`);

  const ptxRes = await runProcessAsync(
    nvccBin,
    [...hostArgs, '-ptx', `-arch=${arch}`, '-lineinfo', ...extraFlags, '-o', ptxPath, srcFile],
    { env, signal }
  );
  if (ptxRes.error || ptxRes.status !== 0) {
    const detail = (ptxRes.stderr || ptxRes.stdout || ptxRes.error?.message || 'nvcc -ptx failed').trim();
    throw new Error(`nvcc -ptx failed: ${detail.slice(0, 260)}`);
  }

  const ptxasBin = resolvePtxasBin(nvccBin);
  let ptxasCombined = '';
  if (ptxasBin) {
    const asRes = await runProcessAsync(ptxasBin, ['-v', `-arch=${arch}`, ptxPath, '-o', cubinPath], { env, signal });
    if (asRes.error || asRes.status !== 0) {
      const detail = (asRes.stderr || asRes.stdout || asRes.error?.message || 'ptxas failed').trim();
      throw new Error(`ptxas -v failed: ${detail.slice(0, 260)}`);
    }
    ptxasCombined = `${asRes.stdout || ''}\n${asRes.stderr || ''}`;
  } else {
    const cubinRes = await runProcessAsync(
      nvccBin,
      [...hostArgs, '-cubin', `-arch=${arch}`, '-Xptxas', '-v', ...extraFlags, '-o', cubinPath, srcFile],
      { env, signal }
    );
    if (cubinRes.error || cubinRes.status !== 0) {
      const detail = (cubinRes.stderr || cubinRes.stdout || cubinRes.error?.message || 'nvcc failed').trim();
      throw new Error(`nvcc -cubin failed: ${detail.slice(0, 260)}`);
    }
    ptxasCombined = `${cubinRes.stdout || ''}\n${cubinRes.stderr || ''}`;
  }

  const ptxText = fs.readFileSync(ptxPath, 'utf8');
  return {
    adapter: 'cuda',
    arch,
    compiler: `nvcc -arch=${arch} (ptxas -v)`,
    ptxasMap: parsePtxasReport(ptxasCombined),
    ptxBlocks: parsePtxEntries(ptxText, targetFile || path.basename(srcFile))
  };
}

export function matchCudaKernelPost(kernelEntry, buildResult) {
  const pre = kernelEntry.preCompile;
  const name = kernelEntry.fnName;
  const cudaRole = kernelEntry.cudaRole || pre?.cudaRole || 'global';
  const fnLines = kernelEntry.source?.fnLines || kernelEntry.source?.loopLines || [0, 0];
  const [fnStart, fnEnd] = fnLines;

  const specKeys = resolveKernelSpecializations(name, fnLines, buildResult.ptxBlocks, buildResult.ptxasMap, { cudaRole });
  const smSpec = getCudaSmSpec(buildResult.arch);
  const elemBytes = pre.elemBytes || 4;
  const isSharedTile = pre.shape === 'shared-tile';
  const bankConflictWay = pre.bankConflictWay || 1;
  const activeWarpLanes = pre.hasBranch ? 16 : 32;

  const computeOcc = (registers, smemBytes) => {
    const regsPerThreadAligned = Math.max(8, Math.ceil((registers || 8) / 8) * 8);
    const maxWarpsByRegs = Math.floor(smSpec.maxRegsPerSm / (regsPerThreadAligned * 32));
    const maxWarpsBySmem = smemBytes > 0 ? Math.floor(smSpec.maxSmemBytes / smemBytes) * 8 : smSpec.maxWarpsPerSm;
    return Math.min(100, Math.round((Math.min(smSpec.maxWarpsPerSm, maxWarpsByRegs, maxWarpsBySmem) / smSpec.maxWarpsPerSm) * 100));
  };

  // Evaluate every matched specialization (worst-first: spillBytes DESC, occupancyPct ASC, registers DESC)
  const allSpecs = specKeys.map(k => {
    const ptxas = buildResult.ptxasMap.get(k) || { registers: 0, spillStores: 0, spillLoads: 0, smemBytes: 0, barriers: 0 };
    const ptx = buildResult.ptxBlocks.get(k) || null;
    const spillBytes = Number.isFinite(ptxas.spillBytes)
      ? ptxas.spillBytes
      : ((ptxas.spillStores || 0) + (ptxas.spillLoads || 0));
    const occupancyPct = computeOcc(ptxas.registers, ptxas.smemBytes);
    const label = cudaRole === 'device'
      ? `in ${formatTemplateSpecLabel(k)}`
      : formatTemplateSpecLabel(k, name);
    const primary = spillBytes > 0 ? 'reg-spill' : (bankConflictWay > 1 ? 'bank-conflict' : 'mem-bw');
    return {
      mangledName: k,
      label,
      registers: ptxas.registers,
      spillBytes,
      smemBytes: ptxas.smemBytes,
      barriers: ptxas.barriers,
      occupancyPct,
      primary,
      ptx
    };
  });

  allSpecs.sort((a, b) =>
    (b.spillBytes - a.spillBytes)
    || (a.occupancyPct - b.occupancyPct)
    || (b.registers - a.registers)
  );

  const worst = allSpecs[0] || {
    mangledName: name,
    label: name,
    registers: 0,
    spillBytes: 0,
    smemBytes: 0,
    barriers: 0,
    occupancyPct: computeOcc(0, 0),
    ptx: null
  };
  const ptx = worst.ptx || allSpecs.find(s => s.ptx)?.ptx || null;

  // Aggregate per-.loc diagnostics within `[fnStart, fnEnd]` across matched PTX blocks
  let localSpillOps = 0;
  let fp64Ops = 0;
  let narrowGlobalLoads = 0;
  let vecGlobalLoads = 0;
  let asyncCopyOps = 0;
  let tensorCoreOps = 0;
  let dp4aOps = 0;
  const spillLinesSet = new Set();
  const fp64LinesSet = new Set();
  let scopedAsmLines = [];

  if (ptx && ptx.lineDiagnostics && ptx.lineDiagnostics.size > 0 && fnStart > 0 && fnEnd >= fnStart) {
    let anyInRange = false;
    for (const [ln, d] of ptx.lineDiagnostics.entries()) {
      if (ln < fnStart || ln > fnEnd) continue;
      anyInRange = true;
      localSpillOps += d.localSpillOps;
      fp64Ops += d.fp64Ops;
      narrowGlobalLoads += d.narrowGlobalLoads;
      vecGlobalLoads += d.vecGlobalLoads;
      asyncCopyOps += d.asyncCopyOps;
      tensorCoreOps += d.tensorCoreOps;
      dp4aOps += d.dp4aOps;
      if (d.localSpillOps > 0) spillLinesSet.add(ln);
      if (d.fp64Ops > 0) fp64LinesSet.add(ln);
    }
    if (!anyInRange && cudaRole === 'global') {
      localSpillOps = ptx.localSpillOps || 0;
      fp64Ops = ptx.fp64Ops || 0;
      narrowGlobalLoads = ptx.narrowGlobalLoads || 0;
      vecGlobalLoads = ptx.vecGlobalLoads || 0;
      asyncCopyOps = ptx.asyncCopyOps || 0;
      tensorCoreOps = ptx.tensorCoreOps || 0;
      dp4aOps = ptx.dp4aOps || 0;
    }
    scopedAsmLines = cudaRole === 'device'
      ? (ptx.asmLines || []).filter(a => a.srcLine >= fnStart && a.srcLine <= fnEnd)
      : (ptx.asmLines || []);
  } else if (ptx) {
    localSpillOps = ptx.localSpillOps || 0;
    fp64Ops = ptx.fp64Ops || 0;
    narrowGlobalLoads = ptx.narrowGlobalLoads || 0;
    vecGlobalLoads = ptx.vecGlobalLoads || 0;
    asyncCopyOps = ptx.asyncCopyOps || 0;
    tensorCoreOps = ptx.tensorCoreOps || 0;
    dp4aOps = ptx.dp4aOps || 0;
    scopedAsmLines = ptx.asmLines || [];
  }

  const obsStride = isSharedTile ? 1 : Math.max(pre.strideElems || 1, ptx ? ptx.ptxStrideElems : 1);
  const sectorUtil = computeMemUtil(obsStride, elemBytes, 128);

  const loopIters = pre.loopIters || 1;
  const halfFmaOps = ptx ? (ptx.halfFmaOps || 0) : 0;
  const flopsPerThread = Math.max(1, ((ptx ? ptx.fmaOps : 0) * 2 + halfFmaOps * 4 + tensorCoreOps * 64 + dp4aOps * 8 + (ptx ? ptx.addMulOps : 1)) * loopIters);
  const rawGlobalBytes = Math.max(elemBytes, ((ptx ? (ptx.ldGlobal + ptx.stGlobal) : 2) || 2) * elemBytes);
  const effGlobalBytes = rawGlobalBytes / Math.max(0.03125, sectorUtil);
  const arithIntensity = Number((flopsPerThread / effGlobalBytes).toFixed(3));
  const spillBytes = worst.spillBytes;
  const spillLines = [...spillLinesSet].sort((a, b) => a - b);
  const fp64Lines = [...fp64LinesSet].sort((a, b) => a - b);
  const scalarizedGlobalLoad = Boolean(elemBytes <= 2 && vecGlobalLoads === 0 && asyncCopyOps === 0 && narrowGlobalLoads >= 4);

  let primary = 'mem-bw';
  if (spillBytes > 0) primary = 'reg-spill';
  else if (elemBytes < 8 && fp64Ops > 0) primary = 'fp64-trap';
  else if (localSpillOps > 0) primary = 'reg-spill';
  else if (bankConflictWay > 1) primary = 'bank-conflict';
  else if (pre.hasBranch) primary = 'warp-divergence';
  else if (scalarizedGlobalLoad) primary = 'scalarized-load';
  else if (sectorUtil < 0.5) primary = 'uncoalesced';
  else if (tensorCoreOps > 0 || arithIntensity >= 4.0) primary = 'compute';

  const specializations = allSpecs.slice(0, 8).map(s => ({
    mangledName: s.mangledName,
    label: s.label,
    registers: s.registers,
    spillBytes: s.spillBytes,
    smemBytes: s.smemBytes,
    occupancyPct: s.occupancyPct,
    primary: s.spillBytes > 0 ? 'reg-spill' : primary
  }));

  const specSummary = allSpecs.length > 0
    ? {
      total: allSpecs.length,
      spilling: allSpecs.filter(s => s.spillBytes > 0).length,
      minOccupancyPct: Math.min(...allSpecs.map(s => s.occupancyPct)),
      maxOccupancyPct: Math.max(...allSpecs.map(s => s.occupancyPct)),
      worstLabel: allSpecs[0].label
    }
    : null;

  return {
    status: (ptx || allSpecs.length > 0) ? 'observed' : 'unmatched',
    compiler: buildResult.compiler,
    arch: smSpec.arch,
    cudaRole,
    mangledName: worst.mangledName,
    warpWidth: 32,
    lanes: activeWarpLanes,
    activeLanes: activeWarpLanes,
    stepBytes: obsStride * elemBytes,
    strideElems: obsStride,
    sectorUtil,
    cacheUtil: sectorUtil,
    bankConflictWay,
    registers: worst.registers,
    smemBytes: worst.smemBytes,
    barriers: worst.barriers,
    spillBytes,
    spillLines,
    fp64Ops,
    fp64Lines,
    scalarizedGlobalLoad,
    occupancyPct: worst.occupancyPct,
    usesTensorCore: tensorCoreOps > 0,
    usesAsyncCopy: asyncCopyOps > 0,
    vecGlobalLoads,
    narrowGlobalLoads,
    tensorCoreOps,
    halfFmaOps,
    dp4aOps,
    specializations,
    specSummary,
    hotLoopAsm: scopedAsmLines.length > 0 ? scopedAsmLines.map(a => a.text) : (ptx ? ptx.ptxAsm : []),
    asmLines: scopedAsmLines,
    epilogueAsm: [],
    ptxAsm: scopedAsmLines.length > 0 ? scopedAsmLines.map(a => a.text) : (ptx ? ptx.ptxAsm : []),
    bottleneck: {
      primary,
      arithIntensity,
      memUtil: sectorUtil,
      bankConflictWay,
      activeWarpLanes,
      spillBytes,
      occupancyPct: worst.occupancyPct,
      usesTensorCore: tensorCoreOps > 0,
      usesAsyncCopy: asyncCopyOps > 0,
      fp64Ops,
      scalarizedGlobalLoad
    }
  };
}
