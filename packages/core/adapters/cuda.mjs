/**
 * mouselens · CUDA Post-Compile Adapter (`nvcc -cubin -Xptxas -v` + `-ptx -lineinfo`)
 * - Auto-discovers `nvcc` via explicit `nvccPath`, PATH, `CUDA_PATH`, or standard Windows CUDA Toolkit dirs.
 * - Automatically supplies `-ccbin <msvcDir>` on Windows when `cl.exe` is resolved via `vswhere.exe`.
 * - Extracts exact ptxas resource counters, PTX ops, theoretical SM occupancy, and mechanical GPU bottlenecks.
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { computeMemUtil } from '../ir.mjs';
import { resolveMsvcToolchain } from './msvc.mjs';

let cachedNvccBin = null;

export function resolveNvccBin(explicitPath = '') {
  if (explicitPath && fs.existsSync(explicitPath)) return explicitPath;
  if (cachedNvccBin) return cachedNvccBin;

  const direct = spawnSync('nvcc', ['--version'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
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

export function hasNvcc(explicitPath = '') {
  return Boolean(resolveNvccBin(explicitPath));
}

function parsePtxasReport(output) {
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

function parsePtxEntries(ptxText) {
  const blocks = new Map();
  const entryRe = /\.visible\s+\.entry\s+([A-Za-z_]\w*)\s*\([\s\S]*?^\}/gm;
  let em;
  while ((em = entryRe.exec(ptxText)) !== null) {
    const kName = em[1];
    const body = em[0];
    const ptxLines = [];
    const asmLines = [];
    let curSrcLine = null;
    for (const rawL of body.split(/\r?\n/)) {
      const l = rawL.trim();
      if (!l || l.startsWith('//')) continue;
      const locM = l.match(/^\.loc\s+\d+\s+(\d+)\s+\d+/);
      if (locM) {
        curSrcLine = parseInt(locM[1], 10);
        continue;
      }
      if (l.startsWith('.loc')) continue;
      ptxLines.push(l);
      asmLines.push({ srcLine: curSrcLine, text: l });
    }
    const ldGlobal = (body.match(/\bld\.global\b/g) || []).length;
    const stGlobal = (body.match(/\bst\.global\b/g) || []).length;
    const ldShared = (body.match(/\bld\.shared\b/g) || []).length;
    const stShared = (body.match(/\bst\.shared\b/g) || []).length;
    const fmaOps = (body.match(/\bfma\.rn\.f32\b/g) || []).length;
    const addMulOps = (body.match(/\b(?:add|mul|sub)\.f32\b/g) || []).length;
    const condBranches = (body.match(/@%p\d+\s+bra\b/g) || []).length;
    const shlStrideM = body.match(/shl\.b32\s+%r\d+,\s*%r\d+,\s*(\d+)/);
    const ptxStrideElems = shlStrideM ? (1 << parseInt(shlStrideM[1], 10)) : 1;

    blocks.set(kName, {
      ldGlobal,
      stGlobal,
      ldShared,
      stShared,
      fmaOps,
      addMulOps,
      condBranches,
      ptxStrideElems,
      ptxAsm: ptxLines.slice(0, 30),
      asmLines: asmLines.slice(0, 48)
    });
  }
  return blocks;
}

export function compileWithCuda(srcFile, workDir, arch = 'sm_86', { nvccPath = '', msvcPath = '', extraFlags = [] } = {}) {
  const nvccBin = resolveNvccBin(nvccPath);
  if (!nvccBin) {
    throw new Error('CUDA nvcc not found. Install CUDA Toolkit or set "mouselens.nvccPath" in VS Code settings.');
  }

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

  const cubinPath = path.join(workDir, `out_${arch}.cubin`);
  const ptxPath = path.join(workDir, `out_${arch}.ptx`);

  const cubinRes = spawnSync(
    nvccBin,
    [...hostArgs, '-cubin', `-arch=${arch}`, '-Xptxas', '-v', ...extraFlags, '-o', cubinPath, srcFile],
    { env, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }
  );
  if (cubinRes.error || cubinRes.status !== 0) {
    const detail = (cubinRes.stderr || cubinRes.stdout || cubinRes.error?.message || 'nvcc failed').trim();
    throw new Error(`nvcc -cubin failed: ${detail.slice(0, 260)}`);
  }

  const ptxRes = spawnSync(
    nvccBin,
    [...hostArgs, '-ptx', `-arch=${arch}`, '-lineinfo', ...extraFlags, '-o', ptxPath, srcFile],
    { env, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }
  );
  if (ptxRes.error || ptxRes.status !== 0) {
    const detail = (ptxRes.stderr || ptxRes.stdout || ptxRes.error?.message || 'nvcc -ptx failed').trim();
    throw new Error(`nvcc -ptx failed: ${detail.slice(0, 260)}`);
  }

  const ptxasCombined = `${cubinRes.stdout || ''}\n${cubinRes.stderr || ''}`;
  const ptxText = fs.readFileSync(ptxPath, 'utf8');

  return {
    adapter: 'cuda',
    arch,
    compiler: `nvcc -arch=${arch} (ptxas -v)`,
    ptxasMap: parsePtxasReport(ptxasCombined),
    ptxBlocks: parsePtxEntries(ptxText)
  };
}

export function matchCudaKernelPost(kernelEntry, buildResult) {
  const pre = kernelEntry.preCompile;
  const name = kernelEntry.fnName;
  const ptxas = buildResult.ptxasMap.get(name) || { registers: 0, spillStores: 0, spillLoads: 0, smemBytes: 0, barriers: 0 };
  const ptx = buildResult.ptxBlocks.get(name) || null;

  const isSharedTile = pre.shape === 'shared-tile';
  const obsStride = isSharedTile ? 1 : Math.max(pre.strideElems || 1, ptx ? ptx.ptxStrideElems : 1);
  const elemBytes = pre.elemBytes || 4;
  const sectorUtil = computeMemUtil(obsStride, elemBytes, 128);
  const bankConflictWay = pre.bankConflictWay || 1;
  const activeWarpLanes = pre.hasBranch ? 16 : 32;

  const regsPerThreadAligned = Math.max(8, Math.ceil((ptxas.registers || 8) / 8) * 8);
  const maxWarpsByRegs = Math.floor(65536 / (regsPerThreadAligned * 32));
  const maxWarpsBySmem = ptxas.smemBytes > 0 ? Math.floor(102400 / ptxas.smemBytes) * 8 : 48;
  const occupancyPct = Math.min(100, Math.round((Math.min(48, maxWarpsByRegs, maxWarpsBySmem) / 48) * 100));

  const loopIters = pre.loopIters || 1;
  const flopsPerThread = Math.max(1, ((ptx ? ptx.fmaOps : 0) * 2 + (ptx ? ptx.addMulOps : 1)) * loopIters);
  const rawGlobalBytes = Math.max(elemBytes, ((ptx ? (ptx.ldGlobal + ptx.stGlobal) : 2) || 2) * elemBytes);
  const effGlobalBytes = rawGlobalBytes / Math.max(0.03125, sectorUtil);
  const arithIntensity = Number((flopsPerThread / effGlobalBytes).toFixed(3));
  const spillBytes = ptxas.spillStores + ptxas.spillLoads;

  let primary = 'mem-bw';
  if (spillBytes > 0) primary = 'reg-spill';
  else if (bankConflictWay > 1) primary = 'bank-conflict';
  else if (pre.hasBranch) primary = 'warp-divergence';
  else if (sectorUtil < 0.5) primary = 'uncoalesced';
  else if (arithIntensity >= 4.0) primary = 'compute';

  return {
    status: ptx ? 'observed' : 'unmatched',
    compiler: buildResult.compiler,
    warpWidth: 32,
    lanes: activeWarpLanes,
    activeLanes: activeWarpLanes,
    stepBytes: obsStride * elemBytes,
    strideElems: obsStride,
    sectorUtil,
    cacheUtil: sectorUtil,
    bankConflictWay,
    registers: ptxas.registers,
    smemBytes: ptxas.smemBytes,
    barriers: ptxas.barriers,
    spillBytes,
    occupancyPct,
    hotLoopAsm: ptx ? ptx.ptxAsm : [],
    asmLines: ptx ? (ptx.asmLines || []) : [],
    epilogueAsm: [],
    ptxAsm: ptx ? ptx.ptxAsm : [],
    bottleneck: {
      primary,
      arithIntensity,
      memUtil: sectorUtil,
      bankConflictWay,
      activeWarpLanes,
      spillBytes,
      occupancyPct
    }
  };
}
