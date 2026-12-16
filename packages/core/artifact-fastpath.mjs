/**
 * mouselens · Prebuilt CMake Artifact Fast-Path (`cuobjdump` / `objdump -d -l`)
 * Eliminates 5–15s compiler startup waits when opening unmodified files in already-built
 * CMake projects by inspecting prebuilt `.cu.o`/`.cubin` or `.o` artifacts in <100ms.
 */
import fs from 'node:fs';
import path from 'node:path';
import { computeMemUtil } from './ir.mjs';
import { runProcessSync, runProcessAsync } from './proc.mjs';
import { matchesTargetFile, analyzeLoopDwarfAsm } from './adapters/dwarf-asm.mjs';
import { parsePtxEntries, parsePtxasReport, matchCudaKernelPost, resolveNvccBin } from './adapters/cuda.mjs';

let cachedCuobjdump = undefined;
let cachedObjdump = undefined;

export function resolveCuobjdumpBin(nvccPath = '') {
  const ext = process.platform === 'win32' ? '.exe' : '';
  const nvcc = resolveNvccBin(nvccPath);
  if (nvcc && path.isAbsolute(nvcc)) {
    const sibling = path.join(path.dirname(nvcc), `cuobjdump${ext}`);
    if (fs.existsSync(sibling)) return sibling;
  }
  if (cachedCuobjdump !== undefined) return cachedCuobjdump;
  const probe = runProcessSync('cuobjdump', ['--version']);
  cachedCuobjdump = (!probe.error && probe.status === 0) ? 'cuobjdump' : null;
  return cachedCuobjdump;
}

export function resolveObjdumpBin() {
  if (cachedObjdump !== undefined) return cachedObjdump;
  for (const bin of ['llvm-objdump', 'objdump']) {
    const probe = runProcessSync(bin, ['--version']);
    if (!probe.error && probe.status === 0) {
      cachedObjdump = bin;
      return cachedObjdump;
    }
  }
  cachedObjdump = null;
  return null;
}

/**
 * Parses `cuobjdump --dump-resource-usage` output into the `ptxasMap` format:
 *   Function _Z11gemm_kernel...:
 *    REG:64 STACK:0 SHARED:8192 LOCAL:32 CONSTANT[0]:380 TEXTURE:0 SURFACE:0 SAMPLER:0
 */
export function parseCuobjdumpResourceUsage(text) {
  const map = parsePtxasReport(text);
  let curFn = null;
  for (const raw of String(text || '').split(/\r?\n/)) {
    const t = raw.trim();
    const fnM = t.match(/^Function\s+([^\s:]+):?$/i);
    if (fnM) {
      curFn = fnM[1];
      if (!map.has(curFn)) {
        map.set(curFn, { registers: 0, spillStores: 0, spillLoads: 0, spillBytes: 0, smemBytes: 0, barriers: 0 });
      }
      continue;
    }
    if (!curFn) continue;
    const rec = map.get(curFn);
    const regM = t.match(/\bREG:(\d+)/i);
    const shM = t.match(/\bSHARED:(\d+)/i);
    const locM = t.match(/\bLOCAL:(\d+)/i);
    const stkM = t.match(/\bSTACK:(\d+)/i);
    if (regM) rec.registers = parseInt(regM[1], 10);
    if (shM) rec.smemBytes = parseInt(shM[1], 10);
    if (locM) {
      const localBytes = parseInt(locM[1], 10);
      if (localBytes > 0) {
        rec.spillStores = Math.max(rec.spillStores, localBytes);
        rec.spillLoads = Math.max(rec.spillLoads, localBytes);
        rec.spillBytes = Math.max(rec.spillBytes || 0, localBytes);
      }
    }
    if (stkM && parseInt(stkM[1], 10) > 0 && rec.spillStores === 0) {
      const stkBytes = parseInt(stkM[1], 10);
      rec.spillStores = stkBytes;
      rec.spillBytes = Math.max(rec.spillBytes || 0, stkBytes);
    }
  }
  return map;
}

/**
 * Parses `objdump -d -l` / `llvm-objdump -d -l` disassembly with DWARF `path:line` markers
 * into the `{ fileTable, targetIds, instructions }` format expected by `analyzeLoopDwarfAsm`.
 */
export function parseObjdumpDisassembly(text, targetFile = null) {
  const instructions = [];
  let curFile = null;
  let curLine = null;
  let curBelongs = false;
  let insnSinceFn = 0;

  for (const raw of String(text || '').split(/\r?\n/)) {
    const t = raw.trim();
    if (!t) continue;

    // Function label: `0000000000000000 <add_contiguous>:`
    if (/^[0-9a-fA-F]+\s+<[^>]+>:$/.test(t)) {
      insnSinceFn = 0;
      continue;
    }

    // DWARF file:line line: `/path/to/kernels.cpp:14` or `C:\path\kernels.cpp:14 (discriminator 1)`
    const locM = t.match(/^(.+?\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx|cu|cuh)):(\d+)(?:\s+\(discriminator.*\))?$/i);
    if (locM) {
      curFile = locM[1].trim();
      curLine = parseInt(locM[2], 10);
      curBelongs = matchesTargetFile(curFile, targetFile);
      continue;
    }

    // Instruction line: x86 byte-spaced hex (`48 89 e5  mov %rsp,%rbp`), ARM64 32-bit word (`a9bf7bfd  stp ...`), or bare mnemonic
    const insnM = raw.match(/^\s*[0-9a-fA-F]+:\s+(?:(?:[0-9a-fA-F]{8}\s+)|(?:[0-9a-fA-F]{2}\s+)+)?(.+)$/);
    if (!insnM) continue;
    const body = insnM[1].trim();
    if (!body) continue;

    insnSinceFn++;
    if (!curBelongs || !curLine) continue;

    instructions.push({
      fileId: 1,
      srcLine: curLine,
      text: body,
      isPrologue: insnSinceFn <= 6
    });
  }

  return { fileTable: new Map(), targetIds: null, instructions };
}

function isPrebuiltArtifactFresh({ pre, sourcePath, compileCtx }) {
  if (!sourcePath || !compileCtx?.outputObjectPath) return false;
  if (!fs.existsSync(sourcePath) || !fs.existsSync(compileCtx.outputObjectPath)) return false;

  try {
    const diskSrc = fs.readFileSync(sourcePath, 'utf8').replace(/\r\n/g, '\n');
    if (diskSrc !== pre.sourceCode) return false;

    const objMtime = fs.statSync(compileCtx.outputObjectPath).mtimeMs;
    const srcMtime = fs.statSync(sourcePath).mtimeMs;
    if (objMtime < srcMtime) return false;

    if (compileCtx.hostTuFile && fs.existsSync(compileCtx.hostTuFile)) {
      if (objMtime < fs.statSync(compileCtx.hostTuFile).mtimeMs) return false;
    }
    return true;
  } catch {
    return false;
  }
}

function buildCpuLoopsFromObjdump(pre, parsedAsm, objPath, profileNames) {
  return pre.loops.map(loop => {
    const [lStart, lEnd] = loop.source.loopLines;
    const elemBytes = loop.preCompile.elemBytes || 4;
    const strideElems = loop.preCompile.strideElems || 1;
    const cacheUtil = computeMemUtil(strideElems, elemBytes, 64);
    const loopAsm = analyzeLoopDwarfAsm(parsedAsm, [lStart, lEnd], elemBytes);

    const postCompile = {};
    for (const pName of profileNames) {
      if (!loopAsm) {
        postCompile[pName] = {
          status: 'unmatched',
          compiler: `objdump (${path.basename(objPath)})`,
          vecCode: 'NONE',
          vecReason: null,
          regBits: 32,
          lanes: 1,
          unroll: 1,
          elemsPerIter: 1,
          stepBytes: strideElems * elemBytes,
          strideElems,
          cacheUtil,
          guardBranches: 0,
          hasFma: false,
          hasBranchlessMask: false,
          hasHorizontalMerge: false,
          hotLabel: 'unmatched',
          hotLoopAsm: [],
          asmLines: [],
          epilogueAsm: [],
          bottleneck: { primary: cacheUtil < 0.5 ? 'cache-waste' : 'mem-bw', arithIntensity: 0, memUtil: cacheUtil, gatherScatterOps: 0, depChain: 0, stackSpills: 0, occupancyPct: null }
        };
      } else {
        const lanes = loopAsm.observedLanes;
        let primary = 'mem-bw';
        if (loopAsm.gatherScatterOps >= 2 || (loop.preCompile.layoutOrder === 'aos' && lanes > 1)) primary = 'gather-scatter';
        else if (cacheUtil < 0.5) primary = 'cache-waste';
        else if (loopAsm.stackSpills > 0) primary = 'reg-spill';
        else if (loopAsm.arithIntensity >= 1.5) primary = 'compute';

        postCompile[pName] = {
          status: 'observed',
          compiler: `objdump (${path.basename(objPath)})`,
          vecCode: lanes > 1 ? 'VEC' : 'NONE',
          vecReason: null,
          regBits: loopAsm.regBits,
          lanes,
          unroll: 1,
          elemsPerIter: lanes,
          stepBytes: strideElems * elemBytes,
          strideElems,
          cacheUtil,
          guardBranches: loopAsm.guardBranches,
          hasFma: loopAsm.hasFma,
          hasBranchlessMask: loopAsm.hasBranchlessMask,
          hasHorizontalMerge: loop.preCompile.shape === 'reduce' && lanes > 1,
          hotLabel: `L${loop.source.innerLoopLine}`,
          hotLoopAsm: loopAsm.hotLoopAsm,
          asmLines: loopAsm.asmLines,
          epilogueAsm: [],
          bottleneck: {
            primary,
            arithIntensity: loopAsm.arithIntensity,
            memUtil: cacheUtil,
            gatherScatterOps: loopAsm.gatherScatterOps,
            depChain: loopAsm.depChain,
            stackSpills: loopAsm.stackSpills,
            occupancyPct: null
          }
        };
      }
    }
    return { ...loop, postCompile };
  });
}

export function tryLoadPrebuiltArtifact({ pre, sourcePath, compileCtx, targetFile, cudaArch = 'sm_86', nvccPath = '', profileNames = ['precise', 'fast'] }) {
  if (!isPrebuiltArtifactFresh({ pre, sourcePath, compileCtx })) return null;
  const objPath = compileCtx.outputObjectPath;

  if (pre.targetKind === 'gpu') {
    const cuobj = resolveCuobjdumpBin(nvccPath);
    if (!cuobj) return null;
    const ptxRes = runProcessSync(cuobj, ['--dump-ptx', objPath]);
    const resRes = runProcessSync(cuobj, ['--dump-resource-usage', objPath]);
    if (ptxRes.error || ptxRes.status !== 0) return null;

    const arch = compileCtx.cudaArch || cudaArch;
    const build = {
      adapter: 'cuda',
      arch,
      compiler: `cuobjdump (${path.basename(objPath)})`,
      ptxasMap: parseCuobjdumpResourceUsage(`${resRes.stdout || ''}\n${resRes.stderr || ''}`),
      ptxBlocks: parsePtxEntries(ptxRes.stdout || '', targetFile)
    };
    const loops = pre.loops.map(k => ({ ...k, postCompile: { [arch]: matchCudaKernelPost(k, build) } }));
    if (!loops.some(l => l.postCompile[arch]?.status === 'observed')) return null;

    return {
      ...pre,
      compiledAt: new Date().toISOString(),
      adapter: 'cuda',
      artifactFastPath: true,
      compileCommandsUsed: true,
      borrowedFromHostTu: Boolean(compileCtx.borrowedFromHostTu),
      profiles: [arch],
      schemaHealth: { status: 'ok', warnings: [] },
      loops
    };
  }

  const objdump = resolveObjdumpBin();
  if (!objdump) return null;
  const args = process.arch === 'arm64' ? ['-d', '-l', objPath] : ['-d', '-l', '-M', 'att', objPath];
  const res = runProcessSync(objdump, args);
  if (res.error || res.status !== 0 || !res.stdout) return null;

  const parsedAsm = parseObjdumpDisassembly(res.stdout, targetFile);
  if (parsedAsm.instructions.length === 0) return null;

  const loops = buildCpuLoopsFromObjdump(pre, parsedAsm, objPath, profileNames);
  if (!loops.some(l => profileNames.some(p => l.postCompile[p]?.status === 'observed'))) return null;

  return {
    ...pre,
    compiledAt: new Date().toISOString(),
    adapter: 'objdump',
    artifactFastPath: true,
    compileCommandsUsed: true,
    borrowedFromHostTu: Boolean(compileCtx.borrowedFromHostTu),
    profiles: profileNames,
    schemaHealth: { status: 'ok', warnings: [] },
    loops
  };
}

export async function tryLoadPrebuiltArtifactAsync({ pre, sourcePath, compileCtx, targetFile, cudaArch = 'sm_86', nvccPath = '', profileNames = ['precise', 'fast'], signal = null }) {
  if (!isPrebuiltArtifactFresh({ pre, sourcePath, compileCtx })) return null;
  const objPath = compileCtx.outputObjectPath;

  if (pre.targetKind === 'gpu') {
    const cuobj = resolveCuobjdumpBin(nvccPath);
    if (!cuobj) return null;
    const [ptxRes, resRes] = await Promise.all([
      runProcessAsync(cuobj, ['--dump-ptx', objPath], { signal }),
      runProcessAsync(cuobj, ['--dump-resource-usage', objPath], { signal })
    ]);
    if (ptxRes.error || ptxRes.status !== 0) return null;

    const arch = compileCtx.cudaArch || cudaArch;
    const build = {
      adapter: 'cuda',
      arch,
      compiler: `cuobjdump (${path.basename(objPath)})`,
      ptxasMap: parseCuobjdumpResourceUsage(`${resRes.stdout || ''}\n${resRes.stderr || ''}`),
      ptxBlocks: parsePtxEntries(ptxRes.stdout || '', targetFile)
    };
    const loops = pre.loops.map(k => ({ ...k, postCompile: { [arch]: matchCudaKernelPost(k, build) } }));
    if (!loops.some(l => l.postCompile[arch]?.status === 'observed')) return null;

    return {
      ...pre,
      compiledAt: new Date().toISOString(),
      adapter: 'cuda',
      artifactFastPath: true,
      compileCommandsUsed: true,
      borrowedFromHostTu: Boolean(compileCtx.borrowedFromHostTu),
      profiles: [arch],
      schemaHealth: { status: 'ok', warnings: [] },
      loops
    };
  }

  const objdump = resolveObjdumpBin();
  if (!objdump) return null;
  const args = process.arch === 'arm64' ? ['-d', '-l', objPath] : ['-d', '-l', '-M', 'att', objPath];
  const res = await runProcessAsync(objdump, args, { signal });
  if (res.error || res.status !== 0 || !res.stdout) return null;

  const parsedAsm = parseObjdumpDisassembly(res.stdout, targetFile);
  if (parsedAsm.instructions.length === 0) return null;

  const loops = buildCpuLoopsFromObjdump(pre, parsedAsm, objPath, profileNames);
  if (!loops.some(l => profileNames.some(p => l.postCompile[p]?.status === 'observed'))) return null;

  return {
    ...pre,
    compiledAt: new Date().toISOString(),
    adapter: 'objdump',
    artifactFastPath: true,
    compileCommandsUsed: true,
    borrowedFromHostTu: Boolean(compileCtx.borrowedFromHostTu),
    profiles: profileNames,
    schemaHealth: { status: 'ok', warnings: [] },
    loops
  };
}
