/**
 * mouselens · Core Entrypoint
 * Exposes `analyzePre(srcText)` (0ms, zero compiler) and `analyzePost(srcText, opts)`
 * auto-dispatching MSVC (C/C++ CPU SIMD) and CUDA `nvcc`/`ptxas` (GPU SIMT/Warp).
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { IR_SCHEMA_VERSION, TARGET_PROFILES, detectTargetKind } from './ir.mjs';
import { parsePreCompile, parseCudaPreCompile } from './pre-ast.mjs';
import { compileWithMsvc, matchLoopPost, hasMsvc, resolveMsvcToolchain } from './adapters/msvc.mjs';
import { compileWithCuda, matchCudaKernelPost, hasNvcc, resolveNvccBin } from './adapters/cuda.mjs';

export { parsePreCompile, parseCudaPreCompile } from './pre-ast.mjs';
export { hasMsvc, resolveMsvcToolchain } from './adapters/msvc.mjs';
export { hasNvcc, resolveNvccBin } from './adapters/cuda.mjs';
export { IR_SCHEMA_VERSION, TARGET_PROFILES, hashSource, computeMemUtil, isCudaFile, detectTargetKind } from './ir.mjs';

export function analyzePre(srcText, { fileName = 'kernels.cpp', targetProfile = null } = {}) {
  const targetKind = targetProfile
    ? (TARGET_PROFILES[targetProfile]?.kind || detectTargetKind(srcText, fileName))
    : detectTargetKind(srcText, fileName);
  const resolvedProfile = targetProfile || (targetKind === 'gpu' ? 'gpu-cuda-sm' : 'cpu-x86-avx2');
  const parsed = targetKind === 'gpu'
    ? parseCudaPreCompile(srcText, fileName)
    : parsePreCompile(srcText, fileName);

  return {
    schemaVersion: IR_SCHEMA_VERSION,
    targetKind,
    targetProfile: resolvedProfile,
    hardware: TARGET_PROFILES[resolvedProfile] || TARGET_PROFILES['cpu-x86-avx2'],
    sourceFile: fileName,
    sourceCode: String(srcText || '').replace(/\r\n/g, '\n'),
    functions: parsed.functions,
    loops: parsed.loops
  };
}

export function analyzePost(srcText, {
  fileName = 'kernels.cpp',
  targetProfile = null,
  profiles = { precise: [], fast: ['/fp:fast'] },
  cudaArch = 'sm_86',
  msvcPath = '',
  nvccPath = '',
  workDir = null
} = {}) {
  const pre = analyzePre(srcText, { fileName, targetProfile });
  const dir = workDir || fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-'));
  const cleanup = !workDir;
  fs.mkdirSync(dir, { recursive: true });

  const defaultBase = pre.targetKind === 'gpu' ? 'kernels.cu' : 'kernels.cpp';
  const tempSrc = path.join(dir, path.basename(fileName || defaultBase));
  fs.writeFileSync(tempSrc, pre.sourceCode, 'utf8');

  try {
    if (pre.targetKind === 'gpu') {
      const build = compileWithCuda(tempSrc, dir, cudaArch, { nvccPath, msvcPath });
      const loops = pre.loops.map(kernel => ({
        ...kernel,
        postCompile: {
          [cudaArch]: matchCudaKernelPost(kernel, build)
        }
      }));
      return {
        ...pre,
        compiledAt: new Date().toISOString(),
        profiles: [cudaArch],
        loops
      };
    }

    const builds = {};
    for (const [pName, flags] of Object.entries(profiles)) {
      builds[pName] = compileWithMsvc(tempSrc, dir, pName, flags, { msvcPath });
    }

    const loops = pre.loops.map(loop => {
      const postCompile = {};
      for (const pName of Object.keys(profiles)) {
        postCompile[pName] = matchLoopPost(loop, builds[pName]);
      }
      return { ...loop, postCompile };
    });

    return {
      ...pre,
      compiledAt: new Date().toISOString(),
      profiles: Object.keys(profiles),
      loops
    };
  } finally {
    if (cleanup) fs.rmSync(dir, { recursive: true, force: true });
  }
}
