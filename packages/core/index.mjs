/**
 * mouselens · Core Entrypoint
 * Exposes `analyzePre(srcText)` (0ms, zero compiler) and `analyzePost(srcText, opts)` (real MSVC).
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { IR_SCHEMA_VERSION, TARGET_PROFILES } from './ir.mjs';
import { parsePreCompile } from './pre-ast.mjs';
import { compileWithMsvc, matchLoopPost } from './adapters/msvc.mjs';

export { parsePreCompile } from './pre-ast.mjs';
export { IR_SCHEMA_VERSION, TARGET_PROFILES, hashSource, computeMemUtil } from './ir.mjs';

export function analyzePre(srcText, { fileName = 'kernels.cpp', targetProfile = 'cpu-x86-avx2' } = {}) {
  const parsed = parsePreCompile(srcText, fileName);
  return {
    schemaVersion: IR_SCHEMA_VERSION,
    targetProfile,
    hardware: TARGET_PROFILES[targetProfile] || TARGET_PROFILES['cpu-x86-avx2'],
    sourceFile: fileName,
    sourceCode: String(srcText || '').replace(/\r\n/g, '\n'),
    functions: parsed.functions,
    loops: parsed.loops
  };
}

export function analyzePost(srcText, {
  fileName = 'kernels.cpp',
  targetProfile = 'cpu-x86-avx2',
  profiles = { precise: [], fast: ['/fp:fast'] },
  workDir = null
} = {}) {
  const pre = analyzePre(srcText, { fileName, targetProfile });
  const dir = workDir || fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-'));
  const cleanup = !workDir;
  fs.mkdirSync(dir, { recursive: true });

  const tempSrc = path.join(dir, path.basename(fileName));
  fs.writeFileSync(tempSrc, pre.sourceCode, 'utf8');

  try {
    const builds = {};
    for (const [pName, flags] of Object.entries(profiles)) {
      builds[pName] = compileWithMsvc(tempSrc, dir, pName, flags);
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
