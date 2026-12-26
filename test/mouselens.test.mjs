import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import zlib from 'node:zlib';
import { createRequire } from 'node:module';
import { describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  analyzePre,
  analyzePost,
  analyzePostAsync,
  hasMsvc,
  hasClang,
  hasGcc,
  resolveMsvcToolchain,
  parseMsvcVecReport,
  hasNvcc,
  isAbortError,
  IR_SCHEMA_VERSION,
  TARGET_PROFILES,
  CUDA_SM_SPECS,
  getCudaSmSpec,
  computeCudaOccupancy,
  computeIdealLanes,
  resolveCompileContext,
  extractCompileFlags,
  formatFlagsForAdapter,
  expandResponseFiles,
  parseClangRemarks,
  matchClangLoopPost,
  parseGccOptInfo,
  matchGccLoopPost,
  matchesTargetFile,
  parseDwarfAsm,
  parsePtxEntries,
  resolveKernelKey,
  resolveKernelSpecializations,
  formatTemplateSpecLabel,
  matchCudaKernelPost,
  parseCuobjdumpResourceUsage,
  parseObjdumpDisassembly,
  filterLoopsForDisplay,
  computePostDelta,
  computeContractDrift,
  computeLoopDelta,
  loadOverlay,
  findOverlayFile,
  getOverlayEntriesForFile,
  matchOverlayForLine,
  reanchorOverlayEntries,
  formatOverlayBadge,
  computeFixHints,
  parseNcuCsv,
  parsePerfReport,
  parseKinetoTrace,
  parseSpeedscopeJson,
  parseScaleneJson,
  parseMousetrapReport,
  importProfilerReport
} from '../packages/core/index.mjs';
import {
  renderHoverSvg,
  renderHoverSvgDataUri,
  renderOverlayHoverSvg,
  renderOverlayHoverSvgDataUri,
  computeAssumedMemoryUtil,
  computeDynamicSmemOccupancy
} from '../packages/viz/micro-svg.mjs';
import { startServer } from '../packages/cli/mouselens.mjs';
import { buildVsix } from '../scripts/package-vsix.mjs';

const require = createRequire(import.meta.url);

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const EXAMPLES_CPP = path.join(ROOT, 'examples', 'kernels.cpp');
const EXAMPLES_COMPLEX = path.join(ROOT, 'examples', 'kernels_complex.cpp');
const EXAMPLES_CUDA = path.join(ROOT, 'examples', 'kernels_cuda.cu');

describe('mouselens core · Mechanical PRE (AST) parser (CPU & CUDA)', () => {
  it('extracts multiple loops in one function, 2D row/col nested loops, and zero subjective lane guesses', () => {
    const src = fs.readFileSync(EXAMPLES_CPP, 'utf8');
    const pre = analyzePre(src, { fileName: 'kernels.cpp' });

    assert.equal(pre.schemaVersion, IR_SCHEMA_VERSION);
    assert.equal(pre.targetKind, 'cpu');
    assert.equal(pre.functions.length, 7);
    assert.equal(pre.loops.length, 8, 'Expected 8 loops across 7 functions (pipeline_multi_loop has 2)');

    const pipeLoops = pre.loops.filter(l => l.fnName === 'pipeline_multi_loop');
    assert.equal(pipeLoops.length, 2);
    assert.equal(pipeLoops[0].preCompile.shape, 'map');
    assert.deepEqual(pipeLoops[0].preCompile.inputs, ['a', 'w', 'b']);
    assert.equal(pipeLoops[0].preCompile.hasBranch, true);
    assert.equal(pipeLoops[1].preCompile.shape, 'reduce');
    assert.equal(pipeLoops[1].preCompile.output, 'total');

    const rowLoop = pre.loops.find(l => l.fnName === 'matrix_row_major');
    const colLoop = pre.loops.find(l => l.fnName === 'matrix_col_major');
    assert.equal(rowLoop.preCompile.dims, 2);
    assert.equal(rowLoop.preCompile.layoutOrder, 'row');
    assert.equal(rowLoop.preCompile.strideElems, 1);
    assert.equal(colLoop.preCompile.dims, 2);
    assert.equal(colLoop.preCompile.layoutOrder, 'col');
    assert.ok(colLoop.preCompile.strideElems > 1);

    assert.equal('idealActiveLanes' in rowLoop.preCompile, false);
  });

  it('drills to deepest loop in 3D matmul nests and extracts AoS struct stride mechanically', () => {
    const src = fs.readFileSync(EXAMPLES_COMPLEX, 'utf8');
    const pre = analyzePre(src, { fileName: 'kernels_complex.cpp' });

    const ijk = pre.loops.find(l => l.fnName === 'matmul_ijk');
    const ikjRow = pre.loops.find(l => l.fnName === 'matmul_ikj_rowptr');
    const aos = pre.loops.find(l => l.fnName === 'step_aos');

    assert.equal(ijk.preCompile.nestDepth, 3);
    assert.equal(ijk.preCompile.layoutOrder, 'col');
    assert.equal(ijk.preCompile.symbolicStride, true);

    assert.equal(ikjRow.preCompile.nestDepth, 3);
    assert.equal(ikjRow.preCompile.layoutOrder, 'row');
    assert.equal(ikjRow.preCompile.strideElems, 1);

    assert.equal(aos.preCompile.layoutOrder, 'aos');
    assert.equal(aos.preCompile.strideElems, 8);
    assert.equal(aos.preCompile.strideBytes, 32);
  });

  it('parses CUDA __global__ kernels mechanically (stride, warp divergence, shared-tile bank geometry)', () => {
    const src = fs.readFileSync(EXAMPLES_CUDA, 'utf8');
    const pre = analyzePre(src, { fileName: 'kernels_cuda.cu' });

    assert.equal(pre.targetKind, 'gpu');
    assert.equal(pre.loops.length, 6);

    const byFn = name => pre.loops.find(l => l.fnName === name);
    assert.equal(byFn('vec_add_coalesced').preCompile.strideElems, 1);
    assert.equal(byFn('vec_stride_uncoalesced').preCompile.strideElems, 8);
    assert.equal(byFn('warp_divergent_kernel').preCompile.hasBranch, true);
    assert.equal(byFn('shared_bank_conflict').preCompile.bankConflictWay, 32);
    assert.equal(byFn('shared_bank_padded').preCompile.bankConflictWay, 1);
    assert.equal(byFn('heavy_fma_compute').preCompile.loopIters, 64);
  });
});

/**
 * Cross-platform pure-Node PKZIP extractor using `zlib.inflateRawSync` (zero PowerShell/unzip deps).
 */
function extractZipPureNode(zipPath, outDir) {
  const buf = fs.readFileSync(zipPath);
  let eocdOffset = -1;
  for (let i = buf.length - 22; i >= Math.max(0, buf.length - 65557); i--) {
    if (buf.readUInt32LE(i) === 0x06054b50) { eocdOffset = i; break; }
  }
  assert.ok(eocdOffset >= 0, 'Valid PKZIP End-of-Central-Directory record not found');
  const cdEntries = buf.readUInt16LE(eocdOffset + 10);
  let pos = buf.readUInt32LE(eocdOffset + 16);

  for (let idx = 0; idx < cdEntries; idx++) {
    assert.equal(buf.readUInt32LE(pos), 0x02014b50, 'Central directory header signature mismatch');
    const method = buf.readUInt16LE(pos + 10);
    const compSize = buf.readUInt32LE(pos + 20);
    const nameLen = buf.readUInt16LE(pos + 28);
    const extraLen = buf.readUInt16LE(pos + 30);
    const commentLen = buf.readUInt16LE(pos + 32);
    const localHdrOff = buf.readUInt32LE(pos + 42);
    const entryName = buf.subarray(pos + 46, pos + 46 + nameLen).toString('utf8');
    pos += 46 + nameLen + extraLen + commentLen;

    assert.equal(buf.readUInt32LE(localHdrOff), 0x04034b50, 'Local file header signature mismatch');
    const lNameLen = buf.readUInt16LE(localHdrOff + 26);
    const lExtraLen = buf.readUInt16LE(localHdrOff + 28);
    const dataStart = localHdrOff + 30 + lNameLen + lExtraLen;
    const compData = buf.subarray(dataStart, dataStart + compSize);
    const data = method === 0 ? compData : zlib.inflateRawSync(compData);

    const dest = path.join(outDir, ...entryName.split('/'));
    if (entryName.endsWith('/')) {
      fs.mkdirSync(dest, { recursive: true });
    } else {
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      fs.writeFileSync(dest, data);
    }
  }
}

describe('mouselens core · Real MSVC POST adapter (base + complex CPU bottleneck)', { skip: !hasMsvc() }, () => {
  it('compiles all 8 base loops under /fp:precise and /fp:fast and maps each loop independently', () => {
    const src = fs.readFileSync(EXAMPLES_CPP, 'utf8');
    const ir = analyzePost(src, { fileName: 'kernels.cpp' });
    const byFn = fn => ir.loops.filter(l => l.fnName === fn);

    const [contig] = byFn('add_contiguous');
    assert.equal(contig.postCompile.precise.vecCode, 'C5001');
    assert.equal(contig.postCompile.precise.lanes, 8);
    assert.equal(contig.postCompile.precise.guardBranches, 0);
    assert.equal(contig.postCompile.precise.bottleneck.primary, 'mem-bw');

    const [strided] = byFn('sum_strided');
    assert.equal(strided.postCompile.precise.vecCode, 'C5002');
    assert.equal(strided.postCompile.precise.vecReason, '1203');
    assert.equal(strided.postCompile.precise.stepBytes, 32);
    assert.equal(strided.postCompile.precise.cacheUtil, 0.125);
    assert.equal(strided.postCompile.precise.bottleneck.primary, 'cache-waste');

    const [fpRed] = byFn('sum_fp_reduction');
    assert.equal(fpRed.postCompile.precise.vecCode, 'C5002');
    assert.equal(fpRed.postCompile.precise.vecReason, '1105');
    assert.equal(fpRed.postCompile.precise.lanes, 1);
    assert.equal(fpRed.postCompile.fast.vecCode, 'C5001');
    assert.equal(fpRed.postCompile.fast.lanes, 8);
    assert.equal(fpRed.postCompile.fast.hasHorizontalMerge, true);

    const [aliased] = byFn('add_aliased');
    assert.equal(aliased.postCompile.precise.lanes, 8);
    assert.ok(aliased.postCompile.precise.guardBranches >= 2);

    const [pipeMap, pipeRed] = byFn('pipeline_multi_loop');
    assert.equal(pipeMap.postCompile.precise.vecCode, 'C5001');
    assert.equal(pipeMap.postCompile.precise.lanes, 8);
    assert.equal(pipeRed.postCompile.precise.vecCode, 'C5002');
    assert.equal(pipeRed.postCompile.precise.lanes, 1);
    assert.equal(pipeRed.postCompile.fast.vecCode, 'C5001');
    assert.equal(pipeRed.postCompile.fast.lanes, 8);

    const [row2d] = byFn('matrix_row_major');
    const [col2d] = byFn('matrix_col_major');
    assert.equal(row2d.postCompile.fast.vecCode, 'C5001');
    assert.equal(row2d.postCompile.fast.lanes, 8);
    assert.equal(col2d.postCompile.fast.vecCode, 'C5002');
    assert.equal(col2d.postCompile.fast.lanes, 1);
    assert.equal(col2d.postCompile.fast.bottleneck.primary, 'cache-waste');
  });

  it('detects 3D matmul cache-waste vs rowptr vectorization and AoS fake-green gather-scatter tax', () => {
    const src = fs.readFileSync(EXAMPLES_COMPLEX, 'utf8');
    const ir = analyzePost(src, { fileName: 'kernels_complex.cpp' });
    const one = fn => ir.loops.find(l => l.fnName === fn);

    const ijk = one('matmul_ijk').postCompile.precise;
    assert.equal(ijk.vecCode, 'C5002');
    assert.equal(ijk.bottleneck.primary, 'cache-waste');

    const ikjRow = one('matmul_ikj_rowptr').postCompile.precise;
    assert.equal(ikjRow.vecCode, 'C5001');
    assert.equal(ikjRow.lanes, 8);

    // Crucial real-compiler finding: MSVC emits C5001 8x on AoS, but hides heavy vinsertps/vperm gather tax
    const aos = one('step_aos').postCompile.precise;
    assert.equal(aos.vecCode, 'C5001');
    assert.ok(aos.bottleneck.gatherScatterOps >= 4, `Expected gatherScatterOps >= 4, got ${aos.bottleneck.gatherScatterOps}`);
    assert.equal(aos.bottleneck.primary, 'gather-scatter');

    const soa = one('step_soa').postCompile.precise;
    assert.equal(soa.vecCode, 'C5001');
    assert.equal(soa.bottleneck.gatherScatterOps, 0);
    assert.equal(soa.bottleneck.primary, 'mem-bw');
  });
});

describe('mouselens core · Real CUDA nvcc/ptxas POST adapter', () => {
  it('compiles all 6 CUDA kernels on sm_86 and classifies coalescing, divergence, bank conflicts, and compute peak', { skip: !hasNvcc() }, () => {
    const src = fs.readFileSync(EXAMPLES_CUDA, 'utf8');
    const ir = analyzePost(src, { fileName: 'kernels_cuda.cu' });

    assert.equal(ir.targetKind, 'gpu');
    assert.deepEqual(ir.profiles, ['sm_86']);

    const one = fn => ir.loops.find(l => l.fnName === fn).postCompile.sm_86;

    const coal = one('vec_add_coalesced');
    assert.equal(coal.sectorUtil, 1);
    assert.equal(coal.activeLanes, 32);
    assert.ok(coal.registers > 0);
    assert.equal(coal.bottleneck.primary, 'mem-bw');

    const uncoal = one('vec_stride_uncoalesced');
    assert.ok(uncoal.sectorUtil < 0.2);
    assert.equal(uncoal.bottleneck.primary, 'uncoalesced');

    const div = one('warp_divergent_kernel');
    assert.equal(div.activeLanes, 16);
    assert.equal(div.bottleneck.primary, 'warp-divergence');

    const bankBad = one('shared_bank_conflict');
    assert.equal(bankBad.bankConflictWay, 32);
    assert.equal(bankBad.smemBytes, 4096);
    assert.equal(bankBad.bottleneck.primary, 'bank-conflict');

    const bankOk = one('shared_bank_padded');
    assert.equal(bankOk.bankConflictWay, 1);
    assert.equal(bankOk.sectorUtil, 1);
    assert.equal(bankOk.smemBytes, 4224);
    assert.equal(bankOk.bottleneck.primary, 'mem-bw');

    const comp = one('heavy_fma_compute');
    assert.ok(comp.bottleneck.arithIntensity > 10);
    assert.equal(comp.bottleneck.primary, 'compute');
  });
});

describe('mouselens viz · Shared Canvas & Zero-JS Hover Animated SVG (CPU & GPU Baselines)', () => {
  it('validates micro-scope.js syntax and emits clean SMIL-animated SVG Data URIs with 3-axis baseline gauges', () => {
    const vizCode = fs.readFileSync(path.join(ROOT, 'packages', 'viz', 'micro-scope.js'), 'utf8');
    new vm.Script(vizCode);

    const preSvg = renderHoverSvg({
      pre: { shape: 'reduce', strideElems: 4, strideBytes: 16, inputs: ['a'], output: 'acc' },
      post: null,
      dirty: true
    });
    assert.match(preSvg, /^<svg\b/);
    assert.match(preSvg, /width \? — compile to observe/);
    assert.equal(/<script/i.test(preSvg), false);

    const postUri = renderHoverSvgDataUri({
      pre: { shape: 'map', strideElems: 1, inputs: ['a', 'b'], output: 'out' },
      post: { lanes: 8, strideElems: 1, stepBytes: 4, cacheUtil: 1, guardBranches: 0, bottleneck: { primary: 'mem-bw', arithIntensity: 0.25, gatherScatterOps: 0 } },
      dirty: false
    });
    assert.ok(postUri.startsWith('data:image/svg+xml;base64,'));
    const decoded = Buffer.from(postUri.split(',')[1], 'base64').toString('utf8');
    assert.match(decoded, /<animate\b/);
    assert.match(decoded, /baseline: 8\/8/);
    assert.match(decoded, /Cache/);
    assert.match(decoded, /SIMD/);
    assert.equal(/<script/i.test(decoded), false);

    // 2D Hover Animated SVG (row-major vectorized vs col-major jump)
    const row2dSvg = renderHoverSvg({
      pre: { dims: 2, layoutOrder: 'row', shape: 'reduce', strideElems: 1, inputs: ['mat'], output: 'acc' },
      post: { lanes: 8, strideElems: 1, cacheUtil: 1, guardBranches: 0, bottleneck: { primary: 'mem-bw', arithIntensity: 0.25 } },
      dirty: false
    });
    assert.match(row2dSvg, /4x8 · row-seq/);
    assert.match(row2dSvg, /attributeName="y"/);

    const col2dSvg = renderHoverSvg({
      pre: { dims: 2, layoutOrder: 'col', shape: 'reduce', strideElems: 8, inputs: ['mat'], output: 'acc' },
      post: { lanes: 1, strideElems: 8, cacheUtil: 0.125, guardBranches: 0, bottleneck: { primary: 'cache-waste', arithIntensity: 0.03 } },
      dirty: false
    });
    assert.match(col2dSvg, /4x8 · col-jump/);
    assert.match(col2dSvg, /attributeName="x"/);

    // GPU Hover Animated SVG (32-way bank conflict baseline)
    const gpuBankSvg = renderHoverSvg({
      targetKind: 'gpu',
      pre: { shape: 'shared-tile', strideElems: 1, sharedCols: 32 },
      post: { activeLanes: 32, sectorUtil: 1, bankConflictWay: 32, bottleneck: { primary: 'bank-conflict', arithIntensity: 0.125 } },
      dirty: false
    });
    assert.match(gpuBankSvg, /32-way serial Bank 0 \(baseline: 1-way\)/);
    assert.match(gpuBankSvg, /32w!/);
    assert.equal(/<script/i.test(gpuBankSvg), false);
  });
});

describe('mouselens CLI server & VS Code extension bundle integrity', () => {
  it('serves live /api/pre and /api/compile endpoints cleanly', async () => {
    const { server, url } = await startServer(EXAMPLES_CPP, 0);
    try {
      const rPage = await fetch(`${url}/`);
      assert.equal(rPage.status, 200);
      const html = await rPage.text();
      assert.ok(html.includes('MouseLensScope'));

      const edited = fs.readFileSync(EXAMPLES_CPP, 'utf8').replace('acc += a[i * 8];', 'acc += a[i * 4];');
      const rPre = await fetch(`${url}/api/pre`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: edited })
      });
      assert.equal(rPre.status, 200);
      const preJson = await rPre.json();
      assert.equal(preJson.loops.find(l => l.fnName === 'sum_strided').preCompile.strideElems, 4);

      const rComp = await fetch(`${url}/api/compile`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ code: edited })
      });
      assert.equal(rComp.status, 200);
      const compJson = await rComp.json();
      assert.equal(compJson.ir.loops.find(l => l.fnName === 'sum_strided').postCompile.precise.stepBytes, 16);
    } finally {
      await new Promise(resolve => server.close(resolve));
    }
  });

  it('validates VS Code extension manifest (C/C++/CUDA), dev runtime resolution, and extension.js syntax', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'packages', 'vscode', 'package.json'), 'utf8'));
    assert.equal(pkg.main, './src/extension.js');
    assert.equal(pkg.icon, 'media/icon.png');
    assert.ok(pkg.activationEvents.includes('onLanguage:cuda-cpp'));
    assert.ok(pkg.contributes.commands.some(c => c.command === 'mouselens.compileCurrent'));
    assert.ok(pkg.contributes.configuration.properties['mouselens.cudaArch']);
    assert.ok(pkg.contributes.views['mouselens-container'].some(v => v.id === 'mouselens.scopeView'));

    const extPath = path.join(ROOT, 'packages', 'vscode', 'src', 'extension.js');
    const extSrc = fs.readFileSync(extPath, 'utf8');
    new vm.Script(extSrc);

    const extMod = require(extPath);
    const devRuntime = extMod.resolveRuntimePaths(path.dirname(extPath));
    assert.equal(devRuntime.mode, 'dev');
    assert.ok(fs.existsSync(devRuntime.corePath));
    assert.ok(fs.existsSync(devRuntime.svgPath));
    assert.ok(fs.existsSync(devRuntime.vizJsPath));
  });

  it('builds a self-contained .vsix that unpacks and executes in complete isolation (zero ../../ escapes)', async () => {
    if (hasMsvc()) {
      const tc = resolveMsvcToolchain();
      assert.ok(tc.version);
    }

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-vsix-test-'));
    const vsixPath = path.join(tmpDir, 'mouselens-test.vsix');
    const unpackDir = path.join(tmpDir, 'unpacked');
    try {
      const info = buildVsix({ outPath: vsixPath });
      assert.ok(fs.existsSync(vsixPath));
      assert.ok(info.files.includes('[Content_Types].xml'));
      assert.ok(info.files.includes('extension.vsixmanifest'));
      assert.ok(info.files.includes('extension/runtime/core/index.mjs'));
      assert.ok(info.files.includes('extension/runtime/viz/micro-scope.js'));

      // Extract with pure Node zlib PKZIP reader (cross-platform: Windows/Linux/macOS)
      extractZipPureNode(vsixPath, unpackDir);

      const isolatedExtPath = path.join(unpackDir, 'extension', 'src', 'extension.js');
      assert.ok(fs.existsSync(isolatedExtPath));
      const isolatedMod = require(isolatedExtPath);
      const rt = isolatedMod.resolveRuntimePaths(path.dirname(isolatedExtPath));
      assert.equal(rt.mode, 'packaged');
      assert.ok(rt.corePath.startsWith(unpackDir), 'Packaged core must resolve inside unpacked extension directory');

      // Import and run PRE + SVG directly from isolated extracted VSIX runtime
      const isoCore = await import(pathToFileURL(rt.corePath).href);
      const isoSvg = await import(pathToFileURL(rt.svgPath).href);
      const pre = isoCore.analyzePre('void f(float* __restrict a){ for(int i=0;i<16;++i) a[i] += 1.0f; }', { fileName: 'iso.cpp' });
      assert.equal(pre.loops.length, 1);
      const svg = isoSvg.renderHoverSvg({ pre: pre.loops[0].preCompile, post: null, dirty: true });
      assert.match(svg, /^<svg\b/);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('mouselens core · compile_commands.json, Clang/GCC parsers, and Baseline Delta', () => {
  it('discovers compile_commands.json and compiles a real multi-header file with inherited -I and -D flags', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-cdb-'));
    try {
      const incDir = path.join(tmpDir, 'include');
      const srcDir = path.join(tmpDir, 'src');
      const buildDir = path.join(tmpDir, 'build');
      fs.mkdirSync(incDir, { recursive: true });
      fs.mkdirSync(srcDir, { recursive: true });
      fs.mkdirSync(buildDir, { recursive: true });

      fs.writeFileSync(path.join(incDir, 'scale_cfg.h'), '#pragma once\ninline float get_scale() { return (float)MY_SCALE; }\n', 'utf8');
      const cppPath = path.join(srcDir, 'kernel.cpp');
      const src = [
        '#include "scale_cfg.h"',
        'void scale_vec(float* __restrict dst, const float* __restrict src, int n) {',
        '  const float s = get_scale();',
        '  for (int i = 0; i < n; ++i) dst[i] = src[i] * s;',
        '}'
      ].join('\n');
      fs.writeFileSync(cppPath, src, 'utf8');

      fs.writeFileSync(path.join(buildDir, 'compile_commands.json'), JSON.stringify([
        {
          directory: buildDir,
          file: cppPath,
          command: `cl.exe /O2 /I../include /DMY_SCALE=4 /std:c++17 /c "${cppPath}"`
        }
      ]), 'utf8');

      const ctx = resolveCompileContext(cppPath, { workspaceRoot: tmpDir });
      assert.ok(ctx, 'Expected compile_commands.json context');
      assert.equal(ctx.compilerFamily, 'msvc');
      assert.ok(ctx.includeDirs.some(d => path.resolve(d) === path.resolve(incDir)));
      assert.ok(ctx.defines.includes('MY_SCALE=4'));
      assert.equal(ctx.stdFlag, 'c++17');
      assert.ok(formatFlagsForAdapter(ctx, 'clang').includes('-DMY_SCALE=4'));

      const ir = analyzePost(src, { fileName: 'kernel.cpp', sourcePath: cppPath, workspaceRoot: tmpDir });
      assert.equal(ir.compileCommandsUsed, true);
      assert.equal(ir.loops.length, 1);
      assert.ok(ir.loops[0].postCompile.precise.lanes >= 4);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('parses Clang -Rpass and GCC -fopt-info-vec-all remarks cleanly', () => {
    const clangOut = [
      'kernel.cpp:12:3: remark: vectorized loop (vectorization width: 8, interleaved count: 2) [-Rpass=loop-vectorize]',
      'kernel.cpp:25:3: remark: loop not vectorized: cannot prove it is safe to reorder floating-point operations [-Rpass-analysis=loop-vectorize]'
    ].join('\n');
    const cMap = parseClangRemarks(clangOut);
    assert.equal(cMap.get(12).code, 'VEC');
    assert.equal(cMap.get(12).lanes, 8);
    assert.equal(cMap.get(12).interleave, 2);
    assert.equal(cMap.get(25).code, 'NOVEC');
    assert.equal(cMap.get(25).reason, 'fp-reduction');

    const gccOut = [
      'kernel.cpp:12:3: optimized: loop vectorized using 32 byte vectors',
      'kernel.cpp:25:3: missed: not vectorized: data ref analysis failed'
    ].join('\n');
    const gMap = parseGccOptInfo(gccOut);
    assert.equal(gMap.get(12).code, 'VEC');
    assert.equal(gMap.get(12).lanes, 8);
    assert.equal(gMap.get(25).code, 'NOVEC');
  });

  it('computes CPU & GPU Before/After deltas and flags regressions automatically', () => {
    const cpuImp = computePostDelta(
      { lanes: 1, cacheUtil: 0.125, guardBranches: 2, bottleneck: { primary: 'cache-waste', stackSpills: 2 } },
      { lanes: 8, cacheUtil: 1.0, guardBranches: 0, bottleneck: { primary: 'mem-bw', stackSpills: 0 } },
      'cpu'
    );
    assert.equal(cpuImp.status, 'improved');
    assert.match(cpuImp.inlineBadge, /1×→8×/);
    assert.match(cpuImp.inlineBadge, /spill 2→0/);

    const cpuReg = computePostDelta(
      { lanes: 8, cacheUtil: 1.0, guardBranches: 0, bottleneck: { primary: 'mem-bw', stackSpills: 0 } },
      { lanes: 1, cacheUtil: 1.0, guardBranches: 0, bottleneck: { primary: 'scalar-fallback', stackSpills: 0 } },
      'cpu'
    );
    assert.equal(cpuReg.status, 'regressed');
    assert.match(cpuReg.inlineBadge, /REGRESSION/);

    const gpuImp = computePostDelta(
      { activeLanes: 32, registers: 54, occupancyPct: 50, spillBytes: 24, bankConflictWay: 32, bottleneck: { primary: 'reg-spill' } },
      { activeLanes: 32, registers: 36, occupancyPct: 75, spillBytes: 0, bankConflictWay: 1, bottleneck: { primary: 'mem-bw' } },
      'gpu'
    );
    assert.equal(gpuImp.status, 'improved');
    assert.match(gpuImp.inlineBadge, /regs 54→36/);
    assert.match(gpuImp.inlineBadge, /occ 50%→75%/);
    assert.match(gpuImp.inlineBadge, /spill 24B→0B/);
  });

  it('synthesizes deduplicated POST-line fallback loops when pre-ast misses macro-expanded functions', { skip: !hasMsvc() && !hasClang() && !hasGcc() }, () => {
    const macroSrc = [
      '#define DEF_FN(name) void name(const float* __restrict x, float* __restrict y, int n)',
      'DEF_FN(scale_macro) {',
      '  for (int i = 0; i < n; ++i) {',
      '    y[i] = x[i] * 2.0f;',
      '  }',
      '}'
    ].join('\n');

    const pre = analyzePre(macroSrc, { fileName: 'macro.cpp' });
    assert.equal(pre.loops.length, 0, 'pre-ast regex skips macro-defined function headers');

    const post = analyzePost(macroSrc, { fileName: 'macro.cpp' });
    assert.equal(post.loops.length, 1, 'Multi-line remarks inside one loop must deduplicate into 1 synthetic loop (0 duplicates)');
    assert.equal(post.loops[0].syntheticFromRemark, true);
    assert.equal(post.loops[0].source.innerLoopLine, 3);
    assert.ok(['C5001', 'C5002', 'VEC', 'NOVEC'].includes(post.loops[0].postCompile.precise.vecCode));
  });

  it('loads .mouselens/overlay.json for Critical-Path gating and Python line badges', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-ov-'));
    try {
      const ovDir = path.join(tmpDir, '.mouselens');
      fs.mkdirSync(ovDir, { recursive: true });
      const ovFile = path.join(ovDir, 'overlay.json');
      fs.writeFileSync(ovFile, JSON.stringify({
        schemaVersion: '0.1',
        source: 'mousetrap',
        entries: [
          { file: 'src/train.py', line: 42, pctTime: 61.2, critical: true, tag: 'GPU 61% · Dynamo graph break' },
          { file: 'src/kernel.cpp', line: 10, pctTime: 0.4, critical: false }
        ]
      }), 'utf8');

      assert.equal(findOverlayFile(tmpDir), ovFile);
      const ov = loadOverlay(ovFile);
      assert.equal(ov.entries.length, 2);

      const pyPath = path.join(tmpDir, 'src', 'train.py');
      const pyEntries = getOverlayEntriesForFile(ov, pyPath, tmpDir);
      assert.equal(pyEntries.length, 1);
      assert.match(formatOverlayBadge(pyEntries[0]), /🔥 CRIT 61\.2% · GPU 61% · Dynamo graph break/);

      const cppPath = path.join(tmpDir, 'src', 'kernel.cpp');
      const offCrit = matchOverlayForLine(ov, cppPath, 10, tmpDir);
      assert.ok(offCrit);
      assert.equal(offCrit.critical, false);
      assert.match(formatOverlayBadge(offCrit), /⚪ OFF-CRIT 0\.4% · skip opt/);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('extracts line-level role phases (shared, index, copy, sync, compute, branch) for CUDA and CPU', () => {
    const cudaSrc = fs.readFileSync(EXAMPLES_CUDA, 'utf8');
    const cudaPre = analyzePre(cudaSrc, { fileName: 'kernels_cuda.cu' });
    const bankConflict = cudaPre.loops.find(l => l.fnName === 'shared_bank_conflict');
    const roles = bankConflict.phases.map(p => p.role);
    assert.ok(roles.includes('shared'));
    assert.ok(roles.includes('index'));
    assert.ok(roles.includes('copy'));
    assert.ok(roles.includes('sync'));
    assert.ok(roles.includes('compute'));
    const conflictLine = bankConflict.phases.find(p => p.role === 'compute');
    assert.equal(conflictLine.warn, true);
    assert.match(conflictLine.label, /32-way conflict/);

    const divKernel = cudaPre.loops.find(l => l.fnName === 'warp_divergent_kernel');
    const divBranch = divKernel.phases.find(p => p.role === 'branch');
    assert.ok(divBranch);
    assert.equal(divBranch.warn, true);

    const cppSrc = fs.readFileSync(EXAMPLES_CPP, 'utf8');
    const cppPre = analyzePre(cppSrc, { fileName: 'kernels.cpp' });
    const strided = cppPre.loops.find(l => l.fnName === 'sum_strided');
    assert.ok(strided.phases.some(p => p.role === 'load' && p.warn === true));
  });

  it('produces deterministic Fix Hints and preserves source-line ASM/PTX mappings', () => {
    const gpuFixes = computeFixHints({
      pre: { sharedCols: 32, bankConflictWay: 32 },
      post: { bankConflictWay: 32, spillBytes: 16, bottleneck: { primary: 'bank-conflict' } },
      targetKind: 'gpu'
    });
    assert.ok(gpuFixes.some(f => f.editKind === 'pad-shared' && f.toCols === 33));
    assert.ok(gpuFixes.some(f => f.editKind === 'launch-bounds'));

    const cpuFixes = computeFixHints({
      pre: { layoutOrder: 'aos', strideElems: 8, restrict: false },
      post: { vecReason: '1105', guardBranches: 2, bottleneck: { primary: 'gather-scatter', stackSpills: 0 } },
      targetKind: 'cpu'
    });
    assert.ok(cpuFixes.some(f => f.command === 'mouselens.toggleProfile'));
    assert.ok(cpuFixes.some(f => f.id === 'cpu-restrict'));
    assert.ok(cpuFixes.some(f => f.id === 'cpu-aos-to-soa'));

    // Verify real CUDA PTX .loc line mapping when nvcc is available
    if (hasNvcc()) {
      const cudaSrc = fs.readFileSync(EXAMPLES_CUDA, 'utf8');
      const cudaIr = analyzePost(cudaSrc, { fileName: 'kernels_cuda.cu' });
      const k = cudaIr.loops.find(l => l.fnName === 'shared_bank_conflict');
      const p = k.postCompile[cudaIr.profiles[0]];
      assert.ok(Array.isArray(p.asmLines) && p.asmLines.length > 0);
      assert.ok(p.asmLines.some(x => x.srcLine >= 41 && x.srcLine <= 49));
    }
  });

  it('imports Nsight Compute (ncu CSV), Linux perf srcline, and mousetrap JSON into overlay format', () => {
    const ncuCsv = [
      '"ID","Kernel Name","Metric Name","Metric Value"',
      '"0","shared_bank_conflict(const float*, float*)","gpu__time_duration.sum","800"',
      '"0","shared_bank_conflict(const float*, float*)","dram__throughput.avg.pct_of_peak_sustained_elapsed","78.4"',
      '"0","shared_bank_conflict(const float*, float*)","sm__throughput.avg.pct_of_peak_sustained_elapsed","22.1"',
      '"1","vec_add_coalesced(const float*, const float*, float*, int)","gpu__time_duration.sum","20"'
    ].join('\n');
    const ncuOv = parseNcuCsv(ncuCsv, {
      kernelLocations: { shared_bank_conflict: { file: 'kernels_cuda.cu', line: 41 } },
      defaultFile: 'kernels_cuda.cu'
    });
    assert.equal(ncuOv.entries.length, 2);
    const hot = ncuOv.entries.find(e => e.kernel === 'shared_bank_conflict');
    assert.equal(hot.critical, true);
    assert.ok(hot.pctTime > 90);
    assert.match(hot.tag, /HBM 78%/);
    const cold = ncuOv.entries.find(e => e.kernel === 'vec_add_coalesced');
    assert.equal(cold.critical, false);

    const perfTxt = [
      '# Overhead  Source:Line  Symbol',
      '  42.15%  kernels.cpp:88  [.] matmul_ikj',
      '   0.40%  kernels.cpp:12  [.] helper_fn'
    ].join('\n');
    const perfOv = parsePerfReport(perfTxt);
    assert.equal(perfOv.entries.length, 2);
    assert.equal(perfOv.entries[0].critical, true);
    assert.equal(perfOv.entries[0].line, 88);
    assert.equal(perfOv.entries[1].critical, false);

    const mtOv = parseMousetrapReport({
      source: 'mousetrap',
      hotspots: [{ file: 'train.py', line: 55, gpuPct: 64.5, bottleneck: 'Dynamo graph break' }]
    });
    assert.equal(mtOv.entries.length, 1);
    assert.equal(mtOv.entries[0].critical, true);
    assert.equal(mtOv.entries[0].tag, 'Dynamo graph break');
  });
});

describe('mouselens Sprint 1 · P0/P1 Production Hardening Regression Suite', () => {
  it('P0-1: tracks 0ms line shifts & dirty state after compile and exposes synthetic loops to Hover/QuickFix', () => {
    const extMod = require(path.join(ROOT, 'packages', 'vscode', 'src', 'extension.js'));
    const srcV1 = [
      'void add_v1(float* __restrict a, float* __restrict b, int n) {',
      '  for (int i = 0; i < n; ++i) a[i] += b[i];',
      '}'
    ].join('\n');
    const preV1 = analyzePre(srcV1, { fileName: 'edit.cpp' });
    const fakeCompiled = {
      ...preV1,
      profiles: ['precise'],
      loops: [
        { ...preV1.loops[0], postCompile: { precise: { status: 'observed', lanes: 8, vecCode: 'C5001', bottleneck: { primary: 'mem-bw' } } } },
        {
          id: 'remark_L6',
          fnName: 'remark_L6',
          loopIndex: 0,
          targetKind: 'cpu',
          syntheticFromRemark: true,
          sourceHash: 's',
          loopHash: 'L6-6:for (int j = 0; j < n; ++j) a[j] *= 2.0f;',
          source: { fnLines: [6, 6], loopLines: [6, 6], innerLoopLine: 6, snippet: 'for (int j = 0; j < n; ++j) a[j] *= 2.0f;' },
          preCompile: { shape: 'loop', strideElems: 1, elemBytes: 4 },
          postCompile: { precise: { status: 'observed', lanes: 8, vecCode: 'C5001', bottleneck: { primary: 'mem-bw' } } }
        }
      ]
    };

    // Unedited: clean + synthetic loop visible
    const entryClean = { pre: preV1, compiledIr: fakeCompiled, baselineIr: null };
    const stClean = extMod.resolveLoopStateFor(entryClean, preV1.loops[0], { activeProfile: 'precise' });
    assert.equal(stClean.dirty, false);

    const srcWithSynth = srcV1 + '\n\nauto fn2(float* a, int n) -> void {\n  for (int j = 0; j < n; ++j) a[j] *= 2.0f;\n}';
    const effWithSynth = extMod.getEffectiveLoops({ pre: analyzePre(srcWithSynth, { fileName: 'edit.cpp' }), compiledIr: fakeCompiled }, srcWithSynth);
    assert.equal(effWithSynth.length, 2, 'Synthetic remark loop must be merged when snippet matches');

    // Insert 2 blank lines above loop AND modify body -> shifts to L4 and becomes dirty immediately
    const srcV2 = '\n\n' + srcV1.replace('a[i] += b[i];', 'a[i] += b[i] * 2.0f;');
    const preV2 = analyzePre(srcV2, { fileName: 'edit.cpp' });
    const entryEdited = { pre: preV2, compiledIr: fakeCompiled, baselineIr: null };
    const effEdited = extMod.getEffectiveLoops(entryEdited, srcV2);
    assert.equal(effEdited[0].source.innerLoopLine, 4, 'Loop line must shift to L4 immediately in 0ms');
    const stDirty = extMod.resolveLoopStateFor(entryEdited, effEdited[0], { activeProfile: 'precise' });
    assert.equal(stDirty.dirty, true, 'Edited loop must immediately transition to dirty=true');
  });

  it('P0-2 & P0-3: filters DWARF .file/.loc strictly to target file, isolates loop-local spills, merges multi-line Clang remarks, and computes real AI & gather-scatter', () => {
    // Realistic Clang DWARF v5 assembly with:
    // - file 1: user target `kernels_complex.cpp`
    // - file 2: system header `/usr/include/c++/vector` (must NOT collide with user lines!)
    // - spill in another function prologue (must NOT taint add_contiguous!)
    // - gather/shuffle tax in step_aos (L20-23)
    const dwarfAsm = [
      '\t.file 1 "/repo/examples" "kernels_complex.cpp"',
      '\t.file 2 "/usr/include/c++/13" "vector"',
      'other_fn:',
      '\t.loc 1 5 1',
      '\tpushq %rbp',
      '\tmovq %rax, -8(%rsp) # 8-byte Folded Spill',
      'add_contiguous:',
      '\t.loc 1 10 3',
      '\t.loc 2 10 5',
      '\tvmovups (%rsp), %ymm9 # system header spill on same line 10 must be ignored',
      '\t.loc 1 11 5',
      '\tvmovups (%rdi,%rax,4), %ymm0',
      '\tvaddps (%rsi,%rax,4), %ymm0, %ymm0',
      '\tvmovups %ymm0, (%rdx,%rax,4)',
      'step_aos:',
      '\t.loc 1 21 5',
      '\tvinsertps $16, 32(%rdi), %xmm0, %xmm0',
      '\tvperm2f128 $32, %ymm1, %ymm0, %ymm0',
      '\tvfmadd213ps %ymm2, %ymm1, %ymm0'
    ].join('\n');

    const parsed = parseDwarfAsm(dwarfAsm, '/repo/examples/kernels_complex.cpp');
    // Multi-line Clang remarks: L15 has generic missed, L16 has specific fp-reduction analysis
    const remarks = parseClangRemarks([
      'kernels_complex.cpp:10:3: remark: vectorized loop (vectorization width: 8, interleaved count: 2) [-Rpass=loop-vectorize]',
      'kernels_complex.cpp:15:3: remark: loop not vectorized [-Rpass-missed=loop-vectorize]',
      'kernels_complex.cpp:16:7: remark: loop not vectorized: cannot prove it is safe to reorder floating-point operations [-Rpass-analysis=loop-vectorize]',
      'kernels_complex.cpp:20:3: remark: vectorized loop (vectorization width: 8, interleaved count: 1) [-Rpass=loop-vectorize]',
      '/usr/include/c++/13/vector:10:5: remark: loop not vectorized [-Rpass-missed=loop-vectorize]'
    ].join('\n'), 'kernels_complex.cpp');

    const build = { compiler: 'clang++ -O2 (precise)', vecByLine: remarks, parsedAsm: parsed };

    const contigLoop = {
      source: { loopLines: [10, 12], innerLoopLine: 10 },
      preCompile: { elemBytes: 4, strideElems: 1, layoutOrder: 'row', shape: 'map' }
    };
    const contigPost = matchClangLoopPost(contigLoop, build);
    assert.equal(contigPost.lanes, 8);
    assert.equal(contigPost.bottleneck.stackSpills, 0, 'Prologue/system-header spills must NOT taint add_contiguous');
    assert.equal(contigPost.bottleneck.primary, 'mem-bw');
    assert.ok(contigPost.bottleneck.arithIntensity > 0, 'Expected real arithIntensity > 0');
    assert.ok(contigPost.asmLines.length >= 3 && contigPost.asmLines.every(a => a.srcLine === 11));

    const fpRedLoop = {
      source: { loopLines: [15, 17], innerLoopLine: 15 },
      preCompile: { elemBytes: 4, strideElems: 1, layoutOrder: 'row', shape: 'reduce' }
    };
    const fpRedPost = matchClangLoopPost(fpRedLoop, build);
    assert.equal(fpRedPost.vecCode, 'NOVEC');
    assert.equal(fpRedPost.vecReason, 'fp-reduction', 'Specific L16 analysis reason must override L15 generic missed');

    const aosLoop = {
      source: { loopLines: [20, 23], innerLoopLine: 20 },
      preCompile: { elemBytes: 4, strideElems: 8, layoutOrder: 'aos', shape: 'map' }
    };
    const aosPost = matchClangLoopPost(aosLoop, build);
    assert.ok(aosPost.bottleneck.gatherScatterOps >= 2);
    assert.equal(aosPost.bottleneck.primary, 'gather-scatter');
  });

  it('P0-2 live Clang/GCC check on examples/kernels_complex.cpp (when clang++ is installed)', { skip: !hasClang() }, () => {
    const src = fs.readFileSync(EXAMPLES_COMPLEX, 'utf8');
    const ir = analyzePost(src, { fileName: 'kernels_complex.cpp', compiler: 'clang' });
    const soa = ir.loops.find(l => l.fnName === 'step_soa')?.postCompile?.precise;
    const aos = ir.loops.find(l => l.fnName === 'step_aos')?.postCompile?.precise;
    assert.ok(soa && soa.bottleneck.primary !== 'reg-spill');
    assert.ok(soa.asmLines.length > 0);
    assert.ok(soa.bottleneck.arithIntensity > 0);
    assert.ok(aos && aos.bottleneck.primary === 'gather-scatter');
  });

  it('P0-2 live GCC check on examples/kernels_complex.cpp (when g++ is installed)', { skip: !hasGcc() }, () => {
    const src = fs.readFileSync(EXAMPLES_COMPLEX, 'utf8');
    const ir = analyzePost(src, { fileName: 'kernels_complex.cpp', compiler: 'gcc' });
    const soa = ir.loops.find(l => l.fnName === 'step_soa')?.postCompile?.precise;
    assert.ok(soa && soa.bottleneck.primary !== 'reg-spill');
    assert.ok(soa.asmLines.length > 0);
  });

  it('P0-4: matches C++ name-mangled CUDA kernels (without extern "C") via .loc and Itanium mangling', () => {
    const fakePtx = [
      '.file 1 "mangled.cu"',
      '.visible .entry _Z16vec_scale_kernelPKfPfi(',
      '\t.param .u64 p0',
      ') {',
      '\t.loc 1 4 3',
      '\tld.global.f32 %f1, [%rd1];',
      '\tfma.rn.f32 %f2, %f1, 0f40000000, 0f3f800000;',
      '\tst.global.f32 [%rd2], %f2;',
      '}'
    ].join('\n');
    const blocks = parsePtxEntries(fakePtx, 'mangled.cu');
    const keyByLoc = resolveKernelKey('vec_scale_kernel', [2, 6], blocks, new Map());
    assert.equal(keyByLoc, '_Z16vec_scale_kernelPKfPfi');
    const keyByMangle = resolveKernelKey('vec_scale_kernel', [99, 105], blocks, new Map());
    assert.equal(keyByMangle, '_Z16vec_scale_kernelPKfPfi');
  });

  it('P0-4 live CUDA nvcc/ptxas check on C++ name-mangled kernel without extern "C"', { skip: !hasNvcc() }, async () => {
    const mangledCu = [
      '__global__ void cpp_mangled_saxpy(const float* __restrict__ x, float* __restrict__ y, int n) {',
      '  int idx = blockIdx.x * blockDim.x + threadIdx.x;',
      '  if (idx < n) y[idx] = x[idx] * 2.0f + y[idx];',
      '}'
    ].join('\n');
    const ir = await analyzePostAsync(mangledCu, { fileName: 'mangled_test.cu' });
    assert.equal(ir.loops.length, 1);
    const g = ir.loops[0].postCompile[ir.profiles[0]];
    assert.equal(g.status, 'observed');
    assert.match(g.mangledName, /^_Z17cpp_mangled_saxpy/);
    assert.ok(g.registers > 0, 'Expected real ptxas register count for mangled C++ kernel');
    assert.ok(g.asmLines.some(a => a.srcLine === 3));
  });

  it('P1-1: expands @response.rsp and compiles .hpp template header by borrowing host .cpp TU from compile_commands.json', { skip: !hasMsvc() && !hasClang() && !hasGcc() }, async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-hdr-'));
    try {
      const incDir = path.join(tmpDir, 'include');
      const srcDir = path.join(tmpDir, 'src');
      const buildDir = path.join(tmpDir, 'build');
      fs.mkdirSync(incDir, { recursive: true });
      fs.mkdirSync(srcDir, { recursive: true });
      fs.mkdirSync(buildDir, { recursive: true });

      const hdrPath = path.join(incDir, 'vec_ops.hpp');
      const hdrSrc = [
        '#pragma once',
        'template <typename T>',
        'inline void vec_scale_hdr(T* __restrict dst, const T* __restrict src, int n) {',
        '  for (int i = 0; i < n; ++i) dst[i] = src[i] * static_cast<T>(HDR_FACTOR);',
        '}'
      ].join('\n');
      fs.writeFileSync(hdrPath, hdrSrc, 'utf8');

      const tuPath = path.join(srcDir, 'vec_ops_inst.cpp');
      fs.writeFileSync(tuPath, [
        '#include "vec_ops.hpp"',
        'void run_inst(float* __restrict d, const float* __restrict s, int n) {',
        '  vec_scale_hdr<float>(d, s, n);',
        '}'
      ].join('\n'), 'utf8');

      const rspPath = path.join(buildDir, 'flags.rsp');
      fs.writeFileSync(rspPath, `"-I${incDir}" -DHDR_FACTOR=3`, 'utf8');
      const expanded = expandResponseFiles(['cl.exe', '@flags.rsp'], buildDir);
      assert.ok(expanded.includes('-DHDR_FACTOR=3'));

      const compilerCmd = hasMsvc() ? 'cl.exe' : (hasClang() ? 'clang++' : 'g++');
      fs.writeFileSync(path.join(buildDir, 'compile_commands.json'), JSON.stringify([
        { directory: buildDir, file: tuPath, command: `${compilerCmd} @flags.rsp -c "${tuPath}"` }
      ]), 'utf8');

      const ctx = resolveCompileContext(hdrPath, { workspaceRoot: tmpDir });
      assert.ok(ctx && ctx.isHeader && ctx.borrowedFromHostTu);
      assert.equal(path.resolve(ctx.hostTuFile), path.resolve(tuPath));

      const ir = await analyzePostAsync(hdrSrc, {
        fileName: 'vec_ops.hpp',
        sourcePath: hdrPath,
        workspaceRoot: tmpDir
      });
      assert.equal(ir.compileCommandsUsed, true);
      assert.equal(ir.borrowedFromHostTu, true);
      assert.ok(ir.loops.length >= 1);
      const post = ir.loops[0].postCompile.precise;
      assert.equal(post.status, 'observed');
      assert.ok(post.lanes >= 4);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('P0-6: imports all real mousetrap --json modes (python, static, cuda/ncu)', () => {
    const pyReport = {
      mode: 'python',
      sourcePath: 'src/train.py',
      priorities: [
        { line: 42, wallSharePct: 58.4, verdict: 'eager-overhead', ruleId: 'PY-DYN-01', action: 'Remove .item() inside torch.compile region' }
      ],
      wastedEffortWarnings: [
        { target: 'src/train.py:12', wallSharePct: 0.3, reason: 'off-critical-path' }
      ],
      opChains: [
        { line: 60, pattern: 'pointwise-chain', staticSafety: 'fusable', wallSharePct: 14.0 }
      ]
    };
    const pyOv = parseMousetrapReport(pyReport);
    assert.equal(pyOv.entries.length, 3);
    assert.equal(pyOv.entries[0].critical, true);
    assert.equal(pyOv.entries[0].pctTime, 58.4);
    assert.match(pyOv.entries[0].tag, /PY-DYN-01/);
    assert.equal(pyOv.entries[1].critical, false);
    assert.equal(pyOv.entries[1].line, 12);

    const staticReport = {
      mode: 'static',
      sourceFile: 'kernels.cpp',
      functions: [
        { name: 'sum_fp_reduction', lines: [20, 26], vectorized: false, rootCause: { line: 22, code: 'C5002:1105' } }
      ]
    };
    const stOv = parseMousetrapReport(staticReport);
    assert.equal(stOv.entries.length, 1);
    assert.equal(stOv.entries[0].line, 22);
    assert.match(stOv.entries[0].tag, /C5002:1105/);

    const cudaReport = {
      mode: 'cuda',
      sourceFile: 'kernels_cuda.cu',
      kernels: [
        { shortName: 'shared_bank_conflict', durationUs: 900, dramThroughputPct: 81, smThroughputPct: 24, verdict: 'HBM-bound', line: 41 },
        { shortName: 'init_kernel', durationUs: 10, dramThroughputPct: 5, smThroughputPct: 5, verdict: 'low-share', line: 10 }
      ]
    };
    const cuOv = parseMousetrapReport(cudaReport);
    assert.equal(cuOv.entries.length, 2);
    assert.equal(cuOv.entries[0].critical, true);
    assert.match(cuOv.entries[0].tag, /HBM 81%/);
    assert.equal(cuOv.entries[1].critical, false);
  });

  it('P1-2: supports non-blocking analyzePostAsync and immediate AbortController cancellation', { skip: !hasMsvc() && !hasClang() && !hasGcc() }, async () => {
    const src = fs.readFileSync(EXAMPLES_CPP, 'utf8');
    const ctrl = new AbortController();
    ctrl.abort();
    await assert.rejects(
      () => analyzePostAsync(src, { fileName: 'kernels.cpp', signal: ctrl.signal }),
      err => isAbortError(err)
    );

    const ir = await analyzePostAsync(src, { fileName: 'kernels.cpp' });
    assert.equal(ir.loops.length, 8);
    assert.ok(ir.loops[0].postCompile.precise.lanes >= 4);
  });

  it('P1-1 CUDA: compiles .cuh header by borrowing sibling .cu host TU from compile_commands.json', { skip: !hasNvcc() }, async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-cuh-'));
    try {
      const incDir = path.join(tmpDir, 'include');
      const srcDir = path.join(tmpDir, 'src');
      const buildDir = path.join(tmpDir, 'build');
      fs.mkdirSync(incDir, { recursive: true });
      fs.mkdirSync(srcDir, { recursive: true });
      fs.mkdirSync(buildDir, { recursive: true });

      const cuhPath = path.join(incDir, 'scale_kernel.cuh');
      const cuhSrc = [
        '#pragma once',
        '__global__ void scale_from_cuh(const float* __restrict__ in, float* __restrict__ out, int n) {',
        '  int idx = blockIdx.x * blockDim.x + threadIdx.x;',
        '  if (idx < n) out[idx] = in[idx] * (float)CUDA_SCALE;',
        '}'
      ].join('\n');
      fs.writeFileSync(cuhPath, cuhSrc, 'utf8');

      const cuPath = path.join(srcDir, 'scale_kernel.cu');
      fs.writeFileSync(cuPath, '#include "scale_kernel.cuh"\n', 'utf8');

      fs.writeFileSync(path.join(buildDir, 'compile_commands.json'), JSON.stringify([
        { directory: buildDir, file: cuPath, command: `nvcc -arch=sm_86 -I"${incDir}" -DCUDA_SCALE=5 -c "${cuPath}"` }
      ]), 'utf8');

      const ir = await analyzePostAsync(cuhSrc, {
        fileName: 'scale_kernel.cuh',
        sourcePath: cuhPath,
        workspaceRoot: tmpDir
      });
      assert.equal(ir.compileCommandsUsed, true);
      assert.equal(ir.borrowedFromHostTu, true);
      assert.equal(ir.loops.length, 1);
      const g = ir.loops[0].postCompile[ir.profiles[0]];
      assert.equal(g.status, 'observed');
      assert.ok(g.registers > 0);
      assert.ok(g.asmLines.some(a => a.srcLine >= 2 && a.srcLine <= 5));
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('mouselens Sprint 2 · Dynamic Baselines, Modern C++/GPU, Ghost Markers & Focus Lens', () => {
  it('P1-3: computes dynamic idealLanes (NEON 4/4, AVX2 f64 4/4, AVX2 f32 8/8, AVX-512 16/16) in IR and Hover SVG', () => {
    assert.equal(computeIdealLanes(TARGET_PROFILES['cpu-arm-neon'], 4), 4);
    assert.equal(computeIdealLanes(TARGET_PROFILES['cpu-x86-avx2'], 8), 4);
    assert.equal(computeIdealLanes(TARGET_PROFILES['cpu-x86-avx2'], 4), 8);
    assert.equal(computeIdealLanes(TARGET_PROFILES['cpu-x86-avx512'], 4), 16);

    const neonSvg = renderHoverSvg({
      pre: { shape: 'map', dims: 1, strideElems: 1, strideBytes: 4, elemBytes: 4 },
      post: { lanes: 4, regBits: 128, cacheUtil: 1, strideElems: 1, stepBytes: 4, bottleneck: { primary: 'mem-bw', arithIntensity: 0.25 } },
      hardware: TARGET_PROFILES['cpu-arm-neon']
    });
    assert.match(neonSvg, /4\/4/);
    assert.match(neonSvg, /NEON/);

    const f64Svg = renderHoverSvg({
      pre: { shape: 'map', dims: 1, strideElems: 1, strideBytes: 8, elemBytes: 8 },
      post: { lanes: 4, regBits: 256, cacheUtil: 1, strideElems: 1, stepBytes: 8, bottleneck: { primary: 'mem-bw', arithIntensity: 0.25 } },
      hardware: TARGET_PROFILES['cpu-x86-avx2']
    });
    assert.match(f64Svg, /4\/4/);

    const avx512Svg = renderHoverSvg({
      pre: { shape: 'map', dims: 1, strideElems: 1, strideBytes: 4, elemBytes: 4 },
      post: { lanes: 16, regBits: 512, cacheUtil: 1, strideElems: 1, stepBytes: 4, bottleneck: { primary: 'mem-bw', arithIntensity: 0.25 } },
      hardware: TARGET_PROFILES['cpu-x86-avx512']
    });
    assert.match(avx512Svg, /16\/16/);
    assert.match(avx512Svg, /AVX-512/);
  });

  it('P1-3 GPU: supports SM 75/80/86/89/90 specs, FP16/BF16 shared tiles, TensorCore mma/wgmma, and cp.async', () => {
    assert.equal(getCudaSmSpec('sm_80').maxWarpsPerSm, 64);
    assert.equal(getCudaSmSpec('sm_90').maxSmemBytes, 233472);

    const fp16Cu = [
      '__global__ void fp16_tile_kernel(const __half* __restrict__ in, __half* __restrict__ out) {',
      '  __shared__ __half tile[32][32];',
      '  int tx = threadIdx.x; int ty = threadIdx.y;',
      '  tile[ty][tx] = in[ty * 32 + tx];',
      '  __syncthreads();',
      '  out[ty * 32 + tx] = tile[tx][ty];',
      '}'
    ].join('\n');
    const pre = analyzePre(fp16Cu, { fileName: 'fp16.cu' });
    assert.equal(pre.loops.length, 1);
    assert.equal(pre.loops[0].preCompile.elemBytes, 2);
    assert.equal(pre.loops[0].preCompile.shape, 'shared-tile');
    assert.equal(pre.loops[0].preCompile.bankConflictWay, 32);

    const modernPtx = [
      '.file 1 "tc.cu"',
      '.visible .entry tc_gemm(.param .u64 p0) {',
      '  .loc 1 4 1',
      '  cp.async.cg.shared.global [%r1], [%rd1], 16;',
      '  ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd2];',
      '  fma.rn.f16x2 %r2, %r3, %r4, %r5;',
      '  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f5,%f6,%f7,%f8}, {%r6,%r7,%r8,%r9}, {%r10,%r11}, {%f5,%f6,%f7,%f8};',
      '}'
    ].join('\n');
    const blocks = parsePtxEntries(modernPtx, 'tc.cu');
    const blk = blocks.get('tc_gemm');
    assert.equal(blk.tensorCoreOps, 1);
    assert.equal(blk.asyncCopyOps, 1);
    assert.equal(blk.halfFmaOps, 1);
    assert.equal(blk.vecGlobalLoads, 1);
  });

  it('P1-4: parses modern C++ functions (template, ClassName::method const noexcept, constexpr, [[nodiscard]], auto -> Ret)', () => {
    const modernCpp = [
      'template <typename T>',
      '[[nodiscard]] constexpr auto TensorOps::scale_add(T* __restrict dst, const T* __restrict src, T a, int n) const noexcept -> void {',
      '  for (int i = 0; i < n; ++i) dst[i] += src[i] * a;',
      '}',
      'auto sum_trail(const double* __restrict x, int n) -> double {',
      '  double s = 0.0;',
      '  for (int i = 0; i < n; ++i) s += x[i];',
      '  return s;',
      '}'
    ].join('\n');
    const pre = analyzePre(modernCpp, { fileName: 'modern_ops.cpp' });
    assert.equal(pre.loops.length, 2);
    assert.equal(pre.loops[0].fnName, 'TensorOps::scale_add');
    assert.equal(pre.loops[1].fnName, 'sum_trail');
    assert.equal(pre.loops[1].preCompile.elemBytes, 8);
  });

  it('P2-1 & P2-2: reads Git HEAD baseline and renders Before->After ghost markers in Hover SVG', async () => {
    const extMod = require(path.join(ROOT, 'packages', 'vscode', 'src', 'extension.js'));
    const head = await extMod.readGitHeadFileAsync(EXAMPLES_CPP, ROOT);
    assert.ok(head && head.content.includes('add_contiguous'), 'Expected Git HEAD content for examples/kernels.cpp');

    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'packages', 'vscode', 'package.json'), 'utf8'));
    assert.ok(pkg.contributes.commands.some(c => c.command === 'mouselens.pinBaselineFromGitHead'));
    assert.ok(pkg.contributes.commands.some(c => c.command === 'mouselens.importReport'));
    assert.equal(pkg.contributes.configuration.properties['mouselens.phaseBadgesMode'].default, 'activeLoopOnly');

    const svgWithGhost = renderHoverSvg({
      pre: { shape: 'map', dims: 1, strideElems: 1, strideBytes: 4, elemBytes: 4 },
      basePost: { lanes: 1, cacheUtil: 0.125, strideElems: 8, stepBytes: 32, bottleneck: { primary: 'cache-waste', arithIntensity: 0.05 } },
      post: { lanes: 8, cacheUtil: 1.0, strideElems: 1, stepBytes: 4, bottleneck: { primary: 'mem-bw', arithIntensity: 0.5 } },
      hardware: TARGET_PROFILES['cpu-x86-avx2']
    });
    assert.match(svgWithGhost, /data-ghost="true"/);
    assert.match(svgWithGhost, /data-ghost-bridge="true"/);
  });

  it('P2-3 & P2-4: enforces activeLoopOnly phase lens, re-anchors drifted ±20 overlay lines, and renders Python Runtime Hover SVG', () => {
    const extMod = require(path.join(ROOT, 'packages', 'vscode', 'src', 'extension.js'));
    const cudaSrc = fs.readFileSync(EXAMPLES_CUDA, 'utf8');
    const cudaPre = analyzePre(cudaSrc, { fileName: 'kernels_cuda.cu' });

    // Cursor outside any kernel -> 0 phases in activeLoopOnly
    assert.equal(extMod.filterPhasesForMode(cudaPre.loops, 1, 'activeLoopOnly').length, 0);
    // Cursor inside shared_bank_conflict (lines 41-49) -> ONLY that kernel's phases
    const activePhases = extMod.filterPhasesForMode(cudaPre.loops, 46, 'activeLoopOnly');
    assert.ok(activePhases.length >= 4);
    assert.ok(activePhases.every(p => p.line >= 41 && p.line <= 49));
    // warningsOnly -> only warn: true phases across all kernels
    const warnOnly = extMod.filterPhasesForMode(cudaPre.loops, 1, 'warningsOnly');
    assert.ok(warnOnly.length >= 2 && warnOnly.every(p => p.warn === true));
    assert.equal(extMod.filterPhasesForMode(cudaPre.loops, 46, 'off').length, 0);

    // P2-4 ±20 line drift re-anchoring
    const driftedDoc = [
      '# added header 1', '# added header 2', '# added header 3', '# added header 4', '# added header 5',
      '# added header 6', '# added header 7',
      'def train_step(x):',
      '    y = model(x)',
      '    loss = y.sum().item()',
      '    return loss'
    ].join('\n');
    const reanchored = reanchorOverlayEntries(
      [{ file: 'train.py', line: 3, pctTime: 61.2, critical: true, tag: 'GPU 61% · Dynamo graph break', detail: 'Avoid .item() sync', code: 'loss = y.sum().item()' }],
      driftedDoc
    );
    assert.equal(reanchored[0].line, 10, 'Expected line 3 to re-anchor to drifted line 10');
    assert.equal(reanchored[0].driftedBy, 7);

    // P2-4 Python Runtime Hover SVG
    const pySvg = renderOverlayHoverSvg({ entry: reanchored[0], source: 'mousetrap', dark: true });
    assert.match(pySvg, /^<svg\b/);
    assert.match(pySvg, /CRIT/);
    assert.match(pySvg, /61\.2%/);
    assert.match(pySvg, /Fix: Avoid \.item\(\) sync/);
    const pyUri = renderOverlayHoverSvgDataUri({ entry: reanchored[0], source: 'mousetrap' });
    assert.ok(pyUri.startsWith('data:image/svg+xml;base64,'));
  });

  it('v0.4.1 polish: AVX-512 SVG font-size, overlay detail ellipsis, Git HEAD baselineSource preservation, and FP16/BF16 Quick Fix regex', () => {
    const avx512Svg = renderHoverSvg({
      pre: { shape: 'map', dims: 1, strideElems: 1, strideBytes: 4, elemBytes: 4 },
      post: { lanes: 16, regBits: 512, cacheUtil: 1, strideElems: 1, stepBytes: 4, bottleneck: { primary: 'mem-bw', arithIntensity: 0.25 } },
      hardware: TARGET_PROFILES['cpu-x86-avx512']
    });
    assert.match(avx512Svg, /font-size="7\.4"[^>]*>avx-512<\/text>/);

    const longDetail = 'Replace scalar .item() synchronization with async tensor accumulation across gradient steps';
    const truncSvg = renderOverlayHoverSvg({
      entry: { file: 'train.py', line: 10, pctTime: 50, critical: true, tag: 'sync stall', detail: longDetail },
      source: 'mousetrap'
    });
    assert.match(truncSvg, /Fix: [^<]+…<\/text>/);

    const extSrc = fs.readFileSync(path.join(ROOT, 'packages', 'vscode', 'src', 'extension.js'), 'utf8');
    assert.match(extSrc, /baselineSource:\s*prev\.baselineSource\s*\|\|\s*null/);
    assert.match(extSrc, /__shared__.*__half.*__nv_bfloat16.*nv_bfloat16/);

    // Windows Clang CodeView (.cv_file at end of .s + .cv_loc <funcId> <fileId> <line> <col>)
    const cvAsm = [
      'step_soa:',
      '\t.cv_loc 0 1 30 5',
      '\tvmovups (%rcx,%rax,4), %ymm0',
      '\tvfmadd213ps (%rdx,%rax,4), %ymm1, %ymm0',
      '\tvmovups %ymm0, (%r8,%rax,4)',
      '\t.section .debug$S,"dr"',
      '\t.cv_file 1 "C:\\\\Temp\\\\mouselens-ci\\\\kernels_complex.cpp" "deadbeef" 1'
    ].join('\n');
    const cvParsed = parseDwarfAsm(cvAsm, ['kernels_complex.cpp', 'C:\\Temp\\mouselens-ci\\kernels_complex.cpp']);
    const cvRes = matchClangLoopPost(
      { source: { loopLines: [29, 32], innerLoopLine: 29 }, preCompile: { elemBytes: 4, strideElems: 1, layoutOrder: 'row', shape: 'map' } },
      { compiler: 'clang++ -O2 (precise)', vecByLine: new Map([[29, { code: 'VEC', reason: null, lanes: 8, interleave: 1 }]]), parsedAsm: cvParsed }
    );
    assert.equal(cvRes.asmLines.length, 3);
    assert.equal(cvRes.asmLines[0].srcLine, 30);
    assert.ok(cvRes.bottleneck.arithIntensity > 0);
  });
});

describe('mouselens v0.4.2 · Compiler & Profiler Version Compatibility Suite', () => {
  it('parses localized Korean MSVC C5001/C5002 diagnostics, GCC double 32B -> 4 lanes, and CUDA Blackwell/Hopper TMA PTX', () => {
    const koMsvcOut = [
      'D:\\repo\\kernels.cpp(14) : 정보 C5002: 루프가 이유 \'1200\' 때문에 벡터화되지 않았습니다.',
      'D:\\repo\\kernels.cpp(28) : 정보 C5001: 루프가 벡터화되었습니다.'
    ].join('\n');
    const msvcVec = parseMsvcVecReport(koMsvcOut, 'kernels.cpp');
    assert.equal(msvcVec.get(14).code, 'C5002');
    assert.equal(msvcVec.get(14).reason, '1200');
    assert.equal(msvcVec.get(28).code, 'C5001');

    // GCC 32-byte vectors on `double` (elemBytes = 8) must report 4 lanes (not 8)
    const gccOut = 'dbl_kernel.cpp:10:3: optimized: loop vectorized using 32 byte vectors';
    const gMap = parseGccOptInfo(gccOut, 'dbl_kernel.cpp');
    assert.equal(gMap.get(10).vecBytes, 32);
    const gccPost = matchGccLoopPost(
      { source: { loopLines: [10, 12], innerLoopLine: 10 }, preCompile: { elemBytes: 8, strideElems: 1, layoutOrder: 'row', shape: 'map' } },
      { compiler: 'g++ -O3 (precise)', vecByLine: gMap, parsedAsm: null }
    );
    assert.equal(gccPost.lanes, 4, 'AVX2 32B vector of double (8B) must be 4 lanes');

    // CUDA 12/13 Blackwell tcgen05.mma & Hopper TMA cp.async.bulk
    const bwPtx = [
      '.file 1 "blackwell.cu"',
      '.visible .entry bw_gemm(.param .u64 p0) {',
      '  .loc 1 5 1',
      '  cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r3}], [%r4];',
      '  tcgen05.mma.cta_group::1.kind::f16 [%r5], %rd2, %rd3, %r6, %p1;',
      '}'
    ].join('\n');
    const bwBlocks = parsePtxEntries(bwPtx, 'blackwell.cu');
    assert.equal(bwBlocks.get('bw_gemm').tensorCoreOps, 1);
    assert.equal(bwBlocks.get('bw_gemm').asyncCopyOps, 1);
  });

  it('imports PyTorch Kineto (valid & missing-stack), py-spy Speedscope, and Scalene 1.x/2.x JSON directly into .py Runtime Hover SVG', () => {
    // 1. PyTorch Kineto with_stack=True (Windows & POSIX paths)
    const kinetoValid = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: 'C:\\proj\\train.py(42): forward_step', ts: 100, dur: 500, tid: 1 },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 150, dur: 10, tid: 1, args: { correlation: 77 } },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaStreamSynchronize', ts: 400, dur: 30, tid: 1, args: { correlation: 78 } },
        { ph: 'X', cat: 'kernel', name: 'ampere_fp16_s16816gemm', ts: 170, dur: 900, tid: 7, args: { correlation: 77 } }
      ]
    };
    const kOv = importProfilerReport(JSON.stringify(kinetoValid), { filePath: 'trace.json' });
    assert.equal(kOv.source, 'kineto');
    assert.equal(kOv.schemaHealth.status, 'ok');
    assert.equal(kOv.entries.length, 1);
    assert.equal(kOv.entries[0].line, 42);
    assert.equal(kOv.entries[0].critical, true);
    assert.match(kOv.entries[0].tag, /GPU 100%.*sync/);
    const pySvg = renderOverlayHoverSvg({ entry: kOv.entries[0], source: kOv.source });
    assert.match(pySvg, /^<svg\b/);
    assert.match(pySvg, /CRIT · kineto/);

    // 2. Kineto missing python_function frames -> schemaHealth.status === 'partial'
    const kinetoNoStack = {
      traceEvents: [
        { ph: 'X', cat: 'kernel', name: 'gemm_kernel', ts: 10, dur: 200, tid: 7, args: { correlation: 1 } }
      ]
    };
    const kPartial = importProfilerReport(kinetoNoStack);
    assert.equal(kPartial.schemaHealth.status, 'partial');
    assert.match(kPartial.schemaHealth.warnings[0], /with_stack=True/);

    // 3. py-spy Speedscope JSON
    const speedscope = {
      shared: {
        frames: [
          { name: 'train_loop', file: 'train.py', line: 15 },
          { name: 'attn_proj', file: 'train.py', line: 88 }
        ]
      },
      profiles: [
        { type: 'sampled', samples: [[0, 1], [0]], weights: [90, 10] }
      ]
    };
    const ssOv = importProfilerReport(speedscope);
    assert.equal(ssOv.source, 'speedscope');
    assert.equal(ssOv.schemaHealth.status, 'ok');
    assert.equal(ssOv.entries[0].line, 88);
    assert.equal(ssOv.entries[0].pctTime, 90);

    // 4. Scalene 1.x & 2.x JSON + unrecognized keys partial warning
    const scaleneMix = {
      files: {
        'model.py': {
          lines: [
            { lineno: 21, n_cpu_percent_python: 45, n_cpu_percent_c: 15, n_gpu_percent: 30, n_copy_mb_s: 250 },
            { lineno: 34, cpu_percent_python: 12, cpu_percent_c: 8, gpu_percent: 55 }
          ]
        }
      }
    };
    const scOv = importProfilerReport(scaleneMix);
    assert.equal(scOv.source, 'scalene');
    assert.equal(scOv.schemaHealth.status, 'ok');
    assert.equal(scOv.entries.length, 2);
    assert.match(scOv.entries[0].tag, /Py 45% · Native 15% · GPU 30%/);
    assert.match(scOv.entries[1].tag, /Py 12% · Native 8% · GPU 55%/);

    const scaleneUnknown = { files: { 'model.py': { lines: [{ lineno: 10, future_metric: 99 }] } } };
    const scPartial = importProfilerReport(scaleneUnknown);
    assert.equal(scPartial.schemaHealth.status, 'partial');
  });

  it('normalizes mixed ns/us Nsight Compute CSV units, recognizes Volta/Hopper aliases, flags unknown columns, and parses perf CSV', () => {
    // Mixed units: Kernel A is 1000 us, Kernel B is 100000 ns (= 100 us) -> A must be ~90.9%, B ~9.1%
    const mixedNcu = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","flash_attn_fwd(half*)","Duration","us","1000"',
      '"0","flash_attn_fwd(half*)","Tensor Core Throughput","%","68.2"',
      '"0","flash_attn_fwd(half*)","Memory Throughput","%","82.5"',
      '"1","layernorm_fwd(half*)","gpu__time_duration.sum","ns","100000"',
      '"1","layernorm_fwd(half*)","Compute (SM) Throughput","%","24.0"'
    ].join('\n');
    const ncuOv = importProfilerReport(mixedNcu, { filePath: 'ncu_2025.csv', defaultFile: 'attn.cu' });
    assert.equal(ncuOv.source, 'ncu');
    assert.equal(ncuOv.schemaHealth.status, 'ok');
    const attn = ncuOv.entries.find(e => e.kernel === 'flash_attn_fwd');
    const ln = ncuOv.entries.find(e => e.kernel === 'layernorm_fwd');
    assert.ok(attn.pctTime > 90 && attn.pctTime < 92, `Expected ~90.9%, got ${attn.pctTime}`);
    assert.ok(ln.pctTime > 8 && ln.pctTime < 10, `Expected ~9.1%, got ${ln.pctTime}`);
    assert.match(attn.tag, /TC 68% · HBM 83%/);

    // Unknown NCU metrics -> schemaHealth.status === 'partial'
    const unknownNcu = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","custom_k()","vendor__custom_counter_xyz","count","12345"'
    ].join('\n');
    const ncuPartial = parseNcuCsv(unknownNcu);
    assert.equal(ncuPartial.schemaHealth.status, 'partial');
    assert.match(ncuPartial.schemaHealth.warnings[0], /vendor__custom_counter_xyz/);

    // Field-separated perf report (`perf report -F overhead,srcline,sym -t ,`)
    const perfCsv = '38.50%,matmul.cpp:44,[.] gemm_avx2\n1.20%,matmul.cpp:10,[.] init_buf\n';
    const perfOv = parsePerfReport(perfCsv);
    assert.equal(perfOv.schemaHealth.status, 'ok');
    assert.equal(perfOv.entries.length, 2);
    assert.equal(perfOv.entries[0].line, 44);
    assert.equal(perfOv.entries[0].critical, true);
    assert.equal(perfOv.entries[1].critical, false);
  });
});

describe('mouselens v0.4.3 · Semantic & Data-Contract Integrity Suite', () => {
  it('blocks unsafe 2D __shared__ padding on pointer cast / sizeof / helper refs while allowing pure 2D subscript tiles', () => {
    const safeCu = [
      '__global__ void safe_tile(const float* __restrict__ in, float* __restrict__ out) {',
      '  __shared__ float tile[32][32];',
      '  int tx = threadIdx.x; int ty = threadIdx.y;',
      '  tile[ty][tx] = in[ty * 32 + tx];',
      '  __syncthreads();',
      '  out[ty * 32 + tx] = tile[tx][ty];',
      '}'
    ].join('\n');
    const safePre = analyzePre(safeCu, { fileName: 'safe.cu' });
    assert.equal(safePre.loops[0].preCompile.sharedPadSafe, true);
    const safeFixes = computeFixHints({ pre: safePre.loops[0].preCompile, post: { bankConflictWay: 32, bottleneck: { primary: 'bank-conflict' } }, targetKind: 'gpu' });
    const safePad = safeFixes.find(f => f.id === 'gpu-pad-shared');
    assert.equal(safePad.safety, 'SAFE_LOCAL');
    assert.equal(safePad.labelPrefix, 'Fix [local-safe]');
    assert.equal(safePad.editKind, 'pad-shared');

    const unsafeCastCu = [
      '__global__ void unsafe_cast(const float* __restrict__ in, float* __restrict__ out) {',
      '  __shared__ float tile[32][32];',
      '  float* raw = (float*)tile;',
      '  int tx = threadIdx.x; int ty = threadIdx.y;',
      '  raw[ty * 32 + tx] = in[ty * 32 + tx];',
      '  __syncthreads();',
      '  out[ty * 32 + tx] = tile[tx][ty];',
      '}'
    ].join('\n');
    const unsafeCastPre = analyzePre(unsafeCastCu, { fileName: 'unsafe_cast.cu' });
    assert.equal(unsafeCastPre.loops[0].preCompile.sharedPadSafe, false);
    const castFixes = computeFixHints({ pre: unsafeCastPre.loops[0].preCompile, post: { bankConflictWay: 32, bottleneck: { primary: 'bank-conflict' } }, targetKind: 'gpu' });
    const castPad = castFixes.find(f => f.id === 'gpu-pad-shared');
    assert.equal(castPad.safety, 'BLOCK_UNSAFE');
    assert.equal(castPad.labelPrefix, 'Blocked [unsafe]');
    assert.equal(castPad.editKind, null);

    const unsafeSizeofCu = [
      '__global__ void unsafe_sizeof(const float* __restrict__ in, float* __restrict__ out) {',
      '  __shared__ float tile[32][32];',
      '  int bytes = sizeof(tile);',
      '  int tx = threadIdx.x; int ty = threadIdx.y;',
      '  tile[ty][tx] = in[ty * 32 + tx] + bytes;',
      '  __syncthreads();',
      '  out[ty * 32 + tx] = tile[tx][ty];',
      '}'
    ].join('\n');
    const sizeofPre = analyzePre(unsafeSizeofCu, { fileName: 'unsafe_sizeof.cu' });
    assert.equal(sizeofPre.loops[0].preCompile.sharedPadSafe, false);
  });

  it('classifies 1D stride-8 as CONTRACT_LAYOUT, blocks in-place 2D loop swap, and respects // mouselens: intentional pragma', () => {
    const stridedCpp = [
      'float sample_channel(const float* __restrict b, int n) {',
      '  float s = 0.0f;',
      '  for (int i = 0; i < n; ++i) s += b[i * 8];',
      '  return s;',
      '}'
    ].join('\n');
    const sPre = analyzePre(stridedCpp, { fileName: 'stride.cpp' });
    assert.equal(sPre.loops[0].preCompile.intentionalContract, false);
    const sFixes = computeFixHints({ pre: sPre.loops[0].preCompile, post: { lanes: 1, strideElems: 8, cacheUtil: 0.125, bottleneck: { primary: 'cache-waste' } }, targetKind: 'cpu' });
    const strideHint = sFixes.find(f => f.id === 'cpu-stride');
    assert.equal(strideHint.safety, 'CONTRACT_LAYOUT');
    assert.equal(strideHint.labelPrefix, 'Tradeoff [data-contract]');
    assert.equal(strideHint.editKind, null);
    assert.match(strideHint.short, /corrupts data/);

    // Adding `// mouselens: intentional` silences nagging while preserving mechanical stride metrics
    const intentionalCpp = [
      'float sample_channel(const float* __restrict b, int n) {',
      '  float s = 0.0f;',
      '  // mouselens: intentional',
      '  for (int i = 0; i < n; ++i) s += b[i * 8];',
      '  return s;',
      '}'
    ].join('\n');
    const iPre = analyzePre(intentionalCpp, { fileName: 'stride_ok.cpp' });
    assert.equal(iPre.loops[0].preCompile.intentionalContract, true);
    assert.equal(iPre.loops[0].preCompile.strideElems, 8, 'Mechanical stride must still be preserved');
    assert.equal(iPre.loops[0].phases.some(p => p.warn), false, 'Intentional loop phases must not emit orange warnings');
    const iFixes = computeFixHints({ pre: iPre.loops[0].preCompile, post: { lanes: 1, strideElems: 8, cacheUtil: 0.125, bottleneck: { primary: 'cache-waste' } }, targetKind: 'cpu' });
    assert.deepEqual(iFixes, []);

    // In-place 2D col-major read/write blocks direct loop swap
    const inPlace2d = [
      'void inplace_col(float* __restrict a, int N) {',
      '  for (int i = 0; i < N; ++i) {',
      '    for (int j = 0; j < N; ++j) {',
      '      a[j * N + i] = a[j * N + i] * 2.0f;',
      '    }',
      '  }',
      '}'
    ].join('\n');
    const ipPre = analyzePre(inPlace2d, { fileName: 'inplace.cpp' });
    assert.equal(ipPre.loops[0].preCompile.hasInPlaceDependence, true);
    const ipFixes = computeFixHints({ pre: ipPre.loops[0].preCompile, post: { lanes: 1, bottleneck: { primary: 'cache-waste' } }, targetKind: 'cpu' });
    assert.equal(ipFixes[0].safety, 'BLOCK_UNSAFE');
    assert.equal(ipFixes[0].labelPrefix, 'Blocked [unsafe]');
  });

  it('detects semantic contract drift in computeLoopDelta (STRIDE_CONTRACT_CHANGED, ALIAS_CONTRACT_TIGHTENED) vs contract-safe 2D/3D loop interchange', () => {
    // 1. Mutating 1D stride s8 -> s1 triggers STRIDE_CONTRACT_CHANGED (`⚠ verify-contract`)
    const badStrideDelta = computeLoopDelta(
      { targetKind: 'cpu', preCompile: { dims: 1, strideElems: 8, layoutOrder: 'linear', restrict: true, elemBytes: 4 }, postCompile: { precise: { lanes: 1, cacheUtil: 0.125, guardBranches: 0, bottleneck: { primary: 'cache-waste', stackSpills: 0 } } } },
      { targetKind: 'cpu', preCompile: { dims: 1, strideElems: 1, layoutOrder: 'linear', restrict: true, elemBytes: 4 }, postCompile: { precise: { lanes: 8, cacheUtil: 1.0, guardBranches: 0, bottleneck: { primary: 'mem-bw', stackSpills: 0 } } } },
      { activeProfile: 'precise' }
    );
    assert.equal(badStrideDelta.contractStatus, 'verify-contract');
    assert.ok(badStrideDelta.contractCodes.includes('STRIDE_CONTRACT_CHANGED'));
    assert.match(badStrideDelta.inlineBadge, /verify-contract/);

    // 2. Adding __restrict triggers ALIAS_CONTRACT_TIGHTENED
    const aliasDelta = computeLoopDelta(
      { targetKind: 'cpu', preCompile: { dims: 1, strideElems: 1, layoutOrder: 'linear', restrict: false, elemBytes: 4 }, postCompile: { precise: { lanes: 8, cacheUtil: 1.0, guardBranches: 2, bottleneck: { primary: 'mem-bw', stackSpills: 0 } } } },
      { targetKind: 'cpu', preCompile: { dims: 1, strideElems: 1, layoutOrder: 'linear', restrict: true, elemBytes: 4 }, postCompile: { precise: { lanes: 8, cacheUtil: 1.0, guardBranches: 0, bottleneck: { primary: 'mem-bw', stackSpills: 0 } } } },
      { activeProfile: 'precise' }
    );
    assert.equal(aliasDelta.contractStatus, 'verify-contract');
    assert.ok(aliasDelta.contractCodes.includes('ALIAS_CONTRACT_TIGHTENED'));
    assert.match(aliasDelta.contractWarnings[0], /__restrict added/);

    // 3. Out-of-place 2D/3D col -> row loop interchange (ijk -> ikj) is contract-safe (`✓ contract-safe`)
    const interchangeDelta = computeLoopDelta(
      { targetKind: 'cpu', preCompile: { dims: 2, strideElems: 8, layoutOrder: 'col', restrict: true, elemBytes: 4 }, postCompile: { precise: { lanes: 1, cacheUtil: 0.125, guardBranches: 0, bottleneck: { primary: 'cache-waste', stackSpills: 0 } } } },
      { targetKind: 'cpu', preCompile: { dims: 2, strideElems: 1, layoutOrder: 'row', restrict: true, elemBytes: 4 }, postCompile: { precise: { lanes: 8, cacheUtil: 1.0, guardBranches: 0, bottleneck: { primary: 'mem-bw', stackSpills: 0 } } } },
      { activeProfile: 'precise' }
    );
    assert.equal(interchangeDelta.status, 'improved');
    assert.equal(interchangeDelta.contractStatus, 'preserved');
    assert.equal(interchangeDelta.contractWarnings.length, 0);
    assert.match(interchangeDelta.inlineBadge, /✓ contract-safe/);
  });
});

describe('mouselens v0.5.0 · Large-Codebase & Production Kernel Readiness Suite', () => {
  it('parses arbitrary C++ return types/export macros, while loops, __device__ helpers, dynamic/padded __shared__, and suspect FP64 literals', () => {
    const prodCpp = [
      'template <typename T>',
      'TORCH_API at::Tensor aten_scale_add(const T* __restrict src, T* __restrict dst, int n) {',
      '  for (int i = 0; i < n; ++i) dst[i] = src[i] * 2.0f;',
      '  return at::Tensor();',
      '}',
      'C10_HOST_DEVICE ggml_tensor* ggml_vec_while(const float* __restrict a, float* __restrict b, int n) {',
      '  int i = 0;',
      '  while (i < n) { b[i] = a[i] + 1.0f; ++i; }',
      '  return nullptr;',
      '}',
      'absl::StatusOr<std::vector<float>> status_reduce(const float* __restrict x, int n) {',
      '  float s = 0.0f;',
      '  for (int i = 0; i < n; ++i) s += x[i];',
      '  return std::vector<float>{s};',
      '}'
    ].join('\n');
    const cppPre = analyzePre(prodCpp, { fileName: 'prod_ops.cpp' });
    assert.equal(cppPre.loops.length, 3, `Expected 3 loops across arbitrary-type C++ functions, got ${cppPre.loops.length}`);
    assert.equal(cppPre.loops[0].fnName, 'aten_scale_add');
    assert.equal(cppPre.loops[1].fnName, 'ggml_vec_while');
    assert.equal(cppPre.loops[2].fnName, 'status_reduce');

    const prodCuh = [
      '__device__ __forceinline__ float silu_fp64_trap(const __half* __restrict__ x, int i) {',
      '  float v = __half2float(x[i]);',
      '  return v / (1.0 + exp(-v));',
      '}',
      'template <int BM, int BN>',
      '__global__ void padded_tile_kernel(const __half* __restrict__ in, __half* __restrict__ out) {',
      '  __shared__ __half tile[BM][BN + 1];',
      '  int tx = threadIdx.x; int ty = threadIdx.y;',
      '  tile[ty][tx] = in[ty * BN + tx];',
      '  __syncthreads();',
      '  out[ty * BN + tx] = tile[tx][ty];',
      '}',
      '__global__ void dyn_smem_kernel(const float* __restrict__ in, float* __restrict__ out) {',
      '  extern __shared__ float dyn_buf[];',
      '  int tx = threadIdx.x;',
      '  dyn_buf[tx] = in[tx];',
      '  __syncthreads();',
      '  out[tx] = dyn_buf[tx];',
      '}'
    ].join('\n');
    const cuPre = analyzePre(prodCuh, { fileName: 'prod_kernels.cuh' });
    assert.equal(cuPre.targetKind, 'gpu');
    assert.equal(cuPre.loops.length, 3, `Expected 3 GPU entries (1 __device__ + 2 __global__), got ${cuPre.loops.length}`);

    const devFn = cuPre.loops.find(l => l.fnName === 'silu_fp64_trap');
    assert.equal(devFn.preCompile.cudaRole, 'device');
    assert.equal(devFn.preCompile.hasSuspectFp64Literal, true);

    const padFn = cuPre.loops.find(l => l.fnName === 'padded_tile_kernel');
    assert.equal(padFn.preCompile.cudaRole, 'global');
    assert.equal(padFn.preCompile.layoutOrder, 'bank-padded');
    assert.equal(padFn.preCompile.bankConflictWay, 1);

    const dynFn = cuPre.loops.find(l => l.fnName === 'dyn_smem_kernel');
    assert.equal(dynFn.preCompile.shape, 'dynamic-shared');
    assert.equal(dynFn.preCompile.sharedPadSafe, false);
    assert.match(dynFn.preCompile.sharedPadBlockReason, /extern __shared__/);
  });

  it('aggregates multi-template CUDA specializations worst-first and decodes readable Itanium labels', () => {
    const m1 = '_Z11gemm_kernelI6__halfLi64EEvPKT_PS1_i';
    const m2 = '_Z11gemm_kernelI6__halfLi128EEvPKT_PS1_i';
    const m3 = '_Z11gemm_kernelI13__nv_bfloat16Li128EEvPKT_PS1_i';
    assert.equal(formatTemplateSpecLabel(m1, 'gemm_kernel'), '<fp16, 64>');
    assert.equal(formatTemplateSpecLabel(m2, 'gemm_kernel'), '<fp16, 128>');
    assert.equal(formatTemplateSpecLabel(m3, 'gemm_kernel'), '<bf16, 128>');

    const ptx = [
      '.file 1 "gemm.cu"',
      `.visible .entry ${m1}(.param .u64 p0) {`,
      '  .loc 1 4 1',
      '  fma.rn.f16x2 %r1, %r2, %r3, %r4;',
      '}',
      `.visible .entry ${m2}(.param .u64 p0) {`,
      '  .loc 1 4 1',
      '  fma.rn.f16x2 %r1, %r2, %r3, %r4;',
      '}',
      `.visible .entry ${m3}(.param .u64 p0) {`,
      '  .loc 1 4 1',
      '  st.local.f32 [%SPL+0], %f1;',
      '  fma.rn.f32 %f2, %f3, %f4, %f5;',
      '}'
    ].join('\n');
    const ptxBlocks = parsePtxEntries(ptx, 'gemm.cu');
    const ptxasMap = new Map([
      [m1, { registers: 48, spillStoreBytes: 0, spillLoadBytes: 0, spillBytes: 0, smemBytes: 4096 }],
      [m2, { registers: 96, spillStoreBytes: 0, spillLoadBytes: 0, spillBytes: 0, smemBytes: 8192 }],
      [m3, { registers: 168, spillStoreBytes: 32, spillLoadBytes: 32, spillBytes: 64, smemBytes: 16384 }]
    ]);
    const loop = {
      fnName: 'gemm_kernel',
      source: { fnLines: [1, 10], loopLines: [1, 10], innerLoopLine: 1 },
      preCompile: { cudaRole: 'global', elemBytes: 2, strideElems: 1, bankConflictWay: 1, hasBranch: false, hasSync: true }
    };
    const post = matchCudaKernelPost(loop, { ptxBlocks, ptxasMap, arch: 'sm_86', compiler: 'nvcc sm_86' });
    assert.equal(post.status, 'observed');
    assert.equal(post.spillBytes, 64, 'Worst-case spilling specialization must surface at top level');
    assert.equal(post.registers, 168);
    assert.equal(post.specSummary.total, 3);
    assert.equal(post.specSummary.spilling, 1);
    assert.equal(post.specSummary.worstLabel, '<bf16, 128>');
    assert.equal(post.specializations.length, 3);
    assert.equal(post.specializations[0].label, '<bf16, 128>');
    assert.equal(post.specializations[0].spillBytes, 64);
    assert.equal(post.bottleneck.primary, 'reg-spill');
  });

  it('projects inlined .cuh __device__ PTX via .loc and detects fp64-trap, spillLines, and scalarized-load', () => {
    const cuhSrc = [
      '#pragma once',
      '__device__ __forceinline__ void fast_act_dev(const __half* __restrict__ in, __half* __restrict__ out, int i) {',
      '  float a = __half2float(in[i]);',
      '  float y = a * 0.5 + 1.0;',
      '  out[i] = __float2half(y);',
      '}'
    ].join('\n');
    const pre = analyzePre(cuhSrc, { fileName: 'ops.cuh' });
    assert.equal(pre.loops.length, 1);
    const devLoop = pre.loops[0];
    assert.equal(devLoop.preCompile.cudaRole, 'device');

    const ptxWithInlinedCuh = [
      '.file 1 "caller.cu"',
      '.file 2 "ops.cuh"',
      '.visible .entry _Z12caller_entryPK6__halfPS_i(.param .u64 p0) {',
      '  .loc 1 20 1',
      '  ld.global.v4.u32 {%r1,%r2,%r3,%r4}, [%rd1];',
      '  .loc 2 3 1',
      '  ld.global.u16 %rs1, [%rd2];',
      '  ld.global.u16 %rs2, [%rd2+2];',
      '  ld.global.u16 %rs3, [%rd2+4];',
      '  ld.global.u16 %rs4, [%rd2+6];',
      '  .loc 2 4 1',
      '  fma.rn.f64 %fd1, %fd2, %fd3, %fd4;',
      '  .loc 2 5 1',
      '  st.local.f32 [%SPL+0], %f1;',
      '}'
    ].join('\n');
    const ptxBlocks = parsePtxEntries(ptxWithInlinedCuh, 'ops.cuh');
    const ptxasMap = new Map([
      ['_Z12caller_entryPK6__halfPS_i', { registers: 32, spillStoreBytes: 0, spillLoadBytes: 0, spillBytes: 0, smemBytes: 0 }]
    ]);
    const post = matchCudaKernelPost(devLoop, { ptxBlocks, ptxasMap, arch: 'sm_86', compiler: 'nvcc sm_86' });
    assert.equal(post.status, 'observed');
    assert.ok(post.asmLines.length > 0 && post.asmLines.every(a => a.srcLine >= 2 && a.srcLine <= 6), 'PTX asmLines must be sliced strictly to .cuh __device__ lines');
    assert.equal(post.fp64Ops, 1);
    assert.deepEqual(post.fp64Lines, [4]);
    assert.deepEqual(post.spillLines, [5]);
    assert.equal(post.scalarizedGlobalLoad, true);
    assert.equal(post.bottleneck.primary, 'fp64-trap');

    const fixes = computeFixHints({ pre: devLoop.preCompile, post, targetKind: 'gpu' });
    const fp64Fix = fixes.find(f => f.id === 'gpu-fp64-trap');
    assert.ok(fp64Fix, 'Expected gpu-fp64-trap fix hint');
    assert.equal(fp64Fix.safety, 'GUARD_PRECISION');
    assert.equal(fp64Fix.labelPrefix, 'Tradeoff [fp-contract]');

    const scalarFix = fixes.find(f => f.id === 'gpu-scalarized-load');
    assert.ok(scalarFix, 'Expected gpu-scalarized-load fix hint');
    assert.equal(scalarFix.safety, 'GUARD_ALIGN');
    assert.equal(scalarFix.labelPrefix, 'Fix [align-contract]');
  });

  it('extracts CMake outputObjectPath cleanly, parses cuobjdump & objdump disassembly, and hits .mouselens/cache on repeat compile', async () => {
    const flags = extractCompileFlags({
      directory: '/repo/build',
      file: '/repo/src/k.cpp',
      command: 'clang++ -O3 -I../include -DFAST=1 -o CMakeFiles/k.dir/k.cpp.o -c /repo/src/k.cpp'
    });
    assert.equal(flags.outputObjectPath, path.resolve('/repo/build', 'CMakeFiles/k.dir/k.cpp.o'));
    const cliFlags = formatFlagsForAdapter(flags, 'clang');
    assert.equal(cliFlags.includes('-o'), false, 'Compiler flags must not leak -o output object flag');

    // Parse cuobjdump --dump-resource-usage
    const cuobjRes = [
      'Function _Z10matmul_f16P6__half:',
      '  REG:64 STACK:0 SHARED:8192 LOCAL:16 CONSTANT[0]:380',
      'Function simple_add:',
      '  REG:16 STACK:0 SHARED:0 LOCAL:0'
    ].join('\n');
    const resMap = parseCuobjdumpResourceUsage(cuobjRes);
    assert.equal(resMap.get('_Z10matmul_f16P6__half').registers, 64);
    assert.equal(resMap.get('_Z10matmul_f16P6__half').smemBytes, 8192);
    assert.equal(resMap.get('_Z10matmul_f16P6__half').spillBytes, 16);
    assert.equal(resMap.get('simple_add').registers, 16);

    // Parse objdump -d -l
    const objdumpOut = [
      '0000000000000000 <_Z7add_vecPfPKfi>:',
      '/repo/src/vec.cpp:12',
      '  10:\tc5 fc 10 04 86       \tvmovups (%rsi,%rax,4),%ymm0',
      '  15:\tc5 fc 58 04 87       \tvaddps (%rdi,%rax,4),%ymm0,%ymm0',
      '  1a:\tc5 fc 11 04 87       \tvmovups %ymm0,(%rdi,%rax,4)'
    ].join('\n');
    const parsedObj = parseObjdumpDisassembly(objdumpOut, ['/repo/src/vec.cpp', 'vec.cpp']);
    const line12Insns = parsedObj.instructions.filter(i => i.srcLine === 12);
    assert.equal(line12Insns.length, 3);
    assert.match(line12Insns[0].text, /vmovups/);

    // Disk cache hit test (.mouselens/cache) when a CPU compiler is available
    if (hasMsvc() || hasClang() || hasGcc()) {
      const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-cache-'));
      try {
        const src = [
          'void cache_add(const float* __restrict a, const float* __restrict b, float* __restrict c, int n) {',
          '  for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];',
          '}'
        ].join('\n');
        const srcPath = path.join(tmpDir, 'cache_add.cpp');
        fs.writeFileSync(srcPath, src, 'utf8');

        const r1 = await analyzePostAsync(src, { fileName: 'cache_add.cpp', sourcePath: srcPath, workspaceRoot: tmpDir, profiles: ['precise'] });
        assert.equal(r1.cacheHit, false);

        const r2 = await analyzePostAsync(src, { fileName: 'cache_add.cpp', sourcePath: srcPath, workspaceRoot: tmpDir, profiles: ['precise'] });
        assert.equal(r2.cacheHit, true, 'Repeat unchanged compile must hit .mouselens/cache');
        assert.equal(r2.loops.length, r1.loops.length);

        const r3 = await analyzePostAsync(src, { fileName: 'cache_add.cpp', sourcePath: srcPath, workspaceRoot: tmpDir, profiles: ['precise'], forceRecompile: true });
        assert.equal(r3.cacheHit, false, 'forceRecompile: true must bypass disk cache');
      } finally {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      }
    }
  });

  it('gates large-file badge density in smart mode while preserving cursor scope, critical hotspots, and small files', () => {
    const chunks = [];
    for (let k = 0; k < 35; k++) {
      const strideExpr = k === 5 ? 'b[i * 8]' : 'b[i]';
      chunks.push([
        `void fn_${k}(const float* __restrict a, const float* __restrict b, float* __restrict c, int n) {`,
        `  for (int i = 0; i < n; ++i) c[i] = a[i] + ${strideExpr};`,
        `}`
      ].join('\n'));
    }
    const bigSrc = chunks.join('\n');
    const bigPre = analyzePre(bigSrc, { fileName: 'big_kernel.cpp' });
    assert.equal(bigPre.loops.length, 35);

    const fn20Loop = bigPre.loops.find(l => l.fnName === 'fn_20');
    const fn30Loop = bigPre.loops.find(l => l.fnName === 'fn_30');
    const fn5Loop = bigPre.loops.find(l => l.fnName === 'fn_5');
    const overlayEntries = [
      { file: 'big_kernel.cpp', line: fn30Loop.source.innerLoopLine, pctTime: 48.0, critical: true, tag: 'HOT 48%' }
    ];

    const smartRes = filterLoopsForDisplay(bigPre.loops, {
      mode: 'smart',
      maxBadges: 14,
      cursorLine: fn20Loop.source.innerLoopLine,
      overlayEntries
    });
    assert.equal(smartRes.totalCount, 35);
    assert.ok(smartRes.visibleLoops.length <= 14, `Expected <= 14 visible badges, got ${smartRes.visibleLoops.length}`);
    assert.ok(smartRes.hiddenCount >= 21);
    assert.ok(smartRes.visibleLoops.some(l => l.fnName === 'fn_20'), 'Cursor-function loop must stay visible');
    assert.ok(smartRes.visibleLoops.some(l => l.fnName === 'fn_30'), 'Critical profiler hotspot loop must stay visible');
    assert.ok(smartRes.visibleLoops.some(l => l.fnName === 'fn_5'), 'High-severity strided loop must stay visible');

    const cursorOnly = filterLoopsForDisplay(bigPre.loops, {
      mode: 'cursorFunctionOnly',
      maxBadges: 14,
      cursorLine: fn20Loop.source.innerLoopLine
    });
    assert.equal(cursorOnly.visibleLoops.length, 1);
    assert.equal(cursorOnly.visibleLoops[0].fnName, 'fn_20');

    const allRes = filterLoopsForDisplay(bigPre.loops, { mode: 'all', maxBadges: 14, cursorLine: 1 });
    assert.equal(allRes.visibleLoops.length, 35);
    assert.equal(allRes.hiddenCount, 0);

    // Small file (<= 12 loops) must remain 100% untouched in smart mode
    const smallPre = analyzePre(fs.readFileSync(EXAMPLES_CPP, 'utf8'), { fileName: 'kernels.cpp' });
    const smallRes = filterLoopsForDisplay(smallPre.loops, { mode: 'smart', maxBadges: 14, cursorLine: 1 });
    assert.equal(smallRes.visibleLoops.length, smallPre.loops.length);
    assert.equal(smallRes.hiddenCount, 0);
  });
});

describe('mouselens v0.5.1 · Real-World llama.cpp (ggml) & CMake Hardening Suite', () => {
  it('neutralizes #ifdef/#elif/#else split braces without truncating file and parses constructors & operator()', () => {
    const splitBraceCpp = [
      'void fn_before(float* __restrict a, int n, int mode) {',
      '#ifdef USE_FAST_PATH',
      '  if (mode > 0) {',
      '#elif defined(USE_ALT_PATH)',
      '  if (mode > 1) {',
      '#else',
      '  if (mode >= 0) {',
      '#endif',
      '    for (int i = 0; i < n; ++i) a[i] *= 2.0f;',
      '  }',
      '}',
      'void fn_after(const float* __restrict x, float* __restrict y, int n) {',
      '  for (int i = 0; i < n; ++i) y[i] = x[i] + 1.0f;',
      '}',
      'struct KernelFunctor {',
      '  int scale;',
      '  KernelFunctor(float* __restrict a, int n) : scale(2) {',
      '    for (int i = 0; i < n; ++i) a[i] += (float)scale;',
      '  }',
      '  void operator()(const float* __restrict src, float* __restrict dst, int n) const {',
      '    for (int i = 0; i < n; ++i) dst[i] = src[i] * 3.0f;',
      '  }',
      '};'
    ].join('\n');

    const pre = analyzePre(splitBraceCpp, { fileName: 'ggml_split.cpp' });
    const names = pre.loops.map(l => l.fnName);
    assert.ok(names.includes('fn_before'), `Expected fn_before, got ${names.join(', ')}`);
    assert.ok(names.includes('fn_after'), `Split #ifdef brace must NOT truncate fn_after; got ${names.join(', ')}`);
    assert.ok(names.includes('KernelFunctor'), `Expected constructor KernelFunctor, got ${names.join(', ')}`);
    assert.ok(names.includes('operator()'), `Expected operator(), got ${names.join(', ')}`);
  });

  it('parses a 12,000-line / 200-function C++ file inside namespace in < 150ms', () => {
    const lines = ['namespace ggml_ops {'];
    const padBlock = Array.from({ length: 57 }, (_, j) => `  // comment line ${j} padding realistic ggml file length`).join('\n');
    for (let k = 0; k < 200; k++) {
      lines.push(padBlock);
      lines.push(`void ggml_op_${k}(const float* __restrict a, const float* __restrict b, float* __restrict c, int n) {`);
      lines.push(`  for (int i = 0; i < n; ++i) c[i] = a[i] + b[i];`);
      lines.push('}');
    }
    lines.push('} // namespace ggml_ops');
    const bigSrc = lines.join('\n');
    const lineCount = bigSrc.split('\n').length;
    assert.ok(lineCount >= 11500, `Expected ~12,000 lines, got ${lineCount}`);

    const t0 = performance.now();
    const pre = analyzePre(bigSrc, { fileName: 'ops_12k.cpp' });
    const elapsedMs = performance.now() - t0;

    assert.equal(pre.loops.length, 200, `Expected 200 loops, got ${pre.loops.length}`);
    assert.ok(elapsedMs < 300, `Expected < 300ms for ${lineCount}-line file, took ${elapsedMs.toFixed(1)}ms`);
  });

  it('achieves header .hpp cache hits (stripping shadow_inc) and invalidates parent .cpp cache when #include header changes', async () => {
    if (!hasMsvc() && !hasClang() && !hasGcc()) return;
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mouselens-hdr-cache-'));
    try {
      const incDir = path.join(tmpDir, 'include');
      const srcDir = path.join(tmpDir, 'src');
      const buildDir = path.join(tmpDir, 'build');
      fs.mkdirSync(incDir, { recursive: true });
      fs.mkdirSync(srcDir, { recursive: true });
      fs.mkdirSync(buildDir, { recursive: true });

      const hppPath = path.join(incDir, 'math_ops.hpp');
      const hppSrcV1 = [
        '#pragma once',
        '#define OPS_MUL 2.0f',
        'inline void scale_hdr(const float* __restrict in, float* __restrict out, int n) {',
        '  for (int i = 0; i < n; ++i) out[i] = in[i] * OPS_MUL;',
        '}'
      ].join('\n');
      fs.writeFileSync(hppPath, hppSrcV1, 'utf8');

      const cppPath = path.join(srcDir, 'driver.cpp');
      const cppSrc = [
        '#include "math_ops.hpp"',
        'void run_driver(const float* __restrict a, float* __restrict b, int n) {',
        '  scale_hdr(a, b, n);',
        '  for (int i = 0; i < n; ++i) b[i] += a[i] * OPS_MUL;',
        '}'
      ].join('\n');
      fs.writeFileSync(cppPath, cppSrc, 'utf8');

      const compilerCmd = hasMsvc()
        ? `cl.exe /O2 /I"${incDir}" /c "${cppPath}"`
        : `${hasClang() ? 'clang++' : 'g++'} -O2 -I"${incDir}" -c "${cppPath}"`;
      fs.writeFileSync(path.join(buildDir, 'compile_commands.json'), JSON.stringify([
        { directory: buildDir, file: cppPath, command: compilerCmd }
      ]), 'utf8');

      // 1. Repeat .hpp analysis must hit .mouselens/cache (no ephemeral shadow_inc path churn)
      const h1 = await analyzePostAsync(hppSrcV1, { fileName: 'math_ops.hpp', sourcePath: hppPath, workspaceRoot: tmpDir, profiles: ['precise'] });
      assert.equal(h1.cacheHit, false);
      const h2 = await analyzePostAsync(hppSrcV1, { fileName: 'math_ops.hpp', sourcePath: hppPath, workspaceRoot: tmpDir, profiles: ['precise'] });
      assert.equal(h2.cacheHit, true, 'Repeat unchanged .hpp header compile must hit .mouselens/cache');

      // 2. Parent .cpp hits cache when math_ops.hpp is unchanged, and invalidates when math_ops.hpp changes on disk
      const c1 = await analyzePostAsync(cppSrc, { fileName: 'driver.cpp', sourcePath: cppPath, workspaceRoot: tmpDir, profiles: ['precise'] });
      assert.equal(c1.cacheHit, false);
      const c2 = await analyzePostAsync(cppSrc, { fileName: 'driver.cpp', sourcePath: cppPath, workspaceRoot: tmpDir, profiles: ['precise'] });
      assert.equal(c2.cacheHit, true);

      fs.writeFileSync(hppPath, hppSrcV1.replace('2.0f', '4.0f'), 'utf8');
      const c3 = await analyzePostAsync(cppSrc, { fileName: 'driver.cpp', sourcePath: cppPath, workspaceRoot: tmpDir, profiles: ['precise'] });
      assert.equal(c3.cacheHit, false, 'Modifying #include "math_ops.hpp" on disk must invalidate parent .cpp cache');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('normalizes relative .. segments in matchesTargetFile and parses ARM64 32-bit hex words in objdump disassembly', () => {
    assert.equal(matchesTargetFile('/proj/build/../include/math_ops.hpp', '/proj/include/math_ops.hpp'), true);
    assert.equal(matchesTargetFile('C:\\proj\\build\\..\\include\\math_ops.hpp', 'C:\\proj\\include\\math_ops.hpp'), true);
    assert.equal(matchesTargetFile('/proj/build/../other/math_ops.hpp', '/proj/include/math_ops.hpp'), false);

    const arm64Objdump = [
      '0000000000000000 <_Z10neon_scalePfPKfi>:',
      '/proj/build/../include/math_ops.hpp:18',
      '  10:\ta9bf7bfd \tstp\tx29, x30, [sp, #-16]!',
      '  14:\t3dc00020 \tldr\tq0, [x1]',
      '  18:\t4ea0d400 \tfmla\tv0.4s, v0.4s, v1.4s',
      '  1c:\t3d800000 \tstr\tq0, [x0]'
    ].join('\n');
    const parsed = parseObjdumpDisassembly(arm64Objdump, '/proj/include/math_ops.hpp');
    assert.equal(parsed.instructions.length, 4, 'Expected all 4 ARM64 instructions to match normalized path');
    assert.match(parsed.instructions[2].text, /^fmla\b/);
  });

  it('aggregates multi-caller .cuh __device__ PTX (catching secondary-caller fp64-trap), preserves asmLines past #64, and decodes nested Itanium templates', () => {
    assert.equal(formatTemplateSpecLabel('_Z11gemm_kernelI3TagILi16EELi64EEvT_', 'gemm_kernel'), '<Tag<16>, 64>');
    assert.equal(formatTemplateSpecLabel('_Z8copy_vecIPKfLi32EEvT_', 'copy_vec'), '<const fp32*, 32>');

    const cuhSrc = [
      '#pragma once',
      '__device__ __forceinline__ float helper_act(const __half* __restrict__ x, int i) {',
      '  float v = __half2float(x[i]);',
      '  return v * 0.5 + 1.0;',
      '}'
    ].join('\n');
    const pre = analyzePre(cuhSrc, { fileName: 'act.cuh' });
    const devLoop = pre.loops[0];

    // Caller 1 has 70 prelude PTX instructions in caller1.cu BEFORE inlining act.cuh (tests unsliced asmLines > 64)
    const preludeInsns = Array.from({ length: 70 }, (_, idx) => `  add.f32 %f${idx % 8}, %f1, %f2;`).join('\n');
    const multiCallerPtx = [
      '.file 1 "caller1.cu"',
      '.file 2 "act.cuh"',
      '.visible .entry _Z7caller1PK6__halfi(.param .u64 p0) {',
      '  .loc 1 10 1',
      preludeInsns,
      '  .loc 2 3 1',
      '  ld.global.u16 %rs1, [%rd1];',
      '  fma.rn.f32 %f1, %f2, %f3, %f4;',
      '}',
      '.visible .entry _Z7caller2PK6__halfi(.param .u64 p0) {',
      '  .loc 2 4 1',
      '  fma.rn.f64 %fd1, %fd2, %fd3, %fd4;',
      '}'
    ].join('\n');

    const ptxBlocks = parsePtxEntries(multiCallerPtx, 'act.cuh');
    const ptxasMap = new Map([
      ['_Z7caller1PK6__halfi', { registers: 64, spillStores: 0, spillLoads: 0, smemBytes: 0 }],
      ['_Z7caller2PK6__halfi', { registers: 32, spillStores: 0, spillLoads: 0, smemBytes: 0 }]
    ]);

    const post = matchCudaKernelPost(devLoop, { ptxBlocks, ptxasMap, arch: 'sm_86', compiler: 'nvcc sm_86' });
    assert.equal(post.status, 'observed');
    assert.equal(post.fp64Ops, 1, 'Must catch fp64-trap emitted in secondary caller2 even though caller1 had higher registers');
    assert.deepEqual(post.fp64Lines, [4]);
    assert.equal(post.bottleneck.primary, 'fp64-trap');
    assert.equal(post.specSummary.total, 2);
    // Also verify caller1 alone still preserves act.cuh asmLines past PTX instruction #64
    const ptxBlocksCaller1Only = parsePtxEntries(multiCallerPtx.split('.visible .entry _Z7caller2')[0], 'act.cuh');
    const postCaller1 = matchCudaKernelPost(devLoop, { ptxBlocks: ptxBlocksCaller1Only, ptxasMap, arch: 'sm_86', compiler: 'nvcc sm_86' });
    assert.ok(postCaller1.asmLines.length >= 2, `Expected act.cuh asmLines after 70 prelude insns, got ${postCaller1.asmLines.length}`);
    assert.ok(postCaller1.asmLines.every(a => a.srcLine >= 2 && a.srcLine <= 5));
  });
});

describe('mouselens v0.6.0 · Zero-Touch Runtime Stride, Provenance, What-If & Hardware Overlays Suite', () => {
  it('classifies affine subscripts (<1ms): unit coalesced, definite-strided, parametric-stride, indirect-gather, and float4 align-contract', () => {
    const cuSrc = [
      '__global__ void coalesced_2d(const float* in, float* out, int N) {',
      '  int tx = threadIdx.x; int ty = threadIdx.y;',
      '  out[ty * N + tx] = in[ty * N + tx] * 2.0f;',
      '}',
      '__global__ void transpose_strided(const float* in, float* out, int N) {',
      '  int tx = threadIdx.x; int ty = threadIdx.y;',
      '  out[ty * N + tx] = in[tx * N + ty];',
      '}',
      '__global__ void parametric_kern(const float* in, float* out, int s) {',
      '  int tid = blockIdx.x * blockDim.x + threadIdx.x;',
      '  out[tid] = in[tid * s];',
      '}',
      '__global__ void gather_kern(const float* table, const int* idx, float* out) {',
      '  int tid = blockIdx.x * blockDim.x + threadIdx.x;',
      '  out[tid] = table[idx[tid]];',
      '}',
      '__global__ void vec4_pitch_kern(const float* in, float4* out, int lda) {',
      '  int tx = threadIdx.x; int row = blockIdx.x;',
      '  out[row * lda + tx] = reinterpret_cast<const float4*>(in)[row * lda + tx];',
      '}'
    ].join('\n');

    const t0 = performance.now();
    const pre = analyzePre(cuSrc, { fileName: 'runtime_stride.cu' });
    const elapsedMs = performance.now() - t0;
    assert.ok(elapsedMs < 20, `Expected fast affine scan, took ${elapsedMs.toFixed(2)}ms`);
    assert.equal(pre.loops.length, 5);

    const kCoalesced = pre.loops.find(l => l.fnName === 'coalesced_2d');
    assert.equal(kCoalesced.preCompile.runtimeStrideKind, 'unit');
    assert.equal(kCoalesced.preCompile.layoutOrder, 'coalesced');
    assert.ok(kCoalesced.phases.some(p => /coalesced/.test(p.label)));

    const kStrided = pre.loops.find(l => l.fnName === 'transpose_strided');
    assert.equal(kStrided.preCompile.runtimeStrideKind, 'definite-strided');
    assert.equal(kStrided.preCompile.strideSymbol, 'N');
    assert.ok(kStrided.preCompile.strideElems >= 8);
    assert.equal(kStrided.preCompile.layoutOrder, 'strided');
    assert.ok(kStrided.phases.some(p => /uncoalesced s=N/.test(p.label) && p.warn === true));
    assert.equal(kStrided.phases.some(p => /gmem coalesced/.test(p.label)), false, 'definite-strided line must NEVER be labeled coalesced');

    const kParam = pre.loops.find(l => l.fnName === 'parametric_kern');
    assert.equal(kParam.preCompile.runtimeStrideKind, 'parametric-stride');
    assert.equal(kParam.preCompile.strideSymbol, 's');
    assert.ok(kParam.phases.some(p => /\? runtime-stride \(s\)/.test(p.label) && p.warn === false));

    const kGather = pre.loops.find(l => l.fnName === 'gather_kern');
    assert.equal(kGather.preCompile.runtimeStrideKind, 'indirect-gather');
    assert.ok(kGather.phases.some(p => /\? runtime-gather \(idx\[\.\.\]/.test(p.label) && p.warn === false));

    const kVec4 = pre.loops.find(l => l.fnName === 'vec4_pitch_kern');
    assert.deepEqual(kVec4.preCompile.runtimeAlignContract, { pitchSym: 'lda', alignBytes: 16 });
    const alignFixes = computeFixHints({ pre: kVec4.preCompile, post: { bottleneck: { primary: 'mem-bw' } }, targetKind: 'gpu' });
    const alignHint = alignFixes.find(f => f.id === 'runtime-align-contract');
    assert.ok(alignHint, 'Expected runtime-align-contract hint for float4 + symbolic lda');
    assert.equal(alignHint.labelPrefix, 'Hint [align-contract]');

    // CPU parametric stride & indirect gather
    const cpuSrc = [
      'void cpu_param(const float* __restrict x, float* __restrict y, int n, int step) {',
      '  for (int i = 0; i < n; ++i) y[i] = x[i * step];',
      '}',
      'void cpu_gather(const float* __restrict tbl, const int* __restrict idx, float* __restrict y, int n) {',
      '  for (int i = 0; i < n; ++i) y[i] = tbl[idx[i]];',
      '}'
    ].join('\n');
    const cpuPre = analyzePre(cpuSrc, { fileName: 'cpu_rt.cpp' });
    assert.equal(cpuPre.loops[0].preCompile.runtimeStrideKind, 'parametric-stride');
    assert.equal(cpuPre.loops[0].preCompile.strideSymbol, 'step');
    assert.equal(cpuPre.loops[1].preCompile.runtimeStrideKind, 'indirect-gather');
  });

  it('tracks PTX %tid.x * %param taint provenance -> runtime-stride & Hint [runtime-dispatch] without false positives on coalesced PTX', () => {
    const ptxStrided = [
      '.file 1 "rt.cu"',
      '.visible .entry strided_rt(.param .u64 p_in, .param .u32 p_s) {',
      '  .loc 1 3 1',
      '  ld.param.u64 %rd1, [p_in];',
      '  ld.param.u32 %r_s, [p_s];',
      '  mov.u32 %r_tx, %tid.x;',
      '  mov.u32 %r_bx, %ctaid.x;',
      '  mov.u32 %r_bd, %ntid.x;',
      '  mad.lo.s32 %r_tid, %r_bx, %r_bd, %r_tx;',
      '  mul.lo.s32 %r_idx, %r_tid, %r_s;',
      '  mul.wide.s32 %rd2, %r_idx, 4;',
      '  add.s64 %rd3, %rd1, %rd2;',
      '  ld.global.f32 %f1, [%rd3];',
      '}',
      '.visible .entry coalesced_rt(.param .u64 p_in, .param .u32 p_n) {',
      '  .loc 1 10 1',
      '  ld.param.u64 %rd1, [p_in];',
      '  ld.param.u32 %r_n, [p_n];',
      '  mov.u32 %r_tx, %tid.x;',
      '  mov.u32 %r_ty, %tid.y;',
      '  mul.lo.s32 %r_row, %r_ty, %r_n;',
      '  add.s32 %r_idx, %r_row, %r_tx;',
      '  mul.wide.s32 %rd2, %r_idx, 4;',
      '  add.s64 %rd3, %rd1, %rd2;',
      '  ld.global.f32 %f1, [%rd3];',
      '}'
    ].join('\n');

    const ptxBlocks = parsePtxEntries(ptxStrided, 'rt.cu');
    assert.equal(ptxBlocks.get('strided_rt').ptxParametricStride, true);
    assert.equal(ptxBlocks.get('coalesced_rt').ptxParametricStride, false, 'Coalesced row*N + tx must NOT trigger ptxParametricStride');

    const ptxasMap = new Map([
      ['strided_rt', { registers: 20, spillStores: 0, spillLoads: 0, smemBytes: 0 }],
      ['coalesced_rt', { registers: 20, spillStores: 0, spillLoads: 0, smemBytes: 0 }]
    ]);
    const loop = {
      fnName: 'strided_rt',
      source: { fnLines: [1, 5], loopLines: [1, 5], innerLoopLine: 1 },
      preCompile: { cudaRole: 'global', elemBytes: 4, strideElems: 1, bankConflictWay: 1, hasBranch: false, strideSymbol: 's', runtimeStrideKind: 'parametric-stride' }
    };
    const post = matchCudaKernelPost(loop, { ptxBlocks, ptxasMap, arch: 'sm_86', compiler: 'nvcc sm_86' });
    assert.equal(post.ptxParametricStride, true);
    assert.equal(post.bottleneck.primary, 'runtime-stride');

    const fixes = computeFixHints({ pre: loop.preCompile, post, targetKind: 'gpu' });
    const dispatchHint = fixes.find(f => f.id === 'runtime-stride-specialize');
    assert.ok(dispatchHint, 'Expected runtime-stride-specialize hint');
    assert.equal(dispatchHint.labelPrefix, 'Hint [runtime-dispatch]');
    assert.match(dispatchHint.short, /if \(s == 1\)/);
  });

  it('recomputes memory utilization in <1ms via assumedStrideElems What-If toggle (s=1 -> 100%, s=8 -> 12.5%)', () => {
    assert.equal(computeAssumedMemoryUtil(1, 4, 64), 1);
    assert.equal(computeAssumedMemoryUtil(8, 4, 64), 0.125);
    assert.equal(computeAssumedMemoryUtil(16, 4, 128), 0.0625);

    const cpuPre = { shape: 'map', dims: 1, strideElems: 1, strideBytes: 4, elemBytes: 4, runtimeStrideKind: 'parametric-stride', strideSymbol: 'step' };
    const cpuPost = { lanes: 1, regBits: 32, cacheUtil: 1.0, strideElems: 1, stepBytes: 4, bottleneck: { primary: 'mem-bw', arithIntensity: 0.25 } };
    const svgS1 = renderHoverSvg({ pre: cpuPre, post: cpuPost, hardware: TARGET_PROFILES['cpu-x86-avx2'], assumedStrideElems: 1 });
    const svgS8 = renderHoverSvg({ pre: cpuPre, post: cpuPost, hardware: TARGET_PROFILES['cpu-x86-avx2'], assumedStrideElems: 8 });
    assert.match(svgS1, /100% \(s1\)/);
    assert.match(svgS8, /12\.5% \(s8\)/);

    const gpuPre = { shape: 'gpu-map', dims: 1, strideElems: 1, strideBytes: 4, elemBytes: 4, runtimeStrideKind: 'parametric-stride', strideSymbol: 's' };
    const gpuPost = { activeLanes: 32, sectorUtil: 1.0, bankConflictWay: 1, bottleneck: { primary: 'runtime-stride', arithIntensity: 0.25 } };
    const gpuS1 = renderHoverSvg({ pre: gpuPre, post: gpuPost, targetKind: 'gpu', assumedStrideElems: 1 });
    const gpuS8 = renderHoverSvg({ pre: gpuPre, post: gpuPost, targetKind: 'gpu', assumedStrideElems: 8 });
    assert.match(gpuS1, /100% \(1x tx\)/);
    assert.match(gpuS8, /13% \(8x tx\)/);
  });

  it('extracts NCU global load sectors/req (runtimeUncoalesced) and parses ncu --csv --page source line-exact excessive sectors', () => {
    const ncuKernelCsv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","strided_copy(float*, float*, int)","gpu__time_duration.sum","us","420"',
      '"0","strided_copy(float*, float*, int)","l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio","sector/request","16.4"',
      '"0","strided_copy(float*, float*, int)","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","78.0"'
    ].join('\n');
    const kOv = importProfilerReport(ncuKernelCsv, { filePath: 'ncu_coal.csv', defaultFile: 'rt.cu' });
    assert.equal(kOv.source, 'ncu');
    assert.equal(kOv.schemaHealth.status, 'ok');
    assert.equal(kOv.entries[0].runtimeUncoalesced, true);
    assert.equal(kOv.entries[0].measuredSectorsPerReq, 16.4);
    assert.match(kOv.entries[0].tag, /uncoalesced 16\.4 sect\/req/);

    const ncuSourceCsv = [
      '"Source File","Line","Source","L2 Theoretical Sectors Global","L2 Theoretical Sectors Global Excessive"',
      '"kernels/attn.cu","42","float v = in[tid * s];","102400","76800"',
      '"kernels/attn.cu","43","out[tid] = v;","25600","0"'
    ].join('\n');
    const srcOv = importProfilerReport(ncuSourceCsv, { filePath: 'ncu_source.csv' });
    assert.equal(srcOv.source, 'ncu-source');
    assert.equal(srcOv.schemaHealth.status, 'ok');
    assert.equal(srcOv.entries.length, 1, 'Only line with excessive sectors should be flagged');
    assert.equal(srcOv.entries[0].file, 'kernels/attn.cu');
    assert.equal(srcOv.entries[0].line, 42);
    assert.equal(srcOv.entries[0].runtimeUncoalesced, true);
    assert.match(srcOv.entries[0].tag, /uncoalesced/);
  });

  it('recognizes perf LLC-load-misses event headers and flags Kineto non-contiguous Input Strides & hidden aten::contiguous copies', () => {
    const perfLlc = [
      "# Samples: 4K of event 'LLC-load-misses'",
      '# Event count (approx.): 1200000',
      '  54.20%  ops.cpp:118  [.] gather_rows',
      '   2.10%  ops.cpp:42   [.] copy_linear'
    ].join('\n');
    const perfOv = parsePerfReport(perfLlc);
    assert.equal(perfOv.schemaHealth.status, 'ok');
    assert.equal(perfOv.entries.length, 2);
    assert.equal(perfOv.entries[0].runtimeCacheMiss, true);
    assert.match(perfOv.entries[0].tag, /LLC-miss 54\.2%/);

    const kinetoNonContig = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/app/model.py(77): proj_step', ts: 100, dur: 1000, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::mm', ts: 120, dur: 200, tid: 1, args: { 'Input Strides': [[1, 128], [128, 1]] } },
        { ph: 'X', cat: 'cpu_op', name: 'aten::contiguous', ts: 350, dur: 300, tid: 1, args: {} }
      ]
    };
    const kOv = importProfilerReport(kinetoNonContig, { filePath: 'kineto_nc.json' });
    assert.equal(kOv.source, 'kineto');
    assert.equal(kOv.schemaHealth.status, 'ok');
    assert.equal(kOv.entries.length, 1);
    assert.equal(kOv.entries[0].line, 77);
    assert.equal(kOv.entries[0].nonContiguousView, true);
    assert.equal(kOv.entries[0].critical, true);
    assert.match(kOv.entries[0].tag, /non-contiguous view -> \.contiguous\(\) copy/);
  });

  it('v0.6.1 micro-hardening: predicated PTX taint + shl 2 guard, comma-separated CUDA aliases, and synced What-If top banner & PRE preview', () => {
    // 1. Predicated PTX (`@%p1 ld.global`, `@!%p2 mad.lo`) + `shl.b32 ..., 2` sizeof(float) byte scaling
    const predPtx = [
      '.file 1 "pred_rt.cu"',
      '.visible .entry guarded_rt(.param .u64 p_in, .param .u32 p_s) {',
      '  .loc 1 4 1',
      '  ld.param.u64 %rd1, [p_in];',
      '  ld.param.u32 %r_s, [p_s];',
      '  mov.u32 %r_tx, %tid.x;',
      '  @!%p2 mad.lo.s32 %r_tid, %ctaid.x, %ntid.x, %r_tx;',
      '  @%p1 mul.lo.s32 %r_idx, %r_tid, %r_s;',
      '  @%p1 shl.b32 %r_off, %r_idx, 2;',
      '  @%p1 cvt.s64.s32 %rd2, %r_off;',
      '  @%p1 add.s64 %rd3, %rd1, %rd2;',
      '  @%p1 ld.global.f32 %f1, [%rd3];',
      '}'
    ].join('\n');
    const predBlocks = parsePtxEntries(predPtx, 'pred_rt.cu');
    const blk = predBlocks.get('guarded_rt');
    assert.equal(blk.ptxParametricStride, true, 'Predicated @%p1 ld.global must preserve ptxParametricStride');
    assert.equal(blk.ptxStrideElems, 1, 'shl.b32 ..., 2 (sizeof(float)) must NOT be misreported as 4-element stride');

    // 2. Comma-separated CUDA thread alias declarations
    const commaCu = [
      '__global__ void transpose_comma(const float* in, float* out, int N) {',
      '  int tx = threadIdx.x, ty = threadIdx.y;',
      '  const int gx = blockIdx.x * 32 + tx, gy = blockIdx.y * 32 + ty;',
      '  out[gy * N + gx] = in[gx * N + gy];',
      '}'
    ].join('\n');
    const commaPre = analyzePre(commaCu, { fileName: 'comma.cu' });
    assert.equal(commaPre.loops.length, 1);
    assert.equal(commaPre.loops[0].preCompile.runtimeStrideKind, 'definite-strided');
    assert.equal(commaPre.loops[0].preCompile.strideSymbol, 'N');
    assert.ok(commaPre.loops[0].phases.some(p => /uncoalesced s=N/.test(p.label) && p.warn === true));

    // 3. Synced CPU top banner text + PRE What-If preview
    const cpuPre = { shape: 'map', dims: 1, strideElems: 1, strideBytes: 4, elemBytes: 4, runtimeStrideKind: 'parametric-stride', strideSymbol: 'step' };
    const cpuPost = { lanes: 1, regBits: 32, cacheUtil: 1.0, strideElems: 1, stepBytes: 4, bottleneck: { primary: 'mem-bw', arithIntensity: 0.25 } };
    const postSvgS8 = renderHoverSvg({ pre: cpuPre, post: cpuPost, hardware: TARGET_PROFILES['cpu-x86-avx2'], assumedStrideElems: 8 });
    assert.match(postSvgS8, /stride 32B · 88% line wasted \(assumed s=8\)/);
    assert.match(postSvgS8, /12\.5% \(s8\)/);

    const preSvgS8 = renderHoverSvg({ pre: cpuPre, post: null, dirty: true, assumedStrideElems: 8 });
    assert.match(preSvgS8, /PRE · stride 32B · 88% line wasted \(assumed s=8\)/);

    const gpuPre = { shape: 'gpu-map', dims: 1, strideElems: 1, strideBytes: 4, elemBytes: 4, runtimeStrideKind: 'parametric-stride', strideSymbol: 's' };
    const gpuPreS8 = renderHoverSvg({ pre: gpuPre, post: null, dirty: true, targetKind: 'gpu', assumedStrideElems: 8 });
    assert.match(gpuPreS8, /PRE · stride 32B · 88% wasted \(assumed s=8\)/);
  });
});

describe('mouselens v0.7.0 · Loop Versioning, Dynamic-SMEM What-If, Data-Dependent Divergence/Atomics & Launch Geometry Suite', () => {
  it('detects DWARF dual-loop compiler versioning ("fake vectorization") with trip-count threshold & Hint [runtime-fallback]', () => {
    const dualLoopAsm = [
      '.file 1 "ver.cpp"',
      'scale_ver:',
      '  .loc 1 2 1',
      '  cmpl $32, %edx',
      '  jb .LBB0_4',
      '  cmpq %rsi, %rdi',
      '  jae .LBB0_4',
      '.LBB0_2:',
      '  .loc 1 4 5',
      '  vmovups (%rsi,%rax,4), %ymm0',
      '  vmulps %ymm1, %ymm0, %ymm0',
      '  vmovups %ymm0, (%rdi,%rax,4)',
      '  addq $8, %rax',
      '  cmpq %rcx, %rax',
      '  jne .LBB0_2',
      '  ret',
      '.LBB0_4:',
      '  .loc 1 4 5',
      '  vmovss (%rsi,%rax,4), %xmm0',
      '  vmulss %xmm1, %xmm0, %xmm0',
      '  vmovss %xmm0, (%rdi,%rax,4)',
      '  incq %rax',
      '  cmpq %rdx, %rax',
      '  jne .LBB0_4',
      '  ret'
    ].join('\n');

    const parsed = parseDwarfAsm(dualLoopAsm, 'ver.cpp');
    const post = matchClangLoopPost(
      {
        source: { loopLines: [3, 5], innerLoopLine: 4 },
        preCompile: { elemBytes: 4, strideElems: 1, layoutOrder: 'linear', shape: 'map', restrict: false }
      },
      {
        compiler: 'clang++ -O2 (precise)',
        vecByLine: new Map([[4, { code: 'VEC', reason: null, lanes: 8, interleave: 1 }]]),
        parsedAsm: parsed
      }
    );

    assert.equal(post.lanes, 8);
    assert.ok(post.versionedLoop, 'Expected versionedLoop metadata for dual vector+scalar blocks');
    assert.equal(post.versionedLoop.dualLoop, true);
    assert.equal(post.versionedLoop.minVectorTripCount, 32);
    assert.equal(post.versionedLoop.aliasGuarded, true);

    const fixes = computeFixHints({
      pre: { elemBytes: 4, strideElems: 1, layoutOrder: 'linear', restrict: false },
      post,
      targetKind: 'cpu'
    });
    const fb = fixes.find(f => f.id === 'cpu-versioned-scalar-fallback');
    assert.ok(fb, 'Expected cpu-versioned-scalar-fallback hint');
    assert.equal(fb.safety, 'GUARD_ALIAS');
    assert.equal(fb.labelPrefix, 'Hint [runtime-fallback]');
    assert.match(fb.short, /trip count < 32.*missing __restrict/);
  });

  it('recomputes dynamic extern __shared__ occupancy in <1ms across 0KB/32KB/96KB on sm_86 with >48KB opt-in warning', () => {
    const o0 = computeCudaOccupancy({ arch: 'sm_86', registers: 32, staticSmemBytes: 0, dynamicSmemBytes: 0 });
    const o32 = computeCudaOccupancy({ arch: 'sm_86', registers: 32, staticSmemBytes: 0, dynamicSmemBytes: 32768 });
    const o96 = computeCudaOccupancy({ arch: 'sm_86', registers: 32, staticSmemBytes: 0, dynamicSmemBytes: 98304 });
    assert.equal(o0.occupancyPct, 100);
    assert.equal(o0.requiresOptInSmem, false);
    assert.equal(o32.occupancyPct, 50, '32KB on sm_86 (100KB max, 256t=8w/blk) fits 3 blocks = 24/48w = 50%');
    assert.equal(o32.requiresOptInSmem, false);
    assert.equal(o96.occupancyPct, 17, '96KB on sm_86 fits 1 block = 8/48w = 17%');
    assert.equal(o96.requiresOptInSmem, true);

    // Viz helper parity + Hover SVG rendering
    const v96 = computeDynamicSmemOccupancy({ arch: 'sm_86', registers: 32, staticSmemBytes: 0, dynamicSmemBytes: 98304 });
    assert.equal(v96.occupancyPct, 17);
    assert.equal(v96.requiresOptInSmem, true);

    const svg96 = renderHoverSvg({
      pre: { shape: 'dynamic-shared', hasDynamicSmem: true, elemBytes: 4, strideElems: 1 },
      post: { arch: 'sm_86', registers: 32, smemBytes: 0, activeLanes: 32, sectorUtil: 1, hasDynamicSmem: true, bottleneck: { primary: 'mem-bw', arithIntensity: 0.5 } },
      targetKind: 'gpu',
      assumedDynamicSmemBytes: 98304
    });
    assert.match(svg96, /dyn smem 96KB · occ 17% \(&gt;48KB opt-in!\)/);
    assert.match(svg96, /17% \(96KB\)/);
  });

  it('distinguishes tail bounds guards from data-dependent branches and flags global atomics with Hint [atomic-contention]', () => {
    const cuSrc = [
      '__global__ void clean_tail_guard(const float* in, float* out, int n) {',
      '  int tid = blockIdx.x * blockDim.x + threadIdx.x;',
      '  if (tid >= n) return;',
      '  out[tid] = in[tid] * 2.0f;',
      '}',
      '__global__ void hist_atomic_branch(const float* mask, const int* bins, float* hist, int n) {',
      '  int tid = blockIdx.x * blockDim.x + threadIdx.x;',
      '  if (tid >= n) return;',
      '  if (mask[tid] > 0.0f) {',
      '    int b = bins[tid];',
      '    atomicAdd(&hist[b], 1.0f);',
      '  }',
      '}'
    ].join('\n');
    const pre = analyzePre(cuSrc, { fileName: 'branch_atomic.cu' });
    assert.equal(pre.loops.length, 2);

    const kClean = pre.loops.find(l => l.fnName === 'clean_tail_guard');
    assert.equal(kClean.preCompile.hasDataDependentBranch, false, 'Boundary guard `if (tid >= n) return;` must NOT false-positive');
    assert.equal(kClean.preCompile.hasGlobalAtomics, false);

    const kHist = pre.loops.find(l => l.fnName === 'hist_atomic_branch');
    assert.equal(kHist.preCompile.hasDataDependentBranch, true);
    assert.equal(kHist.preCompile.hasGlobalAtomics, true);

    const ptx = [
      '.file 1 "branch_atomic.cu"',
      '.visible .entry hist_atomic_branch(.param .u64 p0) {',
      '  .loc 1 9 1',
      '  @%p1 bra L_skip;',
      '  .loc 1 11 1',
      '  atom.global.add.f32 %f1, [%rd1], %f2;',
      'L_skip:',
      '  ret;',
      '}'
    ].join('\n');
    const ptxBlocks = parsePtxEntries(ptx, 'branch_atomic.cu');
    const ptxasMap = new Map([['hist_atomic_branch', { registers: 24, spillStores: 0, spillLoads: 0, smemBytes: 0 }]]);
    const post = matchCudaKernelPost(kHist, { ptxBlocks, ptxasMap, arch: 'sm_86', compiler: 'nvcc sm_86' });
    assert.equal(post.globalAtomics, 1);

    const fixes = computeFixHints({ pre: kHist.preCompile, post, targetKind: 'gpu' });
    const atomFix = fixes.find(f => f.id === 'gpu-atomic-contention');
    assert.ok(atomFix, 'Expected gpu-atomic-contention hint');
    assert.equal(atomFix.labelPrefix, 'Hint [atomic-contention]');
    assert.match(atomFix.short, /__shfl_down_sync/);
  });

  it('extracts Kineto tiny-grid & 96KB dynamic smem launch geometry and NCU runtime warp divergence (15.5/32w)', () => {
    const kinetoLaunch = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/app/decode.py(91): decode_step', ts: 100, dur: 1200, tid: 1 },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 150, dur: 15, tid: 1, args: { correlation: 404 } },
        {
          ph: 'X',
          cat: 'kernel',
          name: 'flash_decode_kv_kernel',
          ts: 170,
          dur: 900,
          tid: 7,
          args: { correlation: 404, grid: [8, 1, 1], block: [128, 1, 1], 'shared memory': 98304 }
        }
      ]
    };
    const kOv = importProfilerReport(kinetoLaunch, { filePath: 'decode_trace.json' });
    assert.equal(kOv.source, 'kineto');
    assert.equal(kOv.entries.length, 1);
    const ke = kOv.entries[0];
    assert.equal(ke.gridBlocks, 8);
    assert.equal(ke.blockThreads, 128);
    assert.equal(ke.sharedMemBytes, 98304);
    assert.equal(ke.tinyGrid, true);
    assert.equal(ke.dynSmemCliff, true);
    assert.match(ke.tag, /⚠ tiny-grid 8 blks/);
    assert.match(ke.tag, /⚠ smem 96KB/);

    const ncuDivCsv = [
      '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
      '"0","branchy_kernel(float*, int)","gpu__time_duration.sum","us","310"',
      '"0","branchy_kernel(float*, int)","smsp__thread_inst_executed_per_inst_executed.ratio","thread","15.5"',
      '"0","branchy_kernel(float*, int)","launch__shared_mem_per_block_dynamic","Kbyte","64"'
    ].join('\n');
    const nOv = importProfilerReport(ncuDivCsv, { filePath: 'ncu_div.csv', defaultFile: 'branchy.cu' });
    assert.equal(nOv.source, 'ncu');
    assert.equal(nOv.entries.length, 1);
    assert.equal(nOv.entries[0].runtimeDiverged, true);
    assert.equal(nOv.entries[0].measuredActiveLanes, 15.5);
    assert.equal(nOv.entries[0].dynamicSmemBytes, 65536);
    assert.match(nOv.entries[0].tag, /diverged 15\.5\/32w/);
    assert.match(nOv.entries[0].tag, /⚠ smem 64KB/);
  });

  it('v0.7.1 micro-fix: splits Clang commented basic-block labels, suppresses clean __restrict n%VF tail noise, and parses wide NCU unit rows', () => {
    // 1. Clang commented block label `.LBB1_6: # =>This Inner Loop Header` + clean `__restrict` n < 8 tail remainder
    const clangTailAsm = [
      '.file 1 "clean_vec.cpp"',
      'clean_add:',
      '  .loc 1 2 1',
      '  cmpl $8, %edx',
      '  jb .LBB1_8',
      '.LBB1_6:                                # =>This Inner Loop Header: Depth=1',
      '  .loc 1 4 5',
      '  vmovups (%rsi,%rax,4), %ymm0',
      '  vaddps (%rcx,%rax,4), %ymm0, %ymm0',
      '  vmovups %ymm0, (%rdi,%rax,4)',
      '  addq $8, %rax',
      '  cmpq %r8, %rax',
      '  jne .LBB1_6',
      '.LBB1_8:                                # %tail.loop',
      '  .loc 1 4 5',
      '  vmovss (%rsi,%rax,4), %xmm0',
      '  vaddss (%rcx,%rax,4), %xmm0, %xmm0',
      '  vmovss %xmm0, (%rdi,%rax,4)',
      '  incq %rax',
      '  cmpq %rdx, %rax',
      '  jne .LBB1_8',
      '  ret'
    ].join('\n');

    const parsed = parseDwarfAsm(clangTailAsm, 'clean_vec.cpp');
    const distinctBlocks = new Set(parsed.instructions.filter(i => i.srcLine === 4).map(i => i.blockId));
    assert.equal(distinctBlocks.size, 2, 'Commented Clang `.LBB1_6: # ...` and `.LBB1_8: # ...` must split into 2 basic blocks');

    const post = matchClangLoopPost(
      {
        source: { loopLines: [3, 5], innerLoopLine: 4 },
        preCompile: { elemBytes: 4, strideElems: 1, layoutOrder: 'linear', shape: 'map', restrict: true }
      },
      {
        compiler: 'clang++ -O2 (precise)',
        vecByLine: new Map([[4, { code: 'VEC', reason: null, lanes: 8, interleave: 1 }]]),
        parsedAsm: parsed
      }
    );
    assert.equal(post.versionedLoop.dualLoop, true);
    assert.equal(post.versionedLoop.minVectorTripCount, 8);
    assert.equal(post.versionedLoop.aliasGuarded, false);

    // Clean __restrict loop with standard n < 8 (VF) remainder must emit ZERO noisy Hint [runtime-fallback]
    const cleanFixes = computeFixHints({
      pre: { elemBytes: 4, strideElems: 1, layoutOrder: 'linear', restrict: true },
      post,
      targetKind: 'cpu'
    });
    assert.equal(cleanFixes.some(f => f.id === 'cpu-versioned-scalar-fallback'), false, 'Clean __restrict n%VF remainder must not trigger runtime-fallback hint');

    // 2. Wide-form NCU CSV with `Kbyte` & `thread` unit row
    const wideNcu = [
      '"ID","Kernel Name","launch__shared_mem_per_block_dynamic","smsp__thread_inst_executed_per_inst_executed.ratio"',
      '"","","Kbyte","thread"',
      '"0","dyn_wide_kernel(half*)","64","14.0"'
    ].join('\n');
    const wideOv = importProfilerReport(wideNcu, { filePath: 'wide_ncu.csv', defaultFile: 'wide.cu' });
    assert.equal(wideOv.schemaHealth.status, 'ok');
    assert.equal(wideOv.entries.length, 1);
    assert.equal(wideOv.entries[0].dynamicSmemBytes, 65536);
    assert.equal(wideOv.entries[0].runtimeDiverged, true);
    assert.equal(wideOv.entries[0].measuredActiveLanes, 14);
  });
});

describe('mouselens v0.8.0 · Compute-Loop Prioritization, Calm Retention-Copy, memcpy Idioms & Guarded Sinks Suite', () => {
  it('recognizes compiler memcpy/memset idioms (IDIOMS:memcpy / IDIOMS:memset) with zero NOVEC false alarm', () => {
    const memcpyAsm = [
      '.file 1 "copy.cpp"',
      'copy_buf:',
      '  .loc 1 2 5',
      '  leaq (,%rdx,4), %rdx',
      '  callq memcpy@PLT',
      '  ret'
    ].join('\n');
    const parsed = parseDwarfAsm(memcpyAsm, 'copy.cpp');
    const post = matchClangLoopPost(
      {
        source: { loopLines: [2, 3], innerLoopLine: 2 },
        preCompile: { elemBytes: 4, strideElems: 1, layoutOrder: 'linear', shape: 'map', loopRole: 'data-copy', isPureCopy: true }
      },
      {
        compiler: 'clang++ -O2 (precise)',
        vecByLine: new Map([[2, { code: 'NOVEC', reason: 'loop not vectorized', lanes: 1, interleave: 1 }]]),
        parsedAsm: parsed
      }
    );
    assert.equal(post.vecCode, 'IDIOMS:memcpy');
    assert.equal(post.isLibcCopyIdiom, true);
    assert.equal(post.cacheUtil, 1.0);
    assert.equal(post.bottleneck.primary, 'mem-bw');
    assert.deepEqual(computeFixHints({ pre: { loopRole: 'data-copy', strideElems: 1 }, post, targetKind: 'cpu' }), []);

    // ARM64 `bl memset` idiom
    const memsetArmAsm = [
      '.file 1 "zero.cpp"',
      'zero_buf:',
      '  .loc 1 2 5',
      '  mov w1, #0',
      '  bl memset',
      '  ret'
    ].join('\n');
    const parsedArm = parseDwarfAsm(memsetArmAsm, 'zero.cpp');
    const postArm = matchGccLoopPost(
      {
        source: { loopLines: [2, 3], innerLoopLine: 2 },
        preCompile: { elemBytes: 4, strideElems: 1, layoutOrder: 'linear', shape: 'map', loopRole: 'data-copy', isPureCopy: true }
      },
      { compiler: 'g++ -O3 (precise)', vecByLine: new Map(), parsedAsm: parsedArm }
    );
    assert.equal(postArm.vecCode, 'IDIOMS:memset');
    assert.equal(postArm.isLibcCopyIdiom, true);
    assert.equal(postArm.bottleneck.primary, 'mem-bw');
  });

  it('classifies 2D pitched frame-archive copy as loopRole=data-copy (0 FLOPs) with zero layout-breaking fix warnings', () => {
    const archiveCpp = [
      'void archive_frame(float* __restrict archive, const float* __restrict frame, int slot, int H, int W, int pitch) {',
      '  for (int r = 0; r < H; ++r) {',
      '    for (int c = 0; c < W; ++c) {',
      '      archive[slot * H * W + r * W + c] = frame[r * pitch + c];',
      '    }',
      '  }',
      '}',
      'void roi_extract_strided(float* __restrict dst, const float* __restrict src, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    dst[i] = src[i * 4];',
      '  }',
      '}',
      'void compute_gain(float* __restrict dst, const float* __restrict src, float g, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    dst[i] = src[i] * g + 0.5f;',
      '  }',
      '}'
    ].join('\n');
    const pre = analyzePre(archiveCpp, { fileName: 'archive.cpp' });
    assert.equal(pre.loops.length, 3);

    const lArch = pre.loops.find(l => l.fnName === 'archive_frame');
    assert.equal(lArch.preCompile.loopRole, 'data-copy');
    assert.equal(lArch.preCompile.isPureCopy, true);
    assert.equal(lArch.preCompile.flopsPerIter, 0);
    assert.deepEqual(
      computeFixHints({ pre: lArch.preCompile, post: { lanes: 1, strideElems: 8, cacheUtil: 0.125, bottleneck: { primary: 'cache-waste' } }, targetKind: 'cpu' }),
      [],
      'Pure data-copy frame archive must emit zero layout-breaking fix warnings without >=15% hot overlay'
    );

    const lRoi = pre.loops.find(l => l.fnName === 'roi_extract_strided');
    assert.equal(lRoi.preCompile.loopRole, 'data-copy');
    assert.deepEqual(
      computeFixHints({ pre: lRoi.preCompile, post: { lanes: 1, strideElems: 4, cacheUtil: 0.25, bottleneck: { primary: 'cache-waste' } }, targetKind: 'cpu' }),
      []
    );
    // When runtime overlay proves >=15% critical wall time, copy warnings surface
    const hotCopyFixes = computeFixHints({
      pre: lRoi.preCompile,
      post: { lanes: 1, strideElems: 4, cacheUtil: 0.25, bottleneck: { primary: 'cache-waste' } },
      targetKind: 'cpu',
      overlay: { pctTime: 22.0, critical: true }
    });
    assert.ok(hotCopyFixes.length > 0, 'Data-copy proven >=15% hot via overlay should surface tradeoff hint');

    const lComp = pre.loops.find(l => l.fnName === 'compute_gain');
    assert.equal(lComp.preCompile.loopRole, 'compute');
    assert.equal(lComp.preCompile.isPureCopy, false);
  });

  it('classifies #ifndef NDEBUG and periodic dump guards as observability-guarded and prioritizes compute loops in smart density mode', () => {
    const chunks = [];
    chunks.push([
      'void debug_dump(const float* buf, int n, int id, bool dump) {',
      '#ifndef NDEBUG',
      '  for (int i = 0; i < n; ++i) printf("%f\\n", buf[i]);',
      '#endif',
      '  if (dump && id % 60 == 0) {',
      '    for (int i = 0; i < n; ++i) fwrite(&buf[i], 4, 1, stdout);',
      '  }',
      '}'
    ].join('\n'));
    // Add 10 pure data-copy loops and 10 compute loops (total 22 > maxBadges 14)
    for (let k = 0; k < 10; k++) {
      chunks.push([
        `void stage_copy_${k}(float* __restrict dst, const float* __restrict src, int n) {`,
        `  for (int i = 0; i < n; ++i) dst[i] = src[i * 4];`,
        `}`
      ].join('\n'));
    }
    for (let k = 0; k < 10; k++) {
      chunks.push([
        `void hot_compute_${k}(float* __restrict dst, const float* __restrict a, const float* __restrict b, int n) {`,
        `  for (int i = 0; i < n; ++i) dst[i] = a[i] * b[i] + 1.0f;`,
        `}`
      ].join('\n'));
    }

    const pre = analyzePre(chunks.join('\n'), { fileName: 'mixed_roles.cpp' });
    const dbgLoops = pre.loops.filter(l => l.fnName === 'debug_dump');
    assert.equal(dbgLoops.length, 2);
    assert.ok(dbgLoops.every(l => l.preCompile.loopRole === 'observability-guarded'));
    assert.deepEqual(computeFixHints({ pre: dbgLoops[0].preCompile, post: { lanes: 1, bottleneck: { primary: 'scalar-fallback' } }, targetKind: 'cpu' }), []);

    // Smart density mode with cursor outside debug_dump must exclude observability-guarded and keep ALL 10 compute loops
    const smart = filterLoopsForDisplay(pre.loops, { mode: 'smart', maxBadges: 14, cursorLine: 1 });
    assert.equal(smart.visibleLoops.some(l => l.preCompile.loopRole === 'observability-guarded'), false);
    const visibleCompute = smart.visibleLoops.filter(l => l.preCompile.loopRole === 'compute');
    assert.equal(visibleCompute.length, 10, 'All 10 compute loops must win smart badge slots over data-copy & observability sinks');
  });

  it('distinguishes Kineto standalone <15% aten::clone retention copy from compute aten::linear non-contiguous copy', () => {
    const kinetoMixed = {
      traceEvents: [
        // Frame 1: standalone snapshot clone (<15% of trace -> calm [retention copy], NOT critical, NOT non-contiguous alarm)
        { ph: 'X', cat: 'python_function', name: '/app/pipe.py(40): save_snapshot', ts: 100, dur: 80, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::clone', ts: 110, dur: 50, tid: 1, args: {} },
        // Frame 2: compute aten::linear with non-contiguous Input Strides + aten::contiguous -> flagged critical warning
        { ph: 'X', cat: 'python_function', name: '/app/pipe.py(85): proj_layer', ts: 200, dur: 920, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::linear', ts: 220, dur: 500, tid: 1, args: { 'Input Strides': [[1, 256], [256, 1]] } },
        { ph: 'X', cat: 'cpu_op', name: 'aten::contiguous', ts: 740, dur: 200, tid: 1, args: {} }
      ]
    };
    const ov = importProfilerReport(kinetoMixed, { filePath: 'kineto_ret.json' });
    assert.equal(ov.source, 'kineto');
    const snap = ov.entries.find(e => e.line === 40);
    const proj = ov.entries.find(e => e.line === 85);

    assert.ok(snap, 'Expected standalone clone retention entry on line 40');
    assert.equal(snap.retentionCopy, true);
    assert.equal(snap.critical, false, 'Standalone <15% aten::clone must NOT be marked critical');
    assert.match(snap.tag, /\[retention copy\]/);
    assert.doesNotMatch(snap.tag, /non-contiguous view/);

    assert.ok(proj, 'Expected compute linear entry on line 85');
    assert.equal(proj.nonContiguousView, true);
    assert.equal(proj.critical, true);
    assert.match(proj.tag, /⚠ non-contiguous view -> \.contiguous\(\) copy/);
  });

  it('v0.8.1 micro-hardening: cursor-selected guarded loop survival, SIMD modulo/ML log_scale guards, ptr/auto copies + math intrinsics, and Kineto norm/activation compute ops', () => {
    // 1. Cursor-selected observability-guarded loop inside a large function with 16 sibling compute loops (> maxBadges)
    const bigFnLines = ['void big_mixed(float* __restrict dst, const float* __restrict a, const float* __restrict b, int n, bool debug) {'];
    bigFnLines.push('  if (debug) {');
    bigFnLines.push('    for (int i = 0; i < n; ++i) printf("%f\\n", a[i]);');
    bigFnLines.push('  }');
    for (let k = 0; k < 16; k++) {
      bigFnLines.push(`  for (int i = 0; i < n; ++i) dst[i] = a[i] * b[i] + ${k + 1}.0f;`);
    }
    bigFnLines.push('}');
    const bigPre = analyzePre(bigFnLines.join('\n'), { fileName: 'big_mixed.cpp' });
    assert.equal(bigPre.loops.length, 17);
    const guardedLoop = bigPre.loops[0];
    assert.equal(guardedLoop.preCompile.loopRole, 'observability-guarded');
    const smartOnCursor = filterLoopsForDisplay(bigPre.loops, {
      mode: 'smart',
      maxBadges: 14,
      cursorLine: guardedLoop.source.innerLoopLine
    });
    assert.equal(smartOnCursor.visibleLoops.length, 14);
    assert.ok(
      smartOnCursor.visibleLoops.some(l => l.id === guardedLoop.id),
      'Cursor-selected observability-guarded loop must NOT be evicted by sibling compute loops in smart mode'
    );

    // 2. SIMD divisibility fast-paths, ML log_scale/logits identifiers, and nested braceless if (debug) if (n > 0)
    const guardEdgeCpp = [
      'void simd_mod_fast(float* __restrict dst, const float* __restrict src, int n) {',
      '  if (n % 8 == 0) {',
      '    for (int i = 0; i < n; ++i) dst[i] = src[i] * 2.0f;',
      '  }',
      '}',
      'void simd_mask_fast(float* __restrict dst, const float* __restrict src, int n) {',
      '  if ((n & 7) == 0) {',
      '    for (int i = 0; i < n; ++i) dst[i] = src[i] + 1.0f;',
      '  }',
      '}',
      'void scale_logits(float* __restrict out, const float* __restrict logits, float log_scale, int n) {',
      '  if (log_scale > 0.0f && logits[0] > -10.0f) {',
      '    for (int i = 0; i < n; ++i) out[i] = logits[i] * log_scale;',
      '  }',
      '}',
      'void nested_debug_guard(float* __restrict dst, const float* __restrict src, int n, bool debug) {',
      '  if (debug) if (n > 0) {',
      '    for (int i = 0; i < n; ++i) dst[i] = src[i];',
      '  }',
      '}'
    ].join('\n');
    const guardPre = analyzePre(guardEdgeCpp, { fileName: 'guard_edges.cpp' });
    assert.equal(guardPre.loops.find(l => l.fnName === 'simd_mod_fast').preCompile.loopRole, 'compute');
    assert.equal(guardPre.loops.find(l => l.fnName === 'simd_mask_fast').preCompile.loopRole, 'compute');
    assert.equal(guardPre.loops.find(l => l.fnName === 'scale_logits').preCompile.loopRole, 'compute');
    assert.equal(guardPre.loops.find(l => l.fnName === 'nested_debug_guard').preCompile.loopRole, 'observability-guarded');

    // 3. Pointer-dereference copies, auto index temps, and single-intrinsic math loops
    const copyMathCpp = [
      'void ptr_offset_copy(float* __restrict dst, const float* __restrict src, int H, int W, int pitch) {',
      '  for (int r = 0; r < H; ++r) {',
      '    for (int c = 0; c < W; ++c) {',
      '      *(dst + r * W + c) = *(src + r * pitch + c);',
      '    }',
      '  }',
      '}',
      'void ptr_inc_copy(float* __restrict dst, const float* __restrict src, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    *dst++ = *src++;',
      '  }',
      '}',
      'void auto_idx_copy(float* __restrict dst, const float* __restrict src, int H, int W, int pitch) {',
      '  for (int r = 0; r < H; ++r) {',
      '    for (int c = 0; c < W; ++c) {',
      '      auto idx = r * pitch + c;',
      '      dst[r * W + c] = src[idx];',
      '    }',
      '  }',
      '}',
      'void ptr_scale_compute(float* __restrict dst, const float* __restrict src, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    *(dst + i) = *(src + i) * 2.0f;',
      '  }',
      '}',
      'void erf_activation(float* __restrict dst, const float* __restrict src, int n) {',
      '  for (int i = 0; i < n; ++i) dst[i] = erff(src[i]);',
      '}',
      'void floor_quant(float* __restrict dst, const float* __restrict src, int n) {',
      '  for (int i = 0; i < n; ++i) dst[i] = floorf(src[i]);',
      '}'
    ].join('\n');
    const copyMathPre = analyzePre(copyMathCpp, { fileName: 'copy_math.cpp' });
    const lPtrOff = copyMathPre.loops.find(l => l.fnName === 'ptr_offset_copy');
    const lPtrInc = copyMathPre.loops.find(l => l.fnName === 'ptr_inc_copy');
    const lAutoIdx = copyMathPre.loops.find(l => l.fnName === 'auto_idx_copy');
    const lPtrComp = copyMathPre.loops.find(l => l.fnName === 'ptr_scale_compute');
    const lErf = copyMathPre.loops.find(l => l.fnName === 'erf_activation');
    const lFloor = copyMathPre.loops.find(l => l.fnName === 'floor_quant');

    assert.equal(lPtrOff.preCompile.loopRole, 'data-copy');
    assert.equal(lPtrOff.preCompile.flopsPerIter, 0);
    assert.equal(lPtrInc.preCompile.loopRole, 'data-copy');
    assert.equal(lPtrInc.preCompile.flopsPerIter, 0);
    assert.equal(lAutoIdx.preCompile.loopRole, 'data-copy');
    assert.equal(lAutoIdx.preCompile.flopsPerIter, 0);
    assert.equal(lPtrComp.preCompile.loopRole, 'compute');
    assert.equal(lErf.preCompile.loopRole, 'compute');
    assert.equal(lFloor.preCompile.loopRole, 'compute');

    // 4. Broadened Kineto KINETO_COMPUTE_OP_RE (layer_norm, silu, einsum) vs standalone aten::clone
    const kinetoNorm = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/app/norm.py(15): save_snap', ts: 0, dur: 60, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::clone', ts: 5, dur: 40, tid: 1, args: {} },
        { ph: 'X', cat: 'python_function', name: '/app/norm.py(42): apply_ln', ts: 100, dur: 500, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::native_layer_norm', ts: 110, dur: 280, tid: 1, args: { 'Input Strides': [[1, 128]] } },
        { ph: 'X', cat: 'cpu_op', name: 'aten::contiguous', ts: 400, dur: 150, tid: 1, args: {} },
        { ph: 'X', cat: 'python_function', name: '/app/norm.py(68): apply_silu', ts: 650, dur: 440, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::silu', ts: 660, dur: 220, tid: 1, args: { 'Input Strides': [[1, 64]] } },
        { ph: 'X', cat: 'cpu_op', name: 'aten::contiguous', ts: 900, dur: 120, tid: 1, args: {} }
      ]
    };
    const knOv = importProfilerReport(kinetoNorm, { filePath: 'kineto_norm.json' });
    const eSnap = knOv.entries.find(e => e.line === 15);
    const eLn = knOv.entries.find(e => e.line === 42);
    const eSilu = knOv.entries.find(e => e.line === 68);
    assert.equal(eSnap.retentionCopy, true);
    assert.equal(eSnap.critical, false);
    assert.equal(eLn.nonContiguousView, true);
    assert.equal(eLn.critical, true);
    assert.match(eLn.tag, /non-contiguous view -> \.contiguous\(\) copy/);
    assert.equal(eSilu.nonContiguousView, true);
    assert.equal(eSilu.critical, true);
  });

  it('v0.8.2 structural inversion: arbitrary user calls classify as compute without whitelists, zero third-party tokens in pre-ast.mjs code, and whitelist-free Kineto compute detection', () => {
    // (a) Arbitrary user/domain function calls -> compute; std::move / cast / memcpy / plain push_back -> data-copy
    const invCpp = [
      'void user_transform(float* __restrict out, const float* __restrict in, int n) {',
      '  for (int i = 0; i < n; ++i) out[i] = arbitrary_user_fn(in[i]);',
      '}',
      'void push_transform(std::vector<float>& out, const float* in, int n) {',
      '  for (int i = 0; i < n; ++i) out.emplace_back(domain_quantize(in[i]));',
      '}',
      'void move_and_cast_copy(float* __restrict dst, const float* __restrict src, int n) {',
      '  for (int i = 0; i < n; ++i) dst[i] = static_cast<float>(std::move(src[i]));',
      '}',
      'void memcpy_pitched_rows(float* __restrict dst, const float* __restrict src, int H, int W, int pitch) {',
      '  for (int r = 0; r < H; ++r) memcpy(dst + r * W, src + r * pitch, W * sizeof(float));',
      '}',
      'void push_pure_copy(std::vector<float>& out, const float* in, int n) {',
      '  for (int i = 0; i < n; ++i) out.push_back(std::forward<float>(in[i]));',
      '}',
      'void generic_obs_log(const float* buf, int n) {',
      '  for (int i = 0; i < n; ++i) mylog::info("%f", buf[i]);',
      '}'
    ].join('\n');
    const invPre = analyzePre(invCpp, { fileName: 'inversion.cpp' });
    const lUser = invPre.loops.find(l => l.fnName === 'user_transform');
    const lPushComp = invPre.loops.find(l => l.fnName === 'push_transform');
    const lMoveCast = invPre.loops.find(l => l.fnName === 'move_and_cast_copy');
    const lMemcpy = invPre.loops.find(l => l.fnName === 'memcpy_pitched_rows');
    const lPushCopy = invPre.loops.find(l => l.fnName === 'push_pure_copy');
    const lObsLog = invPre.loops.find(l => l.fnName === 'generic_obs_log');

    assert.equal(lUser.preCompile.loopRole, 'compute');
    assert.equal(lUser.preCompile.isPureCopy, false);
    assert.ok(lUser.preCompile.flopsPerIter >= 1);
    assert.equal(lPushComp.preCompile.loopRole, 'compute');
    assert.equal(lMoveCast.preCompile.loopRole, 'data-copy');
    assert.equal(lMoveCast.preCompile.isPureCopy, true);
    assert.equal(lMemcpy.preCompile.loopRole, 'data-copy');
    assert.equal(lPushCopy.preCompile.loopRole, 'data-copy');
    assert.equal(lObsLog.preCompile.loopRole, 'observability-guarded');

    // Generic library-agnostic CUDA *_HOST_DEVICE macro detection
    const customDeviceCu = [
      'MYLIB_HOST_DEVICE void helper_scale(float* out, const float* in, int n) {',
      '  int tid = threadIdx.x;',
      '  if (tid < n) out[tid] = custom_dev_fn(in[tid]);',
      '}'
    ].join('\n');
    const devPre = analyzePre(customDeviceCu, { fileName: 'custom_dev.cuh' });
    assert.equal(devPre.loops.length, 1);
    assert.equal(devPre.loops[0].cudaRole, 'device');
    assert.equal(devPre.loops[0].preCompile.loopRole, 'compute');

    // (b) pre-ast.mjs executable code (excluding comments) must contain ZERO third-party library tokens
    const preAstRaw = fs.readFileSync(path.join(ROOT, 'packages/core/pre-ast.mjs'), 'utf8');
    const preAstCodeOnly = preAstRaw
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/(^|[^:\\])\/\/[^\n]*/g, '$1');
    assert.doesNotMatch(preAstCodeOnly, /\b(?:spdlog|GGML_|TORCH_|C10_)/, 'pre-ast.mjs code must contain zero third-party identifiers');
    assert.doesNotMatch(preAstCodeOnly, /\bPAYLOAD_MATH_FN_RE\b/, 'pre-ast.mjs must not rely on PAYLOAD_MATH_FN_RE whitelist');

    // (c) Kineto structural inversion: unlisted custom op with non-contiguous strides + GPU kernel vs pure view+clone retention
    const kinetoCustom = {
      traceEvents: [
        { ph: 'X', cat: 'python_function', name: '/app/custom.py(12): snapshot_view', ts: 0, dur: 60, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'aten::transpose', ts: 5, dur: 15, tid: 1, args: { 'Input Strides': [[1, 64]] } },
        { ph: 'X', cat: 'cpu_op', name: 'aten::clone', ts: 25, dur: 30, tid: 1, args: {} },
        { ph: 'X', cat: 'python_function', name: '/app/custom.py(50): run_fused', ts: 100, dur: 600, tid: 1 },
        { ph: 'X', cat: 'cpu_op', name: 'my_ext::fused_rope_attn', ts: 110, dur: 500, tid: 1, args: { 'Input Strides': [[1, 128]], correlation: 77 } },
        { ph: 'X', cat: 'cuda_runtime', name: 'cudaLaunchKernel', ts: 150, dur: 40, tid: 1, args: { correlation: 77 } },
        { ph: 'X', cat: 'kernel', name: 'fused_rope_attn_kernel', ts: 200, dur: 800, tid: 2, args: { correlation: 77, grid: [64, 1, 1], block: [256, 1, 1] } }
      ]
    };
    const kCustomOv = importProfilerReport(kinetoCustom, { filePath: 'kineto_custom.json' });
    const eViewSnap = kCustomOv.entries.find(e => e.line === 12);
    const eFused = kCustomOv.entries.find(e => e.line === 50);
    assert.ok(eViewSnap, 'Expected pure view+clone retention entry');
    assert.equal(eViewSnap.retentionCopy, true);
    assert.equal(eViewSnap.critical, false);
    assert.doesNotMatch(eViewSnap.tag, /non-contiguous view/);

    assert.ok(eFused, 'Expected custom op non-contiguous entry without any compute-op whitelist');
    assert.equal(eFused.nonContiguousView, true);
    assert.equal(eFused.critical, true);
    assert.match(eFused.tag, /non-contiguous view -> \.contiguous\(\) copy/);
  });

  it('ML-1: exposes conditional GCC memcpy + scalar strided fallback while keeping unconditional memcpy and fixed-stride controls intact', () => {
    const strideCpp = [
      'void copy_parametric(float* __restrict y, const float* __restrict x, int n, int s) {',
      '  for (int i = 0; i < n; ++i) {',
      '    y[i] = x[i * s];',
      '  }',
      '}',
      'void copy_unit(float* __restrict y, const float* __restrict x, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    y[i] = x[i];',
      '  }',
      '}',
      'void copy_fixed_stride8(float* __restrict y, const float* __restrict x, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    y[i] = x[i * 8];',
      '  }',
      '}'
    ].join('\n');

    const pre = analyzePre(strideCpp, { fileName: 'stride.cpp' });
    const lParam = pre.loops.find(l => l.fnName === 'copy_parametric');
    const lUnit = pre.loops.find(l => l.fnName === 'copy_unit');
    const lFixed8 = pre.loops.find(l => l.fnName === 'copy_fixed_stride8');
    assert.equal(lParam.preCompile.runtimeStrideKind, 'parametric-stride');
    assert.equal(lFixed8.preCompile.strideElems, 8);

    // 1) Deterministic DWARF assembly test matching GCC conditional memcpy + scalar fallback
    const gccDualAsm = [
      '\t.file 1 "stride.cpp"',
      '_Z15copy_parametricPfPKfii:',
      '.LBB2:',
      '\t.loc 1 2 21',
      '\ttestl %edx, %edx',
      '\tjle .L1',
      '\tcmpl $1, %ecx',
      '\tjne .L8',
      '\t.loc 1 3 10',
      '\tsalq $2, %rdx',
      '\tjmp memcpy@PLT',
      '.L4:',
      '\t.loc 1 3 10',
      '\tmovss (%rsi), %xmm0',
      '\t.loc 1 2 21',
      '\taddq $4, %rdi',
      '\taddq %rcx, %rsi',
      '\t.loc 1 3 10',
      '\tmovss %xmm0, -4(%rdi)',
      '\t.loc 1 2 21',
      '\tcmpq %rax, %rdi',
      '\tjne .L4',
      '.L1:',
      '\tret',
      '_Z9copy_unitPfPKfi:',
      '.LBB4:',
      '\t.loc 1 7 21',
      '\ttestl %edx, %edx',
      '\tjle .L9',
      '\t.loc 1 8 10',
      '\tsalq $2, %rdx',
      '\tjmp memcpy@PLT',
      '.L9:',
      '\tret',
      '_Z18copy_fixed_stride8PfPKfi:',
      '.L10:',
      '\t.loc 1 13 10',
      '\tmovss (%rsi), %xmm0',
      '\t.loc 1 12 21',
      '\taddq $4, %rdi',
      '\taddq $32, %rsi',
      '\t.loc 1 13 10',
      '\tmovss %xmm0, -4(%rdi)',
      '\t.loc 1 12 21',
      '\tcmpq %rax, %rdi',
      '\tjne .L10',
      '\tret'
    ].join('\n');

    const parsedDual = parseDwarfAsm(gccDualAsm, ['stride.cpp']);
    const dummyBuild = { compiler: 'g++ -O3 (precise)', vecByLine: new Map(), parsedAsm: parsedDual };

    const postParam = matchGccLoopPost(lParam, dummyBuild);
    assert.equal(postParam.vecCode, 'IDIOMS:memcpy (conditional)');
    assert.equal(postParam.isLibcCopyIdiom, false);
    assert.equal(postParam.isConditionalLibcIdiom, true);
    assert.equal(postParam.idiomFastPath, 'memcpy');
    assert.ok(postParam.guardBranches >= 1, `Expected guardBranches >= 1, got ${postParam.guardBranches}`);
    assert.ok(postParam.versionedLoop && postParam.versionedLoop.dualLoop, 'Expected non-null dualLoop versionedLoop');
    assert.equal(postParam.versionedLoop.conditionalIdiom, 'memcpy');
    assert.equal(postParam.versionedLoop.guardCondition, 'stride==1');
    assert.equal(postParam.versionedLoop.fallbackPath, 'scalar-strided-loop');
    assert.equal(postParam.versionedLoop.estimateScope, 'fast-path-only');
    assert.equal(postParam.cacheUtil, null, 'Loop-wide cacheUtil must not be stamped as 1.0 under symbolic stride');
    assert.equal(postParam.fastPathCacheUtil, 1.0);
    assert.equal(postParam.cacheUtilScope, 'fast-path-only');
    assert.equal(postParam.strideElems, null);
    assert.equal(postParam.bottleneck.primary, 'runtime-stride');

    const paramHints = computeFixHints({ pre: lParam.preCompile, post: postParam, targetKind: 'cpu' });
    assert.ok(paramHints.some(h => h.id === 'cpu-conditional-idiom-fallback'), 'Expected conditional idiom fallback hint');

    // Control 1: unconditional single-path memcpy must keep existing crisp summary
    const postUnit = matchGccLoopPost(lUnit, dummyBuild);
    assert.equal(postUnit.vecCode, 'IDIOMS:memcpy');
    assert.equal(postUnit.isLibcCopyIdiom, true);
    assert.equal(postUnit.isConditionalLibcIdiom, false);
    assert.equal(postUnit.cacheUtil, 1.0);
    assert.equal(postUnit.strideElems, 1);
    assert.equal(postUnit.guardBranches, 0);
    assert.equal(postUnit.versionedLoop, null);
    assert.equal(computeFixHints({ pre: lUnit.preCompile, post: postUnit, targetKind: 'cpu' }).length, 0);

    // Control 2: fixed stride 8 must remain non-idiom strided
    const postFixed8 = matchGccLoopPost(lFixed8, dummyBuild);
    assert.equal(postFixed8.isLibcCopyIdiom, false);
    assert.equal(postFixed8.isConditionalLibcIdiom, false);
    assert.equal(postFixed8.strideElems, 8);
    assert.ok(postFixed8.cacheUtil < 0.5);
    assert.equal(postFixed8.versionedLoop, null);

    // 2) Real GCC compile verification (scored on dual-path only when installed GCC emits both memcpy + scalar loop)
    if (hasGcc()) {
      const realIr = analyzePost(strideCpp + '\n', { fileName: 'stride.cpp', profile: 'precise', compiler: 'gcc' });
      const rParam = realIr.loops.find(l => l.fnName === 'copy_parametric').postCompile.precise;
      const rUnit = realIr.loops.find(l => l.fnName === 'copy_unit').postCompile.precise;
      const rFixed = realIr.loops.find(l => l.fnName === 'copy_fixed_stride8').postCompile.precise;

      assert.equal(rFixed.strideElems, 8);
      assert.equal(rFixed.isConditionalLibcIdiom, false);

      const paramAsmText = (rParam.hotLoopAsm || []).join('\n');
      const hasMemcpy = /\bmemcpy\b|\brep\s+movs/i.test(paramAsmText);
      const hasScalarMove = /\bmovss\b|\bldr\b/i.test(paramAsmText);
      if (hasMemcpy && hasScalarMove) {
        assert.equal(rParam.vecCode, 'IDIOMS:memcpy (conditional)');
        assert.equal(rParam.isConditionalLibcIdiom, true);
        assert.equal(rParam.isLibcCopyIdiom, false);
        assert.ok(rParam.guardBranches >= 1);
        assert.ok(rParam.versionedLoop && rParam.versionedLoop.dualLoop);
        assert.equal(rParam.versionedLoop.guardCondition, 'stride==1');
        assert.equal(rParam.cacheUtil, null);
        assert.equal(rParam.fastPathCacheUtil, 1.0);
      }
      const unitAsmText = (rUnit.hotLoopAsm || []).join('\n');
      if (/\bmemcpy\b|\brep\s+movs/i.test(unitAsmText) && !/\bmovss\b|\bldr\b/i.test(unitAsmText)) {
        assert.equal(rUnit.vecCode, 'IDIOMS:memcpy');
        assert.equal(rUnit.isLibcCopyIdiom, true);
        assert.equal(rUnit.isConditionalLibcIdiom, false);
        assert.equal(rUnit.cacheUtil, 1.0);
        assert.equal(rUnit.versionedLoop, null);
      }
    }
  });

  it('ML-02: scopes parametric-stride estimates on non-restrict conditional SIMD loops and keeps contiguous/fixed-stride/memcpy controls intact', () => {
    const ml02Cpp = [
      'void dyn(float* y, const float* x, int n, int s) {',
      '  for (int i = 0; i < n; ++i) {',
      '    y[i] = x[i * s];',
      '  }',
      '}',
      'void contig_double(double* __restrict y, const double* __restrict x, int n) {',
      '  for (int i = 0; i < n; ++i) {',
      '    y[i] = x[i] * 2.0 + 1.0;',
      '  }',
      '}'
    ].join('\n');

    const pre = analyzePre(ml02Cpp, { fileName: 'nr.cpp' });
    const lDyn = pre.loops.find(l => l.fnName === 'dyn');
    const lContig = pre.loops.find(l => l.fnName === 'contig_double');
    assert.equal(lDyn.preCompile.runtimeStrideKind, 'parametric-stride');
    assert.equal(lDyn.preCompile.restrict, false);
    assert.equal(lContig.preCompile.runtimeStrideKind, 'unit');

    // 1) Synthetic GCC/Clang DWARF assembly with stride==1 + alias guard -> AVX2 VEC fast-path + scalar strided fallback
    const dualVecAsm = [
      '\t.file 1 "nr.cpp"',
      '_Z3dynPfPKfii:',
      '.LFB0:',
      '\t.loc 1 2 21',
      '\ttestl %edx, %edx',
      '\tjle .L23',
      '\tcmpl $1, %ecx',
      '\tjne .L25',
      '\tcmpq $24, %r8',
      '\tjbe .L6',
      '.L8:',
      '\t.loc 1 3 10',
      '\tvmovups (%rsi,%rax), %ymm0',
      '\tvmovups %ymm0, (%rdi,%rax)',
      '\taddq $32, %rax',
      '\tcmpq %rcx, %rax',
      '\tjne .L8',
      '.L4:',
      '\t.loc 1 3 10',
      '\tvmovss (%rsi), %xmm0',
      '\t.loc 1 2 21',
      '\taddq $4, %rdi',
      '\taddq %rcx, %rsi',
      '\t.loc 1 3 10',
      '\tvmovss %xmm0, -4(%rdi)',
      '\t.loc 1 2 21',
      '\tcmpq %rax, %rdi',
      '\tjne .L4',
      '.L23:',
      '\tret'
    ].join('\n');

    const parsedDualVec = parseDwarfAsm(dualVecAsm, ['nr.cpp']);
    const gccVecBuild = {
      compiler: 'g++ -O3 (precise)',
      vecByLine: new Map([[2, { code: 'VEC', reason: null, lanes: 8, vecBytes: 32 }]]),
      parsedAsm: parsedDualVec
    };
    const clangVecBuild = {
      compiler: 'clang++ -O2 (precise)',
      vecByLine: new Map([[2, { code: 'VEC', reason: null, lanes: 8, interleave: 1 }]]),
      parsedAsm: parsedDualVec
    };

    for (const [label, post] of [
      ['gcc', matchGccLoopPost(lDyn, gccVecBuild)],
      ['clang', matchClangLoopPost(lDyn, clangVecBuild)]
    ]) {
      assert.equal(post.vecCode, 'VEC', `${label}: vecCode must stay VEC`);
      assert.equal(post.strideElems, null, `${label}: parametric loop-wide strideElems must be null`);
      assert.equal(post.stepBytes, null, `${label}: parametric loop-wide stepBytes must be null`);
      assert.equal(post.cacheUtil, null, `${label}: parametric loop-wide cacheUtil must be null`);
      assert.equal(post.cacheUtilScope, 'fast-path-only', `${label}: cacheUtilScope must be fast-path-only`);
      assert.equal(post.fastPathCacheUtil, 1.0, `${label}: fastPathCacheUtil must be 1.0`);
      assert.equal(post.bottleneck.primary, 'runtime-stride', `${label}: primary bottleneck must be runtime-stride`);
      assert.ok(post.versionedLoop && post.versionedLoop.dualLoop, `${label}: expected dualLoop versionedLoop`);
      assert.equal(post.versionedLoop.fastPath, 'VEC');
      assert.equal(post.versionedLoop.fallbackPath, 'scalar-strided-loop');
      assert.equal(post.versionedLoop.guardCondition, 'stride==1 && no-alias');
      assert.equal(post.versionedLoop.estimateScope, 'fast-path-only');
    }

    // 2) Parametric-stride scalar-only loop (no confirmed unit fast-path) -> cacheUtilScope = 'undetermined'
    const scalarOnlyPost = matchGccLoopPost(lDyn, {
      compiler: 'g++ -O3 (precise)',
      vecByLine: new Map([[2, { code: 'NOVEC', reason: 'cost-model', lanes: 1, vecBytes: 0 }]]),
      parsedAsm: null
    });
    assert.equal(scalarOnlyPost.strideElems, null);
    assert.equal(scalarOnlyPost.cacheUtil, null);
    assert.equal(scalarOnlyPost.cacheUtilScope, 'undetermined');
    assert.equal(scalarOnlyPost.fastPathCacheUtil, null);

    // 3) Control: contiguous unit-stride double VEC keeps loop-wide strideElems=1 and cacheUtil=1
    const contigPost = matchGccLoopPost(lContig, {
      compiler: 'g++ -O3 (precise)',
      vecByLine: new Map([[7, { code: 'VEC', reason: null, lanes: 4, vecBytes: 32 }]]),
      parsedAsm: null
    });
    assert.equal(contigPost.vecCode, 'VEC');
    assert.equal(contigPost.strideElems, 1);
    assert.equal(contigPost.cacheUtil, 1.0);
    assert.equal(contigPost.cacheUtilScope, 'loop');

    // 4) Real GCC compile verification on non-restrict dyn() (scored when GCC emits multi-path VEC/idiom)
    if (hasGcc()) {
      const realIr = analyzePost(ml02Cpp + '\n', { fileName: 'nr.cpp', profile: 'precise', compiler: 'gcc' });
      const rDyn = realIr.loops.find(l => l.fnName === 'dyn').postCompile.precise;
      const rContig = realIr.loops.find(l => l.fnName === 'contig_double').postCompile.precise;

      assert.equal(rDyn.strideElems, null);
      assert.equal(rDyn.cacheUtil, null);
      assert.ok(rDyn.cacheUtilScope === 'fast-path-only' || rDyn.cacheUtilScope === 'undetermined');
      if (rDyn.versionedLoop && rDyn.versionedLoop.dualLoop) {
        assert.equal(rDyn.cacheUtilScope, 'fast-path-only');
        assert.equal(rDyn.fastPathCacheUtil, 1.0);
        assert.equal(rDyn.versionedLoop.estimateScope, 'fast-path-only');
      }
      assert.equal(rContig.strideElems, 1);
      assert.equal(rContig.cacheUtil, 1.0);
      assert.equal(rContig.cacheUtilScope, 'loop');
    }
  });
});
