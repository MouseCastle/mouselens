import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { describe, it } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { analyzePre, analyzePost, hasMsvc, resolveMsvcToolchain, hasNvcc, IR_SCHEMA_VERSION } from '../packages/core/index.mjs';
import { renderHoverSvg, renderHoverSvgDataUri } from '../packages/viz/micro-svg.mjs';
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

describe('mouselens core · Real MSVC POST adapter (base + complex CPU bottleneck)', () => {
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
    assert.equal(hasMsvc(), true);
    const tc = resolveMsvcToolchain();
    assert.ok(tc.version);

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

      // Extract with OS ZipFile to verify standard OPC/PKZIP CRC-32 compliance
      execFileSync('powershell', [
        '-NoProfile', '-Command',
        `Add-Type -AssemblyName System.IO.Compression.FileSystem; [System.IO.Compression.ZipFile]::ExtractToDirectory('${vsixPath.replace(/'/g, "''")}', '${unpackDir.replace(/'/g, "''")}')`
      ], { stdio: ['ignore', 'pipe', 'pipe'] });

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
