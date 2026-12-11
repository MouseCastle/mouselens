import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { analyzePre, analyzePost, IR_SCHEMA_VERSION } from '../packages/core/index.mjs';
import { renderHoverSvg, renderHoverSvgDataUri } from '../packages/viz/micro-svg.mjs';
import { startServer } from '../packages/cli/mouselens.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const EXAMPLES_CPP = path.join(ROOT, 'examples', 'kernels.cpp');

describe('mouselens core · Mechanical PRE (AST) parser', () => {
  it('extracts multiple loops in one function, 2D row/col nested loops, and zero subjective lane guesses', () => {
    const src = fs.readFileSync(EXAMPLES_CPP, 'utf8');
    const pre = analyzePre(src, { fileName: 'kernels.cpp' });

    assert.equal(pre.schemaVersion, IR_SCHEMA_VERSION);
    assert.equal(pre.functions.length, 7);
    assert.equal(pre.loops.length, 8, 'Expected 8 loops across 7 functions (pipeline_multi_loop has 2)');

    // Multi-loop single function check
    const pipeLoops = pre.loops.filter(l => l.fnName === 'pipeline_multi_loop');
    assert.equal(pipeLoops.length, 2);
    assert.equal(pipeLoops[0].preCompile.shape, 'map');
    assert.deepEqual(pipeLoops[0].preCompile.inputs, ['a', 'w', 'b']);
    assert.equal(pipeLoops[0].preCompile.hasBranch, true);
    assert.equal(pipeLoops[1].preCompile.shape, 'reduce');
    assert.equal(pipeLoops[1].preCompile.output, 'total');

    // 2D nested loops: row-major vs col-major
    const rowLoop = pre.loops.find(l => l.fnName === 'matrix_row_major');
    const colLoop = pre.loops.find(l => l.fnName === 'matrix_col_major');
    assert.equal(rowLoop.preCompile.dims, 2);
    assert.equal(rowLoop.preCompile.layoutOrder, 'row');
    assert.equal(rowLoop.preCompile.strideElems, 1);
    assert.equal(colLoop.preCompile.dims, 2);
    assert.equal(colLoop.preCompile.layoutOrder, 'col');
    assert.ok(colLoop.preCompile.strideElems > 1);

    // Ensure zero subjective lane speculation exists in preCompile
    assert.equal('idealActiveLanes' in rowLoop.preCompile, false);
  });
});

describe('mouselens core · Real MSVC POST adapter (line-mapped per loop)', () => {
  it('compiles all 8 loops under /fp:precise and /fp:fast and maps each loop independently', () => {
    const src = fs.readFileSync(EXAMPLES_CPP, 'utf8');
    const ir = analyzePost(src, { fileName: 'kernels.cpp' });

    const byFn = fn => ir.loops.filter(l => l.fnName === fn);

    // 1. add_contiguous: 8x AVX2, zero alias guard
    const [contig] = byFn('add_contiguous');
    assert.equal(contig.postCompile.precise.vecCode, 'C5001');
    assert.equal(contig.postCompile.precise.lanes, 8);
    assert.equal(contig.postCompile.precise.guardBranches, 0);

    // 2. sum_strided: C5002:1203, 32B stride, 12.5% cache util
    const [strided] = byFn('sum_strided');
    assert.equal(strided.postCompile.precise.vecCode, 'C5002');
    assert.equal(strided.postCompile.precise.vecReason, '1203');
    assert.equal(strided.postCompile.precise.stepBytes, 32);
    assert.equal(strided.postCompile.precise.cacheUtil, 0.125);

    // 3. sum_fp_reduction: 1x under precise -> 8x under fast
    const [fpRed] = byFn('sum_fp_reduction');
    assert.equal(fpRed.postCompile.precise.vecCode, 'C5002');
    assert.equal(fpRed.postCompile.precise.vecReason, '1105');
    assert.equal(fpRed.postCompile.precise.lanes, 1);
    assert.equal(fpRed.postCompile.fast.vecCode, 'C5001');
    assert.equal(fpRed.postCompile.fast.lanes, 8);
    assert.equal(fpRed.postCompile.fast.hasHorizontalMerge, true);

    // 4. add_aliased: vectorized WITH runtime alias guards
    const [aliased] = byFn('add_aliased');
    assert.equal(aliased.postCompile.precise.lanes, 8);
    assert.ok(aliased.postCompile.precise.guardBranches >= 2);

    // 5. pipeline_multi_loop: Loop 0 (map) vectorized even in precise; Loop 1 (reduce) flips 1x -> 8x on fast!
    const [pipeMap, pipeRed] = byFn('pipeline_multi_loop');
    assert.equal(pipeMap.postCompile.precise.vecCode, 'C5001');
    assert.equal(pipeMap.postCompile.precise.lanes, 8);
    assert.equal(pipeRed.postCompile.precise.vecCode, 'C5002');
    assert.equal(pipeRed.postCompile.precise.lanes, 1);
    assert.equal(pipeRed.postCompile.fast.vecCode, 'C5001');
    assert.equal(pipeRed.postCompile.fast.lanes, 8);

    // 6. 2D row-major vectorizes under /fp:fast while col-major stays scalar
    const [row2d] = byFn('matrix_row_major');
    const [col2d] = byFn('matrix_col_major');
    assert.equal(row2d.postCompile.fast.vecCode, 'C5001');
    assert.equal(row2d.postCompile.fast.lanes, 8);
    assert.equal(col2d.postCompile.fast.vecCode, 'C5002');
    assert.equal(col2d.postCompile.fast.lanes, 1);
  });
});

describe('mouselens viz · Shared Canvas & Zero-JS Hover Animated SVG', () => {
  it('validates micro-scope.js syntax and emits clean SMIL-animated SVG Data URIs for PRE and POST', () => {
    const vizCode = fs.readFileSync(path.join(ROOT, 'packages', 'viz', 'micro-scope.js'), 'utf8');
    new vm.Script(vizCode);

    const preSvg = renderHoverSvg({
      pre: { shape: 'reduce', strideElems: 4, inputs: ['a'], output: 'acc' },
      post: null,
      dirty: true
    });
    assert.match(preSvg, /^<svg\b/);
    assert.match(preSvg, /width \? — compile to observe/);
    assert.equal(/<script/i.test(preSvg), false);

    const postUri = renderHoverSvgDataUri({
      pre: { shape: 'map', strideElems: 1, inputs: ['a', 'b'], output: 'out' },
      post: { lanes: 8, strideElems: 1, guardBranches: 0 },
      dirty: false
    });
    assert.ok(postUri.startsWith('data:image/svg+xml;base64,'));
    const decoded = Buffer.from(postUri.split(',')[1], 'base64').toString('utf8');
    assert.match(decoded, /<animate\b/);
    assert.equal(/<script/i.test(decoded), false);

    // 2D Hover Animated SVG (row-major vectorized vs col-major jump)
    const row2dSvg = renderHoverSvg({
      pre: { dims: 2, layoutOrder: 'row', shape: 'reduce', strideElems: 1, inputs: ['mat'], output: 'acc' },
      post: { lanes: 8, strideElems: 1, guardBranches: 0 },
      dirty: false
    });
    assert.match(row2dSvg, /4x8 · row-seq/);
    assert.match(row2dSvg, /attributeName="y"/);

    const col2dSvg = renderHoverSvg({
      pre: { dims: 2, layoutOrder: 'col', shape: 'reduce', strideElems: 8, inputs: ['mat'], output: 'acc' },
      post: { lanes: 1, strideElems: 8, guardBranches: 0 },
      dirty: false
    });
    assert.match(col2dSvg, /4x8 · col-jump/);
    assert.match(col2dSvg, /attributeName="x"/);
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

  it('validates VS Code extension manifest and extension.js syntax', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'packages', 'vscode', 'package.json'), 'utf8'));
    assert.equal(pkg.main, './src/extension.js');
    assert.ok(pkg.contributes.commands.some(c => c.command === 'mouselens.compileCurrent'));
    assert.ok(pkg.contributes.views['mouselens-container'].some(v => v.id === 'mouselens.scopeView'));

    const extSrc = fs.readFileSync(path.join(ROOT, 'packages', 'vscode', 'src', 'extension.js'), 'utf8');
    new vm.Script(extSrc);
  });
});
