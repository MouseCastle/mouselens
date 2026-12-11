/**
 * mouselens · Mechanical Pre-Compile C/C++ Loop Parser (Zero Compiler Invoked)
 * Extracts literal syntax facts for EVERY loop inside every function:
 *   - Multi-loop functions (1 function -> N independent loop entries)
 *   - 2D nested loops (row-major vs col-major indexing)
 *   - Compound expressions (FMA `*` + `+`, conditional branches `if`/`?:`)
 *   - Literal stride, element size, loop-carried dependency, and `__restrict` presence
 *
 * Strictly mechanical: NEVER speculates about compiler SIMD width.
 */
import { hashSource } from './ir.mjs';

function stripCommentsPreserveLines(src) {
  let out = '';
  let i = 0;
  let inStr = null;
  while (i < src.length) {
    const ch = src[i];
    const next = src[i + 1];
    if (inStr) {
      out += ch;
      if (ch === '\\' && i + 1 < src.length) { out += src[++i]; }
      else if (ch === inStr) inStr = null;
      i++;
      continue;
    }
    if (ch === '"' || ch === "'") { inStr = ch; out += ch; i++; continue; }
    if (ch === '/' && next === '/') {
      while (i < src.length && src[i] !== '\n') { out += ' '; i++; }
      continue;
    }
    if (ch === '/' && next === '*') {
      out += '  '; i += 2;
      while (i < src.length && !(src[i] === '*' && src[i + 1] === '/')) {
        out += src[i] === '\n' ? '\n' : ' ';
        i++;
      }
      if (i < src.length) { out += '  '; i += 2; }
      continue;
    }
    out += ch;
    i++;
  }
  return out;
}

function findMatchingBrace(text, openPos) {
  let depth = 0;
  for (let i = openPos; i < text.length; i++) {
    if (text[i] === '{') depth++;
    else if (text[i] === '}') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return text.length - 1;
}

function findMatchingParen(text, openPos) {
  let depth = 0;
  for (let i = openPos; i < text.length; i++) {
    if (text[i] === '(') depth++;
    else if (text[i] === ')') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return text.length - 1;
}

function lineAt(text, pos) {
  let line = 1;
  for (let i = 0; i < pos && i < text.length; i++) {
    if (text[i] === '\n') line++;
  }
  return line;
}

function extractFunctions(cleanSrc, rawSrc) {
  const fns = [];
  const fnRe = /(?:^|\n)\s*(?:static\s+|inline\s+)?(?:void|float|double|int|unsigned|size_t|int32_t|int64_t)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{/g;
  let m;
  while ((m = fnRe.exec(cleanSrc)) !== null) {
    const name = m[1];
    const params = m[2];
    const openBrace = fnRe.lastIndex - 1;
    const closeBrace = findMatchingBrace(cleanSrc, openBrace);
    const startOffset = m.index + (m[0].startsWith('\n') ? 1 : 0);
    const fnStartLine = lineAt(cleanSrc, startOffset);
    const fnEndLine = lineAt(cleanSrc, closeBrace);

    const elemBytes = /\bdouble\s*\*/.test(params) ? 8 : 4;
    const ptrCount = (params.match(/\*/g) || []).length;
    const restrictCount = (params.match(/(?:__restrict\b|restrict\b)/g) || []).length;

    fns.push({
      name,
      params,
      startOffset,
      openBrace,
      closeBrace,
      fnLines: [fnStartLine, fnEndLine],
      elemBytes,
      restrict: ptrCount > 0 ? restrictCount >= ptrCount : true,
      snippet: rawSrc.slice(startOffset, closeBrace + 1)
    });
    fnRe.lastIndex = closeBrace + 1;
  }
  return fns;
}

function extractLoopsInRange(cleanSrc, rawSrc, rangeStart, rangeEnd, fnMeta) {
  const loops = [];
  const forRe = /\bfor\s*\(/g;
  forRe.lastIndex = rangeStart;
  let m;

  while ((m = forRe.exec(cleanSrc)) !== null) {
    if (m.index >= rangeEnd) break;
    const parenOpen = cleanSrc.indexOf('(', m.index);
    const parenClose = findMatchingParen(cleanSrc, parenOpen);
    const header = cleanSrc.slice(parenOpen + 1, parenClose).trim();

    // Find loop body (brace block or single statement ending in ';')
    let p = parenClose + 1;
    while (p < rangeEnd && /\s/.test(cleanSrc[p])) p++;
    let bodyEnd = p;
    if (cleanSrc[p] === '{') {
      bodyEnd = findMatchingBrace(cleanSrc, p);
    } else {
      const semi = cleanSrc.indexOf(';', p);
      bodyEnd = semi !== -1 ? semi : rangeEnd - 1;
    }

    const startLine = lineAt(cleanSrc, m.index);
    const endLine = lineAt(cleanSrc, bodyEnd);
    const loopClean = cleanSrc.slice(m.index, bodyEnd + 1);
    const loopRaw = rawSrc.slice(m.index, bodyEnd + 1);

    // Check for nested inner `for` loop (2D access pattern)
    const innerFor = /\bfor\s*\(([^)]+)\)/.exec(cleanSrc.slice(parenClose + 1, bodyEnd));
    let outerVar = null;
    let innerVar = null;
    const hv = header.match(/(?:int|size_t|unsigned)?\s*([A-Za-z_]\w*)\s*=/);
    if (hv) outerVar = hv[1];

    let dims = 1;
    let activeVar = outerVar || 'i';
    let innerStartLine = startLine;
    let activeBody = loopClean;
    if (innerFor) {
      dims = 2;
      const iv = innerFor[1].match(/(?:int|size_t|unsigned)?\s*([A-Za-z_]\w*)\s*=/);
      if (iv) { innerVar = iv[1]; activeVar = innerVar; }
      innerStartLine = lineAt(cleanSrc, parenClose + 1 + innerFor.index);
      activeBody = cleanSrc.slice(parenClose + 1 + innerFor.index, bodyEnd + 1);
    }

    // Parse literal stride on the innermost induction variable `v`
    let strideElems = 1;
    let layoutOrder = dims === 2 ? 'row' : 'linear';
    const stepRe = new RegExp(`\\b${activeVar}\\s*\\+=\\s*(\\d+)`);
    const mulRe = new RegExp(`\\[[^\\]]*\\b${activeVar}\\s*\\*\\s*(\\d+)`);
    const mulVarRe = new RegExp(`\\[[^\\]]*\\b${activeVar}\\s*\\*\\s*([A-Za-z_]\\w*)`);
    const stepM = activeBody.match(stepRe);
    const mulM = activeBody.match(mulRe);
    const mulVarM = activeBody.match(mulVarRe);

    if (mulM) {
      strideElems = Math.max(1, parseInt(mulM[1], 10));
    } else if (stepM) {
      strideElems = Math.max(1, parseInt(stepM[1], 10));
    } else if (dims === 2 && mulVarM) {
      // e.g. a[j * cols + i] where inner var `j` multiplies row stride `cols` -> col-major!
      layoutOrder = 'col';
      strideElems = 8; // Symbolic non-unit stride marker (row-width jump)
    }

    // Extract array reads, writes, scalar reductions, ops, and branches
    const inputs = [];
    const seenIn = new Set();
    let output = '';
    let shape = 'unknown';
    let dependency = 'none';
    const ops = [];

    const hasBranch = /\bif\s*\(|\?[^:]+:/.test(activeBody);
    if (/\*/.test(activeBody.replace(/\[[^\]]*\]/g, ''))) ops.push('mul');
    if (/\+[^+=]|\+=/.test(activeBody.replace(/\+\+/g, ''))) ops.push('add');
    if (/(?<!-)-(?!-)/.test(activeBody.replace(/--/g, ''))) ops.push('sub');
    if (hasBranch) ops.push('branch');

    // Strip loop headers to inspect statements inside innermost body
    const bodyOnly = activeBody.replace(/\bfor\s*\([^)]*\)/g, '');
    const stmtLines = bodyOnly
      .split(/[;{}]/)
      .map(s => s.trim())
      .filter(s => s && !/^(?:if|else)\b/.test(s));

    for (const stmt of stmtLines) {
      const redM = stmt.match(/^([A-Za-z_]\w*)\s*([+\-*])=\s*(.+)$/);
      const arrAssignM = stmt.match(/^([A-Za-z_]\w*)\s*\[[^\]]+\]\s*=\s*(.+)$/);
      if (redM) {
        shape = 'reduce';
        output = redM[1];
        dependency = 'loop-carried';
        for (const am of redM[3].matchAll(/\b([A-Za-z_]\w*)\s*\[/g)) {
          if (!seenIn.has(am[1])) { seenIn.add(am[1]); inputs.push(am[1]); }
        }
      } else if (arrAssignM) {
        shape = 'map';
        output = arrAssignM[1];
        for (const am of arrAssignM[2].matchAll(/\b([A-Za-z_]\w*)\s*\[/g)) {
          if (!seenIn.has(am[1])) { seenIn.add(am[1]); inputs.push(am[1]); }
        }
      } else {
        // Intermediate local assignment (`float t = a[i] * w[i] + b[i]`)
        for (const am of stmt.matchAll(/\b([A-Za-z_]\w*)\s*\[/g)) {
          if (!seenIn.has(am[1])) { seenIn.add(am[1]); inputs.push(am[1]); }
        }
      }
    }

    const exprPreview = stmtLines.slice(-1)[0] || header;
    const loopIndex = loops.length;
    const id = `${fnMeta.name}#L${innerStartLine}`;

    loops.push({
      id,
      fnName: fnMeta.name,
      loopIndex,
      sourceHash: hashSource(fnMeta.snippet),
      loopHash: hashSource(loopRaw),
      source: {
        fnLines: fnMeta.fnLines,
        loopLines: [startLine, endLine],
        innerLoopLine: innerStartLine,
        snippet: loopRaw.trim()
      },
      preCompile: {
        shape,
        dims,
        layoutOrder,
        expr: exprPreview,
        inputs,
        output,
        ops: [...new Set(ops)],
        hasBranch,
        elemBytes: fnMeta.elemBytes,
        strideElems,
        strideBytes: strideElems * fnMeta.elemBytes,
        symbolicStride: dims === 2 && layoutOrder === 'col',
        dependency,
        restrict: fnMeta.restrict
      }
    });

    // Advance past outer loop so nested inner loops belong to this 2D entry instead of duplicating
    forRe.lastIndex = bodyEnd + 1;
  }

  return loops;
}

export function parsePreCompile(srcText, fileName = 'kernels.cpp') {
  const raw = String(srcText || '').replace(/\r\n/g, '\n');
  const clean = stripCommentsPreserveLines(raw);
  const fns = extractFunctions(clean, raw);
  const loops = [];

  for (const fn of fns) {
    const fnLoops = extractLoopsInRange(clean, raw, fn.openBrace + 1, fn.closeBrace, fn);
    loops.push(...fnLoops);
  }

  return {
    fileName,
    functions: fns.map(f => ({
      name: f.name,
      fnLines: f.fnLines,
      sourceHash: hashSource(f.snippet),
      restrict: f.restrict,
      elemBytes: f.elemBytes,
      snippet: f.snippet
    })),
    loops
  };
}
