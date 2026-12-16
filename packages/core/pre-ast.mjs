/**
 * mouselens · Mechanical Pre-Compile C/C++ & CUDA Parser (Zero Compiler Invoked)
 * Extracts literal syntax facts for EVERY loop (C/C++) or `__global__` kernel (CUDA):
 *   - Multi-loop functions (1 function -> N independent loop entries)
 *   - 2D/3D nested loops (drills down to deepest innermost loop; row-major vs col-major indexing)
 *   - AoS struct member access (`struct Particle { ... }; p[i].x`) -> literal struct stride
 *   - Compound expressions (FMA `*` + `+`, conditional branches `if`/`?:`)
 *   - CUDA `__global__` kernels: global stride, warp branch divergence, `__shared__` bank conflict geometry
 *
 * Strictly mechanical: NEVER speculates about compiler SIMD width.
 */
import { hashSource, detectTargetKind } from './ir.mjs';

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

const INTENTIONAL_PRAGMA_RE = /(?:\/\/\s*mouselens:\s*(?:intentional|keep-stride)\b|\/\*\s*mouselens:\s*(?:intentional|keep-stride)\s*\*\/)/i;

function hasIntentionalPragma(rawSrc, startLine, endLine) {
  const lines = String(rawSrc || '').split('\n');
  const from = Math.max(0, startLine - 2); // includes line immediately above loop/kernel header
  const to = Math.min(lines.length - 1, Math.max(startLine - 1, endLine - 1));
  for (let i = from; i <= to; i++) {
    if (INTENTIONAL_PRAGMA_RE.test(lines[i])) return true;
  }
  return false;
}

/**
 * Verifies whether padding a 2D `__shared__ T name[R][C]` -> `[R][C+1]` is mechanically safe:
 * safe ONLY if every occurrence of `name` outside the declaration is strictly a 2D subscript
 * `name[...][...]` without `&` address-of, pointer decay/cast, helper call, or `sizeof(name)`.
 */
function checkSharedPadSafety(snippetClean, shDecl) {
  if (!shDecl) return { sharedPadSafe: null, sharedPadBlockReason: null };
  const name = shDecl[1];
  const esc = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const bodyWithoutDecl = snippetClean.replace(shDecl[0], ' ');
  const blockReason = 'raw pointer / sizeof / helper reference depends on unpadded row stride';

  if (new RegExp(`\\bsizeof\\s*(?:\\(\\s*${esc}\\s*\\)|${esc}\\b)`).test(bodyWithoutDecl)) {
    return { sharedPadSafe: false, sharedPadBlockReason: blockReason };
  }

  const refRe = new RegExp(`\\b${esc}\\b`, 'g');
  let rm;
  while ((rm = refRe.exec(bodyWithoutDecl)) !== null) {
    // Reject `&name` (e.g. `&tile[0][0]`) or pointer-cast / decay / helper call
    const before = bodyWithoutDecl.slice(Math.max(0, rm.index - 16), rm.index);
    if (/&\s*$/.test(before)) {
      return { sharedPadSafe: false, sharedPadBlockReason: blockReason };
    }
    let p = rm.index + name.length;
    while (p < bodyWithoutDecl.length && /\s/.test(bodyWithoutDecl[p])) p++;
    if (bodyWithoutDecl[p] !== '[') {
      return { sharedPadSafe: false, sharedPadBlockReason: blockReason };
    }
    // Walk first `[...]`
    let depth = 0;
    while (p < bodyWithoutDecl.length) {
      if (bodyWithoutDecl[p] === '[') depth++;
      else if (bodyWithoutDecl[p] === ']') { depth--; if (depth === 0) { p++; break; } }
      p++;
    }
    while (p < bodyWithoutDecl.length && /\s/.test(bodyWithoutDecl[p])) p++;
    if (bodyWithoutDecl[p] !== '[') {
      return { sharedPadSafe: false, sharedPadBlockReason: blockReason };
    }
  }

  return { sharedPadSafe: true, sharedPadBlockReason: null };
}

function gcd(a, b) {
  return b === 0 ? a : gcd(b, a % b);
}

function extractStructSizes(cleanSrc) {
  const sizes = new Map();
  const re = /\bstruct\s+([A-Za-z_]\w*)\s*\{([^}]+)\}/g;
  let m;
  while ((m = re.exec(cleanSrc)) !== null) {
    const body = m[2];
    let bytes = 0;
    for (const stmt of body.split(';')) {
      const t = stmt.trim();
      if (!t) continue;
      const typeM = t.match(/^(?:const\s+)?(double|float|int64_t|uint64_t|int32_t|uint32_t|int|unsigned)\s+(.+)$/);
      if (!typeM) continue;
      const elemBytes = /^(?:double|int64_t|uint64_t)$/.test(typeM[1]) ? 8 : 4;
      const declCount = typeM[2].split(',').filter(x => x.trim()).length;
      bytes += elemBytes * declCount;
    }
    if (bytes > 0) sizes.set(m[1], bytes);
  }
  return sizes;
}

const CONTROL_KEYWORDS = new Set(['if', 'for', 'while', 'switch', 'catch', 'else', 'return', 'do', 'class', 'struct', 'namespace', 'union', 'enum']);

function inferElemBytes(params = '') {
  if (/\bdouble\s*(?:\*|__restrict|restrict)/.test(params) || /\bdouble\s*\*/.test(params)) return 8;
  if (/\b(?:__half|half|__nv_bfloat16|nv_bfloat16|uint16_t|int16_t)\s*\*/.test(params)) return 2;
  return 4;
}

function extractFunctions(cleanSrc, rawSrc) {
  const fns = [];
  const fnRe = /(?:^|\n)[ \t]*(?:\[\[[^\]]*\]\]\s*)*(?:template\s*<[^>]*>\s*)?(?:(?:static|inline|constexpr|virtual|explicit|__forceinline|__host__|__device__|extern\s+"C")\s+)*(?:auto|(?:const\s+)?(?:unsigned\s+)?(?:void|float|double|int|unsigned|size_t|int32_t|int64_t|uint32_t|uint64_t|bool|half|__half|__nv_bfloat16|T))\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*\(([^)]*)\)(?:\s*(?:const|noexcept(?:\([^)]*\))?|override|final))*(?:\s*->\s*[^\{;]+)?\s*\{/g;
  let m;
  while ((m = fnRe.exec(cleanSrc)) !== null) {
    const rawName = m[1];
    const shortName = rawName.includes('::') ? rawName.split('::').pop() : rawName;
    if (CONTROL_KEYWORDS.has(shortName)) continue;
    const params = m[2];
    const openBrace = fnRe.lastIndex - 1;
    const closeBrace = findMatchingBrace(cleanSrc, openBrace);
    const startOffset = m.index + (m[0].startsWith('\n') ? 1 : 0);
    const fnStartLine = lineAt(cleanSrc, startOffset);
    const fnEndLine = lineAt(cleanSrc, closeBrace);

    const elemBytes = inferElemBytes(params);
    const ptrCount = (params.match(/\*/g) || []).length;
    const restrictCount = (params.match(/(?:__restrict\b|restrict\b)/g) || []).length;

    fns.push({
      name: rawName,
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

function extractLoopsInRange(cleanSrc, rawSrc, rangeStart, rangeEnd, fnMeta, structSizes) {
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

    // Drill down through nested `for` loops (2D & 3D nests like matmul i->j->k / i->k->j)
    let outerVar = null;
    const hv = header.match(/(?:int|size_t|unsigned)?\s*([A-Za-z_]\w*)\s*=/);
    if (hv) outerVar = hv[1];

    let nestDepth = 1;
    let activeVar = outerVar || 'i';
    let innerStartLine = startLine;
    let activeBody = loopClean;
    const nestedForRe = /\bfor\s*\(([^)]+)\)/g;
    let nf;
    const innerSegment = cleanSrc.slice(parenClose + 1, bodyEnd);
    while ((nf = nestedForRe.exec(innerSegment)) !== null) {
      nestDepth++;
      const iv = nf[1].match(/(?:int|size_t|unsigned)?\s*([A-Za-z_]\w*)\s*=/);
      if (iv) activeVar = iv[1];
      const absInnerPos = parenClose + 1 + nf.index;
      innerStartLine = lineAt(cleanSrc, absInnerPos);
      activeBody = cleanSrc.slice(absInnerPos, bodyEnd + 1);
    }
    const dims = nestDepth >= 2 ? 2 : 1;

    // Parse literal stride on the innermost induction variable `activeVar`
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
      // e.g. a[j * cols + i] or b[k * n + j] where inner var multiplies row stride -> col-major jump!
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
      const arrUpdateM = stmt.match(/^([A-Za-z_]\w*)\s*\[[^\]]+\](?:\.[A-Za-z_]\w*)?\s*([+\-*]?)=\s*(.+)$/);
      if (redM) {
        shape = 'reduce';
        output = redM[1];
        dependency = 'loop-carried';
        for (const am of redM[3].matchAll(/\b([A-Za-z_]\w*)\s*\[/g)) {
          if (!seenIn.has(am[1])) { seenIn.add(am[1]); inputs.push(am[1]); }
        }
      } else if (arrUpdateM) {
        shape = 'map';
        output = arrUpdateM[1];
        for (const am of arrUpdateM[3].matchAll(/\b([A-Za-z_]\w*)\s*\[/g)) {
          if (!seenIn.has(am[1])) { seenIn.add(am[1]); inputs.push(am[1]); }
        }
      } else {
        for (const am of stmt.matchAll(/\b([A-Za-z_]\w*)\s*\[/g)) {
          if (!seenIn.has(am[1])) { seenIn.add(am[1]); inputs.push(am[1]); }
        }
      }
    }

    // Detect AoS struct member access (`p[i].x`) -> struct stride from struct definition
    let strideBytes = strideElems * fnMeta.elemBytes;
    const memberAccessRe = new RegExp(`\\b([A-Za-z_]\\w*)\\s*\\[\\s*${activeVar}\\s*\\]\\.([A-Za-z_]\\w*)`, 'g');
    for (const [sName, sBytes] of structSizes.entries()) {
      const hasStructParam = new RegExp(`\\b${sName}\\s*\\*`).test(fnMeta.params);
      if (hasStructParam && memberAccessRe.test(activeBody)) {
        memberAccessRe.lastIndex = 0;
        const fields = [];
        let mm;
        while ((mm = memberAccessRe.exec(activeBody)) !== null) {
          const ref = `${mm[1]}.${mm[2]}`;
          if (!fields.includes(ref)) fields.push(ref);
        }
        strideElems = Math.max(1, Math.round(sBytes / fnMeta.elemBytes));
        strideBytes = sBytes;
        layoutOrder = 'aos';
        shape = 'map';
        if (fields.length) {
          inputs.length = 0;
          inputs.push(...fields);
          output = fields[0];
        }
        break;
      }
    }

    const exprPreview = stmtLines.slice(-1)[0] || header;
    const loopIndex = loops.length;
    const id = `${fnMeta.name}#L${innerStartLine}`;
    const intentionalContract = hasIntentionalPragma(rawSrc, startLine, endLine);
    const hasInPlaceDependence = dims >= 2 && Boolean(output && inputs.includes(output));
    const phases = extractCpuLoopPhases(loopClean, startLine, innerStartLine, { layoutOrder, strideElems, intentionalContract });

    loops.push({
      id,
      fnName: fnMeta.name,
      targetKind: 'cpu',
      loopIndex,
      sourceHash: hashSource(fnMeta.snippet),
      loopHash: hashSource(loopRaw),
      source: {
        fnLines: fnMeta.fnLines,
        loopLines: [startLine, endLine],
        innerLoopLine: innerStartLine,
        snippet: loopRaw.trim()
      },
      phases,
      preCompile: {
        shape,
        dims,
        nestDepth,
        layoutOrder,
        expr: exprPreview,
        inputs,
        output,
        ops: [...new Set(ops)],
        hasBranch,
        elemBytes: fnMeta.elemBytes,
        strideElems,
        strideBytes,
        symbolicStride: dims === 2 && layoutOrder === 'col',
        dependency,
        restrict: fnMeta.restrict,
        intentionalContract,
        hasInPlaceDependence
      }
    });

    // Advance past outer loop so nested inner loops belong to this entry instead of duplicating
    forRe.lastIndex = bodyEnd + 1;
  }

  return loops;
}

function extractCpuLoopPhases(loopClean, startLine, innerStartLine, ctx) {
  const phases = [];
  const lines = loopClean.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const ln = startLine + i;
    if (ln <= innerStartLine) continue;
    const t = lines[i].trim();
    if (!t || t === '{' || t === '}' || t === 'else' || t === 'else {' || t.startsWith('#')) continue;

    if (/\bif\s*\(|\?[^:]+:/.test(t)) {
      phases.push({ line: ln, role: 'branch', label: 'branch · cond', warn: false });
      continue;
    }
    if (ctx.layoutOrder === 'aos' && /\[\s*[A-Za-z_]\w*\s*\]\.[A-Za-z_]\w*/.test(t)) {
      phases.push({
        line: ln,
        role: 'load',
        label: ctx.intentionalContract ? `load · AoS s${ctx.strideElems} (intentional)` : `load · ⚠ AoS s${ctx.strideElems}`,
        warn: !ctx.intentionalContract
      });
      continue;
    }
    if (ctx.strideElems > 1 && /\[[^\]]+\]/.test(t)) {
      phases.push({
        line: ln,
        role: 'load',
        label: ctx.intentionalContract ? `load · strided s${ctx.strideElems} (intentional)` : `load · ⚠ strided s${ctx.strideElems}`,
        warn: !ctx.intentionalContract
      });
      continue;
    }
    if (/^[A-Za-z_]\w*\s*(?:\+=|-=|\*=)/.test(t)) {
      phases.push({ line: ln, role: 'reduce', label: 'reduce · accum', warn: false });
      continue;
    }
    if (/\[[^\]]+\]\s*=/.test(t)) {
      const hasMul = /\*/.test(t.replace(/\[[^\]]*\]/g, ''));
      const hasAdd = /[+-]/.test(t.replace(/\[[^\]]*\]/g, ''));
      if (hasMul && hasAdd) {
        phases.push({ line: ln, role: 'compute', label: 'compute · FMA', warn: false });
      } else if (hasMul || hasAdd) {
        phases.push({ line: ln, role: 'compute', label: 'compute · arith', warn: false });
      } else {
        phases.push({ line: ln, role: 'copy', label: 'copy · contig', warn: false });
      }
      continue;
    }
    if (/\[[^\]]+\]/.test(t) && /=/.test(t)) {
      phases.push({ line: ln, role: 'load', label: 'load · contig', warn: false });
    }
  }
  return phases;
}

function extractCudaPhases(snippetClean, startLine, ctx) {
  const phases = [];
  const lines = snippetClean.split('\n');
  let inInnerLoopDepth = 0;

  for (let i = 0; i < lines.length; i++) {
    const ln = startLine + i;
    if (ln === startLine) continue;
    const t = lines[i].trim();
    if (!t || t === '{' || t === '}' || t === 'else' || t === 'else {' || t.startsWith('#')) {
      if (t === '}' && inInnerLoopDepth > 0) inInnerLoopDepth--;
      continue;
    }

    if (/\b__shared__\b/.test(t)) {
      const arr2d = t.match(/__shared__\s+(float|double|int|half|__half|__nv_bfloat16|nv_bfloat16)\s+[A-Za-z_]\w*\s*\[\s*(\d+)\s*\]\s*\[\s*(\d+)\s*\]/);
      const arr1d = !arr2d && t.match(/__shared__\s+(float|double|int|half|__half|__nv_bfloat16|nv_bfloat16)\s+[A-Za-z_]\w*\s*\[\s*(\d+)\s*\]/);
      let info = 'smem';
      const typeBytes = tp => (tp === 'double' ? 8 : (/half|bfloat16/.test(tp) ? 2 : 4));
      if (arr2d) {
        const eb = typeBytes(arr2d[1]);
        const bytes = parseInt(arr2d[2], 10) * parseInt(arr2d[3], 10) * eb;
        const sizeStr = bytes >= 1024 ? `${(bytes / 1024).toFixed(bytes % 1024 === 0 ? 0 : 1)}KB` : `${bytes}B`;
        info = `${sizeStr} (${arr2d[2]}×${arr2d[3]})`;
      } else if (arr1d) {
        const eb = typeBytes(arr1d[1]);
        const bytes = parseInt(arr1d[2], 10) * eb;
        info = bytes >= 1024 ? `${(bytes / 1024).toFixed(1)}KB` : `${bytes}B`;
      }
      phases.push({ line: ln, role: 'shared', label: `shared · ${info}`, warn: false });
      continue;
    }

    if (/\b__syncthreads\s*\(/.test(t)) {
      phases.push({ line: ln, role: 'sync', label: 'sync · block barrier', warn: false });
      continue;
    }
    if (/\b__syncwarp\s*\(/.test(t)) {
      phases.push({ line: ln, role: 'sync', label: 'sync · warp barrier', warn: false });
      continue;
    }

    if (/\bif\s*\([^)]*threadIdx\.[xyz]\s*(?:&\s*1|%\s*2)/.test(t)) {
      phases.push({ line: ln, role: 'branch', label: 'branch · ⚠ warp diverge (16/32w)', warn: true });
      continue;
    }

    // Skip simple bounds check `if (idx < n)` to keep inline view clean
    if (/^if\s*\(\s*[A-Za-z_]\w*\s*<\s*[A-Za-z0-9_]+\s*\)/.test(t)) {
      continue;
    }

    if (/\b(?:threadIdx|blockIdx|blockDim|gridDim)\.[xyz]\b/.test(t) && !/\[/.test(t)) {
      phases.push({ line: ln, role: 'index', label: 'index · thread map', warn: false });
      continue;
    }

    if (/\bfor\s*\(/.test(t)) {
      const itM = t.match(/\bfor\s*\([^;]*;\s*\w+\s*<\s*(\d+)/);
      const iters = itM ? `${itM[1]}× ` : '';
      phases.push({ line: ln, role: 'compute', label: `compute · ${iters}loop`, warn: false });
      if (t.includes('{')) inInnerLoopDepth++;
      continue;
    }

    // Skip repetitive scalar ops inside an already-labeled inner `for` loop
    if (inInnerLoopDepth > 0) {
      if (t.includes('}')) inInnerLoopDepth = Math.max(0, inInnerLoopDepth - 1);
      continue;
    }

    if (ctx.sharedName && new RegExp(`\\b${ctx.sharedName}\\s*\\[`).test(t)) {
      const isWriteToShared = new RegExp(`^${ctx.sharedName}\\s*\\[[^=]+\\]\\s*=`).test(t);
      if (isWriteToShared) {
        phases.push({ line: ln, role: 'copy', label: 'copy · gmem→smem · coalesced', warn: false });
      } else if (ctx.bankConflictWay > 1) {
        phases.push({ line: ln, role: 'compute', label: `compute · ⚠ smem ${ctx.bankConflictWay}-way conflict`, warn: true });
      } else {
        phases.push({ line: ln, role: 'compute', label: 'compute · smem 1-way (padded)', warn: false });
      }
      continue;
    }

    if (/\[[^\]]+\]/.test(t)) {
      const mulM = t.match(/\[\s*[A-Za-z_]\w*\s*\*\s*(\d+)\s*\]/);
      if (mulM && parseInt(mulM[1], 10) > 1) {
        phases.push({
          line: ln,
          role: 'copy',
          label: ctx.intentionalContract ? `copy · strided s${mulM[1]} (intentional)` : `copy · ⚠ uncoalesced s${mulM[1]}`,
          warn: !ctx.intentionalContract
        });
        continue;
      }
      const noIdx = t.replace(/\[[^\]]*\]/g, '');
      const hasArith = /[*\/]|\+[^+=]|-[^-=]/.test(noIdx);
      if (hasArith && /\[[^\]]+\]\s*=/.test(t)) {
        phases.push({ line: ln, role: 'compute', label: 'compute · gmem coalesced', warn: false });
      } else {
        phases.push({ line: ln, role: 'copy', label: 'copy · gmem coalesced', warn: false });
      }
    }
  }
  return phases;
}

export function parseCudaPreCompile(srcText, fileName = 'kernels.cu') {
  const raw = String(srcText || '').replace(/\r\n/g, '\n');
  const clean = stripCommentsPreserveLines(raw);
  const functions = [];
  const loops = [];

  const kRe = /(?:^|\n)[ \t]*(?:template\s*<[^>]*>\s*)?(?:extern\s+"C"\s+)?__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s+)?void\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{/g;
  let km;
  while ((km = kRe.exec(clean)) !== null) {
    const name = km[1];
    const params = km[2];
    const openBrace = kRe.lastIndex - 1;
    const closeBrace = findMatchingBrace(clean, openBrace);
    const startOffset = km.index + (km[0].startsWith('\n') ? 1 : 0);
    const startLine = lineAt(clean, startOffset);
    const endLine = lineAt(clean, closeBrace);
    const snippetRaw = raw.slice(startOffset, closeBrace + 1);
    const snippetClean = clean.slice(startOffset, closeBrace + 1);
    const elemBytes = inferElemBytes(params);

    // Mechanical CUDA PRE facts
    const mulM = snippetClean.match(/\[\s*[A-Za-z_]\w*\s*\*\s*(\d+)\s*\]/);
    const strideElems = mulM ? Math.max(1, parseInt(mulM[1], 10)) : 1;
    const hasWarpDivergence = /\bif\s*\([^)]*threadIdx\.[xyz]\s*(?:&\s*1|%\s*2)/.test(snippetClean);
    const shDecl = snippetClean.match(/__shared__\s+(?:float|double|int|half|__half|__nv_bfloat16|nv_bfloat16)\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*\[\s*(\d+)\s*\]/);
    const sharedCols = shDecl ? parseInt(shDecl[3], 10) : 0;
    const hasColRead = shDecl
      ? new RegExp(`\\b${shDecl[1]}\\s*\\[\\s*t?x\\s*\\]\\s*\\[\\s*t?y\\s*\\]`).test(snippetClean)
      : false;
    const bankConflictWay = (shDecl && hasColRead) ? gcd(sharedCols, 32) : 1;
    const loopCountM = snippetClean.match(/\bfor\s*\([^;]*;\s*\w+\s*<\s*(\d+)/);
    const loopIters = loopCountM ? Math.max(1, parseInt(loopCountM[1], 10)) : 1;

    const ops = [];
    if (/\*/.test(snippetClean.replace(/\[[^\]]*\]/g, ''))) ops.push('mul');
    if (/\+[^+=]|\+=/.test(snippetClean.replace(/\+\+/g, ''))) ops.push('add');
    if (hasWarpDivergence) ops.push('branch');

    const effectiveStride = shDecl ? 1 : strideElems;
    const sourceHash = hashSource(snippetRaw);
    const intentionalContract = hasIntentionalPragma(raw, startLine, endLine);
    const { sharedPadSafe, sharedPadBlockReason } = checkSharedPadSafety(snippetClean, shDecl);

    functions.push({
      name,
      fnLines: [startLine, endLine],
      sourceHash,
      restrict: true,
      elemBytes,
      snippet: snippetRaw
    });

    const phases = extractCudaPhases(snippetClean, startLine, {
      sharedName: shDecl ? shDecl[1] : null,
      bankConflictWay,
      intentionalContract
    });

    loops.push({
      id: `${name}#L${startLine}`,
      fnName: name,
      targetKind: 'gpu',
      loopIndex: 0,
      sourceHash,
      loopHash: sourceHash,
      source: {
        fnLines: [startLine, endLine],
        loopLines: [startLine, endLine],
        innerLoopLine: startLine,
        snippet: snippetRaw.trim()
      },
      phases,
      preCompile: {
        shape: shDecl ? 'shared-tile' : 'gpu-map',
        dims: shDecl ? 2 : 1,
        nestDepth: 1,
        layoutOrder: shDecl
          ? (bankConflictWay > 1 ? `bank-${bankConflictWay}` : 'bank-padded')
          : (effectiveStride > 1 ? 'strided' : 'coalesced'),
        expr: `${name}<<<grid, block>>>`,
        inputs: [shDecl ? 'shared' : 'global'],
        output: 'out',
        ops,
        hasBranch: hasWarpDivergence,
        elemBytes,
        strideElems: effectiveStride,
        strideBytes: effectiveStride * elemBytes,
        symbolicStride: false,
        dependency: 'none',
        restrict: true,
        sharedCols,
        bankConflictWay,
        sharedPadSafe,
        sharedPadBlockReason,
        intentionalContract,
        loopIters
      }
    });

    kRe.lastIndex = closeBrace + 1;
  }

  return { fileName, targetKind: 'gpu', functions, loops };
}

export function parsePreCompile(srcText, fileName = 'kernels.cpp') {
  if (detectTargetKind(srcText, fileName) === 'gpu') {
    return parseCudaPreCompile(srcText, fileName);
  }
  const raw = String(srcText || '').replace(/\r\n/g, '\n');
  const clean = stripCommentsPreserveLines(raw);
  const structSizes = extractStructSizes(clean);
  const fns = extractFunctions(clean, raw);
  const loops = [];

  for (const fn of fns) {
    const fnLoops = extractLoopsInRange(clean, raw, fn.openBrace + 1, fn.closeBrace, fn, structSizes);
    loops.push(...fnLoops);
  }

  return {
    fileName,
    targetKind: 'cpu',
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
