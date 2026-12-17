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
import { classifyMemoryAccessGeometry, collectCudaThreadAliases } from './affine-stride.mjs';

function stripCommentsPreserveLines(src) {
  const len = src.length;
  const parts = [];
  let segStart = 0;
  let i = 0;
  let inStr = null;
  while (i < len) {
    const ch = src[i];
    if (inStr) {
      if (ch === '\\' && i + 1 < len) { i += 2; continue; }
      if (ch === inStr) inStr = null;
      i++;
      continue;
    }
    if (ch === '"' || ch === "'") { inStr = ch; i++; continue; }
    if (ch === '/' && src[i + 1] === '/') {
      if (i > segStart) parts.push(src.slice(segStart, i));
      const cStart = i;
      while (i < len && src[i] !== '\n') i++;
      parts.push(' '.repeat(i - cStart));
      segStart = i;
      continue;
    }
    if (ch === '/' && src[i + 1] === '*') {
      if (i > segStart) parts.push(src.slice(segStart, i));
      i += 2;
      let mask = '  ';
      while (i < len && !(src[i] === '*' && src[i + 1] === '/')) {
        mask += src[i] === '\n' ? '\n' : ' ';
        i++;
      }
      if (i < len) { mask += '  '; i += 2; }
      parts.push(mask);
      segStart = i;
      continue;
    }
    i++;
  }
  if (segStart < len) parts.push(src.slice(segStart));
  return parts.length === 1 ? parts[0] : parts.join('');
}

/**
 * Line-preserving preprocessor branch balancer for `#if`/`#ifdef`/`#ifndef` -> `#elif`/`#else` -> `#endif`.
 * Keeps the first branch active and masks `{`/`}` characters inside `#elif`/`#else` branches
 * whenever either the first branch or an alternate branch has an unbalanced brace delta
 * (e.g. `#ifdef ARCH_A \n if (c1) { \n #else \n if (c2) { \n #endif`), preserving `\n` and offsets 1:1.
 */
function neutralizeAlternatePreprocessorBranches(cleanSrc) {
  if (!cleanSrc.includes('#')) return cleanSrc;
  const len = cleanSrc.length;
  const stack = [];
  const maskPositions = [];
  let lineStart = 0;

  while (lineStart < len) {
    let lineEnd = cleanSrc.indexOf('\n', lineStart);
    if (lineEnd === -1) lineEnd = len;

    let p = lineStart;
    while (p < lineEnd && (cleanSrc[p] === ' ' || cleanSrc[p] === '\t' || cleanSrc[p] === '\r')) p++;

    if (p < lineEnd && cleanSrc[p] === '#') {
      const dirText = cleanSrc.slice(p + 1, lineEnd).trimStart();
      if (/^(?:ifdef|ifndef|if)\b/.test(dirText)) {
        stack.push({
          inAlternate: false,
          firstDelta: 0,
          altDelta: 0,
          altBraceOffsets: []
        });
      } else if (/^(?:elif|else)\b/.test(dirText)) {
        if (stack.length > 0) {
          const top = stack[stack.length - 1];
          if (top.inAlternate && top.altDelta !== 0) {
            for (const off of top.altBraceOffsets) maskPositions.push(off);
            top.altBraceOffsets = [];
          }
          top.inAlternate = true;
          top.altDelta = 0;
        }
      } else if (/^endif\b/.test(dirText)) {
        if (stack.length > 0) {
          const top = stack.pop();
          if (top.firstDelta !== 0 || top.altDelta !== 0) {
            for (const off of top.altBraceOffsets) maskPositions.push(off);
          }
          if (stack.length > 0 && top.firstDelta !== 0) {
            const parent = stack[stack.length - 1];
            if (!parent.inAlternate) parent.firstDelta += top.firstDelta;
            else parent.altDelta += top.firstDelta;
          }
        }
      }
      // Skip backslash-continued macro lines so `#define FOO { \` doesn't perturb brace counts
      let curEnd = lineEnd;
      while (curEnd > lineStart && cleanSrc[curEnd - 1] === '\\' && curEnd < len) {
        const nextEnd = cleanSrc.indexOf('\n', curEnd + 1);
        curEnd = nextEnd === -1 ? len : nextEnd;
      }
      lineStart = curEnd + 1;
      continue;
    }

    if (stack.length > 0) {
      let inStr = null;
      let delta = 0;
      const lineBraces = [];
      for (let k = lineStart; k < lineEnd; k++) {
        const ch = cleanSrc[k];
        if (inStr) {
          if (ch === '\\' && k + 1 < lineEnd) { k++; continue; }
          if (ch === inStr) inStr = null;
          continue;
        }
        if (ch === '"' || ch === "'") { inStr = ch; continue; }
        if (ch === '{') { delta++; lineBraces.push(k); }
        else if (ch === '}') { delta--; lineBraces.push(k); }
      }
      if (lineBraces.length > 0) {
        const top = stack[stack.length - 1];
        if (!top.inAlternate) {
          top.firstDelta += delta;
        } else {
          top.altDelta += delta;
          if (top.firstDelta !== 0) {
            for (const off of lineBraces) maskPositions.push(off);
          } else {
            for (const off of lineBraces) top.altBraceOffsets.push(off);
          }
        }
      }
    }

    lineStart = lineEnd + 1;
  }

  // Handle any unclosed `#if/#else` gracefully
  while (stack.length > 0) {
    const top = stack.pop();
    if (top.firstDelta !== 0 || top.altDelta !== 0) {
      for (const off of top.altBraceOffsets) maskPositions.push(off);
    }
  }

  if (maskPositions.length === 0) return cleanSrc;
  maskPositions.sort((a, b) => a - b);
  const parts = [];
  let prev = 0;
  for (const off of maskPositions) {
    if (off < prev) continue;
    if (off > prev) parts.push(cleanSrc.slice(prev, off));
    parts.push(' ');
    prev = off + 1;
  }
  if (prev < len) parts.push(cleanSrc.slice(prev));
  return parts.join('');
}

function findMatchingBrace(text, openPos) {
  let depth = 0;
  let inStr = null;
  for (let i = openPos; i < text.length; i++) {
    const ch = text[i];
    if (inStr) {
      if (ch === '\\' && i + 1 < text.length) { i++; continue; }
      if (ch === inStr) inStr = null;
      continue;
    }
    if (ch === '"' || ch === "'") { inStr = ch; continue; }
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return text.length - 1;
}

function findMatchingParen(text, openPos) {
  let depth = 0;
  let inStr = null;
  for (let i = openPos; i < text.length; i++) {
    const ch = text[i];
    if (inStr) {
      if (ch === '\\' && i + 1 < text.length) { i++; continue; }
      if (ch === inStr) inStr = null;
      continue;
    }
    if (ch === '"' || ch === "'") { inStr = ch; continue; }
    if (ch === '(') depth++;
    else if (ch === ')') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return text.length - 1;
}

function buildLineStarts(text) {
  const starts = [0];
  for (let i = 0; i < text.length; i++) {
    if (text.charCodeAt(i) === 10) starts.push(i + 1);
  }
  return starts;
}

function lineAt(lineStarts, pos) {
  let lo = 0;
  let hi = lineStarts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (lineStarts[mid] <= pos) lo = mid;
    else hi = mid - 1;
  }
  return lo + 1;
}

function extractDebugPreprocessorRanges(rawLines) {
  const ranges = [];
  const stack = [];
  for (let i = 0; i < rawLines.length; i++) {
    const ln = i + 1;
    const t = rawLines[i].trim();
    if (!t.startsWith('#')) continue;
    const dir = t.slice(1).trimStart();
    if (/^(?:ifdef|ifndef|if)\b/.test(dir)) {
      const isDebug =
        /^ifdef\s+(?:DEBUG|_DEBUG)\b/.test(dir) ||
        /^ifndef\s+NDEBUG\b/.test(dir) ||
        /^if\s+defined\s*\(\s*(?:DEBUG|_DEBUG)\s*\)/.test(dir) ||
        /^if\s+!\s*defined\s*\(\s*NDEBUG\s*\)/.test(dir) ||
        /^if\s+0\b/.test(dir);
      const isNegDebug = /^ifdef\s+NDEBUG\b/.test(dir) || /^if\s+defined\s*\(\s*NDEBUG\s*\)/.test(dir);
      stack.push({ startLine: ln, isDebug, isNegDebug });
    } else if (/^else\b/.test(dir)) {
      if (stack.length > 0) {
        const top = stack[stack.length - 1];
        if (top.isDebug) ranges.push([top.startLine, ln]);
        top.isDebug = top.isNegDebug;
        top.isNegDebug = false;
        top.startLine = ln;
      }
    } else if (/^elif\b/.test(dir)) {
      if (stack.length > 0) {
        const top = stack[stack.length - 1];
        if (top.isDebug) ranges.push([top.startLine, ln]);
        top.isDebug = /^elif\s+defined\s*\(\s*(?:DEBUG|_DEBUG)\s*\)/.test(dir) || /^elif\s+!\s*defined\s*\(\s*NDEBUG\s*\)/.test(dir);
        top.startLine = ln;
      }
    } else if (/^endif\b/.test(dir)) {
      if (stack.length > 0) {
        const top = stack.pop();
        if (top.isDebug) ranges.push([top.startLine, ln]);
      }
    }
  }
  return ranges;
}

function isLineInRanges(ranges, line) {
  for (const [s, e] of ranges) {
    if (line >= s && line <= e) return true;
  }
  return false;
}

/**
 * Replaces every balanced `[...]` subscript expression (including nested & 2D/3D index math)
 * with `[]` in a single linear pass so subscript address arithmetic never counts as payload FLOPs.
 */
function stripBalancedBrackets(code) {
  const len = code.length;
  const parts = [];
  let segStart = 0;
  let i = 0;
  let inStr = null;
  while (i < len) {
    const ch = code[i];
    if (inStr) {
      if (ch === '\\' && i + 1 < len) { i += 2; continue; }
      if (ch === inStr) inStr = null;
      i++;
      continue;
    }
    if (ch === '"' || ch === "'") { inStr = ch; i++; continue; }
    if (ch === '[') {
      if (i > segStart) parts.push(code.slice(segStart, i));
      let depth = 1;
      let j = i + 1;
      let str2 = null;
      while (j < len && depth > 0) {
        const c2 = code[j];
        if (str2) {
          if (c2 === '\\' && j + 1 < len) { j += 2; continue; }
          if (c2 === str2) str2 = null;
          j++;
          continue;
        }
        if (c2 === '"' || c2 === "'") { str2 = c2; j++; continue; }
        if (c2 === '[') depth++;
        else if (c2 === ']') depth--;
        j++;
      }
      parts.push('[]');
      segStart = j;
      i = j;
      continue;
    }
    i++;
  }
  if (segStart < len) parts.push(code.slice(segStart));
  return parts.join('');
}

const OBS_IO_RE = /(?:\b(?:printf|fprintf|vprintf|snprintf|puts|fputs|fwrite|perror|std::cout|std::cerr|std::clog|std::println)\b|\b[A-Za-z_]\w*::(?:trace|debug|info|warn|error|fatal)\s*\(|\b(?:[A-Z][A-Z0-9_]*_(?:LOG|TRACE|ASSERT|CHECK)\w*|(?:LOG|TRACE|ASSERT|CHECK)_[A-Z0-9_]+)\b)/;
const OBS_GUARD_COND_RE = /(?:(?:^|[^A-Za-z0-9_])(?:[A-Za-z0-9_]*_)?(?:step|iter|frame|tick|epoch|batch|cnt|count|idx|seq|sample|call|id)\w*\s*(?:%\s*(?:\d+|[A-Za-z_]\w*)|&\s*(?:0x[0-9a-fA-F]+|\d+|[A-Za-z_]\w*))\s*\)?\s*==\s*0|\b(?:debug|dump|trace|logger|logging|log_(?:level|enabled|every|interval|file|dir|path|msg|out|stats|debug|info|warn|err|trace|dump|frame)|(?:enable|should|do|is|use)_log\w*|save_frame|record|verbose|unlikely|__builtin_expect|diag|snapshot|audit)\w*\b|\blog\b(?!\s*\())/i;

const CPP_NON_CALL_KEYWORDS = new Set([
  'if', 'for', 'while', 'switch', 'catch', 'return', 'sizeof', 'alignof',
  'decltype', 'typeof', 'noexcept', 'static_assert', 'defined',
  'static_cast', 'reinterpret_cast', 'const_cast', 'dynamic_cast'
]);
const CALL_SITE_RE = /\b([A-Za-z_]\w*)(?:\s*<[^>()]*>)?\s*\(/g;
const STD_MEM_COPY_CALL_RE = /^(?:std::)?(?:memcpy|memmove|memset|bzero|copy|copy_n|fill|fill_n)\s*\(/;
const STD_CONTAINER_PUSH_RE = /^[A-Za-z_]\w*(?:\[\]|(?:\.|->)[A-Za-z_]\w*)*(?:\.|->)(?:push_back|emplace_back)\s*\(/;

function stripOwnershipWrappers(str) {
  return str.replace(/\bstd::(?:move|forward(?:\s*<[^>()]*>)?|addressof)\s*(?=\()/g, '');
}

function hasAnyFunctionCall(str) {
  if (!str || !str.includes('(')) return false;
  CALL_SITE_RE.lastIndex = 0;
  let m;
  while ((m = CALL_SITE_RE.exec(str)) !== null) {
    if (!CPP_NON_CALL_KEYWORDS.has(m[1])) return true;
  }
  return false;
}

/**
 * Replaces unary pointer-offset dereferences (`*(dst + r * W + c)`, `*src++`) with `__DEREF__`
 * while preserving binary multiplication (`*(src + i) * 2.0f`, `(*a++) * (*b++)`).
 */
function stripPointerDerefs(stmt) {
  if (!stmt.includes('*')) return stmt;
  const len = stmt.length;
  const parts = [];
  let segStart = 0;
  let prevNonSpace = '';
  let i = 0;

  while (i < len) {
    const ch = stmt[i];
    if (ch === '*') {
      const isUnaryPos = prevNonSpace === '' || '=({,?:+-*/%&|^!~<>'.includes(prevNonSpace);
      if (isUnaryPos) {
        let j = i + 1;
        while (j < len && /\s/.test(stmt[j])) j++;
        if (stmt[j] === '(') {
          const close = findMatchingParen(stmt, j);
          const inner = stmt.slice(j + 1, close);
          if (!hasAnyFunctionCall(inner) && !/\d+\.\d|\d[eE][+-]?\d|\b\d+[fFdD]\b/.test(inner)) {
            if (i > segStart) parts.push(stmt.slice(segStart, i));
            parts.push('__DEREF__');
            segStart = close + 1;
            i = close + 1;
            prevNonSpace = '_';
            continue;
          }
        } else {
          const idM = stmt.slice(j).match(/^(?:(?:\+\+|--)\s*)?[A-Za-z_]\w*(?:\s*(?:\+\+|--))?/);
          if (idM) {
            if (i > segStart) parts.push(stmt.slice(segStart, i));
            parts.push('__DEREF__');
            segStart = j + idM[0].length;
            i = segStart;
            prevNonSpace = '_';
            continue;
          }
        }
      }
    }
    if (!/\s/.test(ch)) prevNonSpace = ch;
    i++;
  }
  if (segStart < len) parts.push(stmt.slice(segStart));
  return parts.length === 1 ? parts[0] : parts.join('');
}

/**
 * Separates payload arithmetic/reductions/atomics/calls from pure data movement using a closed
 * structural definition of `data-copy` (no open-ended math-function whitelist).
 */
function classifyLoopPayload(bodyCode, { hasAtomics = false, isCuda = false } = {}) {
  const hasObservabilityIo = OBS_IO_RE.test(bodyCode);
  if (hasAtomics) {
    return { isPureCopy: false, flopsPerIter: 1, hasObservabilityIo };
  }

  // Strip loop headers (`for (...)`, `while (...)`), strings, and balanced `[...]` index expressions
  let stripped = bodyCode
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/\b(?:for|while)\s*\([^)]*\)/g, ' ');
  stripped = stripBalancedBrackets(stripped);

  // Split into statements and drop pure address/index helper declarations
  const stmts = stripped.split(/[;{}]/).map(s => s.trim()).filter(Boolean);
  let flops = 0;
  let hasCopyOrMove = false;

  for (const rawStmt of stmts) {
    // Skip `if (...)` / `else` / `return` / `__shared__` / `__syncthreads`
    if (/^(?:else|return|break|continue|__syncthreads|__syncwarp|__shared__|extern\s+__shared__)\b/.test(rawStmt)) continue;
    // Skip CUDA thread index mapping lines (`int tx = threadIdx.x;`, `int tid = blockIdx.x * blockDim.x + threadIdx.x;`)
    if (isCuda && /\b(?:threadIdx|blockIdx|blockDim|gridDim)\.[xyz]\b/.test(rawStmt) && !/\[\]/.test(rawStmt)) continue;
    // Skip pointer-offset address setup lines (`const float* row = frame + r * pitch`)
    if (/^(?:const\s+)?(?:[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*\s*)+\*\s*(?:__restrict__?|restrict)?\s*[A-Za-z_]\w*\s*=/.test(rawStmt)) continue;
    // Skip pure integer index calculation declarations (`int idx = r * W + c`, `uint64_t off = ...`) when not touching arrays or calling functions
    if (/^(?:const\s+)?(?:unsigned\s+|signed\s+)?(?:long\s+long|int|size_t|ptrdiff_t|ssize_t|int\d*_t|uint\d*_t|long|short)\s+[A-Za-z_]\w*\s*=/.test(rawStmt) && !/\[\]/.test(rawStmt) && !hasAnyFunctionCall(stripOwnershipWrappers(rawStmt))) continue;
    // Skip `auto` index-temporary declarations (`auto idx = r * pitch + c;`) when free of calls/float literals and used for indexing
    const autoIdxM = rawStmt.match(/^(?:const\s+)?auto\s+([A-Za-z_]\w*)\s*=/);
    if (autoIdxM && !/\[\]/.test(rawStmt) && !hasAnyFunctionCall(stripOwnershipWrappers(rawStmt)) && !/\d+\.\d|\d[eE][+-]?\d|\b\d+[fFdD]\b/.test(rawStmt)) {
      const vName = autoIdxM[1];
      const looksLikeIdx = /^(?:idx|index|off|offset|pos|row|col|slot|base|stride|pitch|len|cnt|count|addr|ptr|dst|src|elem|byte|i|j|k|r|c)(?:_|\d|$)/i.test(vName);
      const usedInAddr = new RegExp(`(?:\\[[^\\]]*\\b${vName}\\b[^\\]]*\\]|[+-]\\s*${vName}\\b)`).test(bodyCode);
      if (looksLikeIdx || usedInAddr) continue;
    }

    // Strip C/C++ casts (`reinterpret_cast<...>`, `static_cast<...>`, C-style casts) and ownership wrappers (`std::move`, `std::forward`, `std::addressof`)
    let s = rawStmt
      .replace(/\b(?:reinterpret_cast|static_cast|const_cast|dynamic_cast)\s*<[^>]+>/g, ' ')
      .replace(/\(\s*(?:const\s+|volatile\s+)?(?:unsigned\s+|signed\s+)?(?:float|double|int|char|short|long|void|half|__half|__nv_bfloat16|uint\d+_t|int\d+_t|size_t|ptrdiff_t|float4|int4|uint4|half2)\s*\*?\s*\)/g, ' ')
      .replace(/\(\s*(?:const\s+|volatile\s+)?(?:unsigned\s+|signed\s+)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*\s*(?:\*+\s*)+\)/g, ' ');
    s = stripOwnershipWrappers(s).trim();

    // Remove leading `if (...)` condition prefix if inline (`if (idx < n) dst[] = src[]`)
    if (/^if\s*\(/.test(s)) {
      const open = s.indexOf('(');
      const close = findMatchingParen(s, open);
      const afterIf = s.slice(close + 1).trim();
      if (!afterIf) continue;
      s = afterIf;
    }

    // Normalize pointer-offset dereferences (`*(dst + r * W + c) = *(src + r * pitch + c)`, `*dst++ = *src++`)
    s = stripPointerDerefs(s);

    // Closed standard C/C++ memory-copy / fill primitives (`memcpy`, `memmove`, `memset`, `bzero`, `std::copy*`, `std::fill*`)
    if (STD_MEM_COPY_CALL_RE.test(s)) {
      const open = s.indexOf('(');
      const close = findMatchingParen(s, open);
      const args = s.slice(open + 1, close);
      const trailing = s.slice(close + 1).trim();
      hasCopyOrMove = true;
      if (!trailing && !hasAnyFunctionCall(args)) {
        continue;
      }
    }

    // Closed C++ container append primitives (`.push_back(x)`, `.emplace_back(x)` with call-free & operator-free argument)
    if (STD_CONTAINER_PUSH_RE.test(s)) {
      const open = s.indexOf('(');
      const close = findMatchingParen(s, open);
      const args = s.slice(open + 1, close).replace(/->|--|\+\+/g, ' ');
      const trailing = s.slice(close + 1).trim();
      hasCopyOrMove = true;
      const argHasBinOp = /[*\/%&|^]|(?:[A-Za-z0-9_)\]]\s*[+-]\s*[A-Za-z0-9_(])|\?[^:]+:/.test(args);
      if (!trailing && !hasAnyFunctionCall(args) && !argHasBinOp) {
        continue;
      }
    }

    // Any remaining function/method call is structurally compute (never assumed to be a 0-FLOP copy)
    if (hasAnyFunctionCall(s)) {
      flops += 1;
      continue;
    }

    // Compound arithmetic/bitwise assignment (`+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`)
    if (/(?:\+=|-=|\*=|\/=|%=|&=|\|=|\^=|<<=|>>=)/.test(s)) {
      flops += 1;
      continue;
    }

    // Inspect RHS of assignment `lhs = rhs`
    const eqIdx = s.indexOf('=');
    if (eqIdx !== -1 && s[eqIdx + 1] !== '=' && s[eqIdx - 1] !== '!' && s[eqIdx - 1] !== '<' && s[eqIdx - 1] !== '>') {
      const rhs = s.slice(eqIdx + 1).trim().replace(/->|--|\+\+/g, ' ');
      // Binary payload operators on RHS (excluding unary minus on literal like `-1` and `?:` ternary check)
      const hasBinOp = /[*\/%&|^]|(?:[A-Za-z0-9_)\]]\s*[+-]\s*[A-Za-z0-9_(])|\?[^:]+:/.test(rhs);
      if (hasBinOp) {
        flops += 1;
      } else {
        hasCopyOrMove = true;
      }
    }
  }

  const isPureCopy = flops === 0 && (hasCopyOrMove || !hasObservabilityIo);
  return { isPureCopy, flopsPerIter: flops, hasObservabilityIo };
}

/**
 * Checks whether `loopStartOffset` inside a function body is enclosed by an `if (...)` guard
 * matching periodic sampling (`step % N == 0`, `(id & mask) == 0`) or debug/dump/trace/log flags.
 */
function hasObservabilityEnclosingGuard(cleanSrc, fnOpenBrace, loopStartOffset) {
  const prefix = cleanSrc.slice(fnOpenBrace + 1, loopStartOffset);
  if (!prefix.includes('if')) return false;

  const openGuards = []; // stack of boolean (`true` if this `{` belongs to an observability `if`)
  let pendingIfObs = false;
  let i = 0;
  let inStr = null;

  while (i < prefix.length) {
    const ch = prefix[i];
    if (inStr) {
      if (ch === '\\' && i + 1 < prefix.length) { i += 2; continue; }
      if (ch === inStr) inStr = null;
      i++;
      continue;
    }
    if (ch === '"' || ch === "'") { inStr = ch; i++; continue; }

    if (ch === 'i' && prefix[i + 1] === 'f' && (i === 0 || !/[A-Za-z0-9_]/.test(prefix[i - 1])) && !/[A-Za-z0-9_]/.test(prefix[i + 2] || '')) {
      let p = i + 2;
      while (p < prefix.length && /\s/.test(prefix[p])) p++;
      if (prefix[p] === '(') {
        const close = findMatchingParen(prefix, p);
        const cond = prefix.slice(p + 1, close);
        pendingIfObs = pendingIfObs || OBS_GUARD_COND_RE.test(cond);
        i = close + 1;
        continue;
      }
    }

    if (ch === '{') {
      openGuards.push(pendingIfObs);
      pendingIfObs = false;
      i++;
      continue;
    }
    if (ch === '}') {
      if (openGuards.length > 0) openGuards.pop();
      pendingIfObs = false;
      i++;
      continue;
    }
    if (ch === ';') {
      pendingIfObs = false;
      i++;
      continue;
    }
    i++;
  }

  return pendingIfObs || openGuards.some(Boolean);
}

const INTENTIONAL_PRAGMA_RE = /(?:\/\/\s*mouselens:\s*(?:intentional|keep-stride)\b|\/\*\s*mouselens:\s*(?:intentional|keep-stride)\s*\*\/)/i;

function hasIntentionalPragma(rawLinesOrSrc, startLine, endLine) {
  const lines = Array.isArray(rawLinesOrSrc) ? rawLinesOrSrc : String(rawLinesOrSrc || '').split('\n');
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

const CONTROL_KEYWORDS = new Set([
  'if', 'for', 'while', 'switch', 'catch', 'else', 'return', 'do',
  'class', 'struct', 'namespace', 'union', 'enum', 'extern',
  'sizeof', 'decltype', 'alignas', 'static_assert', 'requires', 'try'
]);

function inferElemBytes(params = '') {
  if (/\bdouble\s*(?:\*|__restrict|restrict|&)/.test(params) || /\bdouble\s*\*/.test(params)) return 8;
  if (/\b(?:__half2?|half2?|__nv_bfloat162?|nv_bfloat162?|bfloat16|uint16_t|int16_t)\s*(?:\*|__restrict|restrict|&)/.test(params)) return 2;
  if (/\b(?:int8_t|uint8_t)\s*(?:\*|__restrict|restrict|&)/.test(params)) return 1;
  return 4;
}

function findMatchingParenBackward(text, closePos) {
  let depth = 0;
  for (let i = closePos; i >= 0; i--) {
    if (text[i] === ')') depth++;
    else if (text[i] === '(') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function findMatchingAngleBackward(text, closePos) {
  let depth = 0;
  for (let i = closePos; i >= 0; i--) {
    if (text[i] === '>') depth++;
    else if (text[i] === '<') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

/**
 * Strips C++ constructor member-initializer lists (`: m1(a), m2{0}`) and trailing qualifiers
 * (`const`, `noexcept(...)`, `override`, `final`, `-> Ret`) immediately before a function body `{`,
 * returning `{ paramClose, hasCtorInit }` (or `paramClose: -1` if `{` is not a function body).
 */
function locateParamCloseBeforeBrace(text, openBrace) {
  let p = openBrace - 1;
  while (p >= 0 && /\s/.test(text[p])) p--;
  if (p < 0) return { paramClose: -1, hasCtorInit: false };

  // Find candidate boundary back to `;` or previous block `{`/`}` (skipping small `;`-free `{0}` brace-initializers only)
  let bound = p;
  let pDepth = 0;
  const minBound = Math.max(0, openBrace - 2048);
  while (bound > minBound) {
    const ch = text[bound];
    if (ch === '}') {
      // Only step across `{...}` if it is a `;`-free brace-initializer like `member{0}`
      let scan = bound - 1;
      let d = 1;
      let hasSemi = false;
      while (scan >= minBound && d > 0) {
        if (text[scan] === '}') d++;
        else if (text[scan] === '{') d--;
        else if (text[scan] === ';') { hasSemi = true; break; }
        scan--;
      }
      if (d === 0 && !hasSemi) {
        bound = scan;
        continue;
      }
      break;
    }
    if (ch === '{') break;
    if (ch === ')') pDepth++;
    else if (ch === '(') {
      if (pDepth > 0) pDepth--;
    } else if (ch === ';' && pDepth === 0) {
      break;
    }
    bound--;
  }
  const seg = text.slice(bound, openBrace);
  let hasCtorInit = false;

  // Strip C++ constructor member-initializer list (`Foo(int a) : m1(a), m2{0} {`)
  // Scan backward outside parens/braces/angles for a single `:` (not `::`) preceded by `)` or `noexcept`
  {
    let dParen = 0, dBrace = 0, dAngle = 0;
    let ctorColon = -1;
    for (let i = seg.length - 1; i >= 0; i--) {
      const ch = seg[i];
      if (ch === ')') dParen++;
      else if (ch === '(') dParen = Math.max(0, dParen - 1);
      else if (ch === '}') dBrace++;
      else if (ch === '{') dBrace = Math.max(0, dBrace - 1);
      else if (ch === '>' && seg[i - 1] !== '-') dAngle++;
      else if (ch === '<') dAngle = Math.max(0, dAngle - 1);
      else if (ch === ':' && dParen === 0 && dBrace === 0 && dAngle === 0) {
        if (seg[i - 1] === ':' || seg[i + 1] === ':') {
          if (seg[i - 1] === ':') i--;
          continue;
        }
        // Verify single `:` is preceded by `)` or trailing `noexcept` (excludes `class Foo : public Bar {`)
        let prevIdx = bound + i - 1;
        while (prevIdx >= 0 && /\s/.test(text[prevIdx])) prevIdx--;
        if (prevIdx >= 0 && (text[prevIdx] === ')' || /\bnoexcept$/.test(text.slice(Math.max(0, prevIdx - 10), prevIdx + 1)))) {
          ctorColon = bound + i;
          break;
        }
      }
    }
    if (ctorColon !== -1) {
      hasCtorInit = true;
      p = ctorColon - 1;
      while (p >= 0 && /\s/.test(text[p])) p--;
    }
  }

  // Strip trailing return type `-> ...` if present outside parens
  if (!hasCtorInit) {
    let depthParen = 0;
    let depthAngle = 0;
    let arrowPos = -1;
    for (let i = seg.length - 1; i >= 1; i--) {
      const ch = seg[i];
      if (ch === ')') depthParen++;
      else if (ch === '(') depthParen = Math.max(0, depthParen - 1);
      else if (ch === '>' && seg[i - 1] !== '-') depthAngle++;
      else if (ch === '<') depthAngle = Math.max(0, depthAngle - 1);
      else if (depthParen === 0 && depthAngle === 0 && ch === '>' && seg[i - 1] === '-') {
        arrowPos = bound + i - 1;
        break;
      }
    }
    if (arrowPos !== -1) {
      p = arrowPos - 1;
      while (p >= 0 && /\s/.test(text[p])) p--;
    }
  }

  // Walk backward over trailing qualifiers (`const`, `noexcept`, `noexcept(...)`, `override`, `final`, `volatile`, `mutable`)
  for (let iter = 0; iter < 6; iter++) {
    while (p >= 0 && /\s/.test(text[p])) p--;
    if (p < 0) return { paramClose: -1, hasCtorInit };
    if (text[p] === ')') {
      // Check if this `)` belongs to `noexcept(...)` or `__launch_bounds__(...)`
      const open = findMatchingParenBackward(text, p);
      if (open < 0) return { paramClose: -1, hasCtorInit };
      const beforeParen = text.slice(Math.max(0, open - 24), open).trimEnd();
      if (/\b(?:noexcept|requires|__attribute__|__launch_bounds__)$/.test(beforeParen)) {
        p = open - 1;
        while (p >= 0 && /\s/.test(text[p])) p--;
        while (p >= 0 && /[A-Za-z0-9_]/.test(text[p])) p--;
        continue;
      }
      return { paramClose: p, hasCtorInit };
    }
    const wordEnd = p + 1;
    while (p >= 0 && /[A-Za-z0-9_]/.test(text[p])) p--;
    const word = text.slice(p + 1, wordEnd);
    if (/^(?:const|noexcept|override|final|volatile|mutable)$/.test(word)) {
      continue;
    }
    return { paramClose: -1, hasCtorInit };
  }
  return { paramClose: -1, hasCtorInit };
}

/**
 * Brace-balanced C++/CUDA function header scanner supporting arbitrary qualified/templated
 * return types (`at::Tensor`, `ggml_tensor*`, `absl::StatusOr<std::vector<float>>`,
 * `typename Traits::Out`), export macros (`TORCH_API`, `C10_HOST_DEVICE`, `__host__`,
 * `__device__`, `__global__`), constructors with member initializers, `operator()`,
 * multi-line `template <...>`, and nested namespace/class methods.
 */
function scanBraceBalancedFunctions(cleanSrc, rawSrc, lineStarts, { cudaOnly = false } = {}) {
  const fns = [];
  const len = cleanSrc.length;
  let i = 0;

  while (i < len) {
    // Skip preprocessor directive lines (`#define ...`, `#include ...`, `#pragma ...`)
    if (cleanSrc[i] === '#' && (i === 0 || cleanSrc[i - 1] === '\n')) {
      while (i < len) {
        if (cleanSrc[i] === '\n' && cleanSrc[i - 1] !== '\\') break;
        i++;
      }
      i++;
      continue;
    }

    if (cleanSrc[i] !== '{') {
      i++;
      continue;
    }

    const openBrace = i;
    // Check param close BEFORE `findMatchingBrace` so `namespace`/`class`/`struct`/`extern "C"` never trigger full-file scans!
    const { paramClose, hasCtorInit } = locateParamCloseBeforeBrace(cleanSrc, openBrace);
    if (paramClose < 0) {
      i = openBrace + 1;
      continue;
    }

    const paramOpen = findMatchingParenBackward(cleanSrc, paramClose);
    if (paramOpen < 0) {
      i = openBrace + 1;
      continue;
    }

    // Read function name (supporting `ns::Class::method`, `operator()`, and template specialization `fn<T>`)
    let nameEnd = paramOpen - 1;
    while (nameEnd >= 0 && /\s/.test(cleanSrc[nameEnd])) nameEnd--;

    let rawName = '';
    let nameStart = nameEnd;
    let isOperatorCall = false;

    // Recognize `operator()` / `ClassName::operator()`
    if (nameEnd >= 0 && cleanSrc[nameEnd] === ')') {
      const opParen = findMatchingParenBackward(cleanSrc, nameEnd);
      if (opParen > 0 && cleanSrc.slice(opParen + 1, nameEnd).trim() === '') {
        let opEnd = opParen - 1;
        while (opEnd >= 0 && /\s/.test(cleanSrc[opEnd])) opEnd--;
        let opStart = opEnd;
        while (opStart >= 0 && /[A-Za-z0-9_:]/.test(cleanSrc[opStart])) opStart--;
        opStart++;
        const opToken = cleanSrc.slice(opStart, opEnd + 1);
        if (opToken === 'operator' || opToken.endsWith('::operator')) {
          rawName = `${opToken}()`;
          nameStart = opStart;
          isOperatorCall = true;
        }
      }
    }

    if (!isOperatorCall) {
      if (nameEnd >= 0 && cleanSrc[nameEnd] === '>') {
        const angOpen = findMatchingAngleBackward(cleanSrc, nameEnd);
        if (angOpen > 0) {
          nameEnd = angOpen - 1;
          while (nameEnd >= 0 && /\s/.test(cleanSrc[nameEnd])) nameEnd--;
        }
      }
      nameStart = nameEnd;
      while (nameStart >= 0 && /[A-Za-z0-9_:]/.test(cleanSrc[nameStart])) nameStart--;
      nameStart++;
      rawName = cleanSrc.slice(nameStart, nameEnd + 1);
    }

    const shortName = rawName.includes('::') ? rawName.split('::').pop() : rawName;
    if (!rawName || (!isOperatorCall && (!/^[A-Za-z_]/.test(shortName) || CONTROL_KEYWORDS.has(shortName)))) {
      i = openBrace + 1;
      continue;
    }

    // Walk backward from `nameStart` to the start of the declaration (past `;`, `{`, `}`, or `#...` line)
    let declStart = nameStart;
    while (declStart > 0) {
      const ch = cleanSrc[declStart - 1];
      if (ch === ';' || ch === '{' || ch === '}') break;
      if (ch === '\n') {
        // Stop if previous line was a preprocessor directive
        const prevLineEnd = declStart - 1;
        let prevLineStart = prevLineEnd - 1;
        while (prevLineStart >= 0 && cleanSrc[prevLineStart] !== '\n') prevLineStart--;
        const prevLine = cleanSrc.slice(prevLineStart + 1, prevLineEnd).trim();
        if (prevLine.startsWith('#')) break;
      }
      declStart--;
    }
    while (declStart < nameStart && /\s/.test(cleanSrc[declStart])) declStart++;

    const headerPrefix = cleanSrc.slice(declStart, nameStart).trim();
    const fullHeader = cleanSrc.slice(declStart, openBrace).trim();

    // Detect out-of-line constructor (`Foo::Foo(...) {`) or member-initializer constructor (`Foo(...) : m(1) {`)
    const nameParts = rawName.split('::');
    const isOutOfLineCtor = nameParts.length >= 2 && nameParts[nameParts.length - 1] === nameParts[nameParts.length - 2];
    const isConstructor = hasCtorInit || isOutOfLineCtor;

    // Must have a return type token before `rawName` (unless verified constructor; filters bare macro calls like `DEF_FN(foo) {`)
    if ((!headerPrefix && !isConstructor) || /=$/.test(headerPrefix) || /\b(?:return|else)\b$/.test(headerPrefix)) {
      i = openBrace + 1;
      continue;
    }

    // Reject class/struct/enum/namespace definitions accidentally matched via macro parens
    if (/^\s*(?:class|struct|enum|union|namespace)\b/.test(headerPrefix)) {
      i = openBrace + 1;
      continue;
    }

    // Check CUDA qualifiers (standard `__device__` or generic uppercase `*_HOST_DEVICE` / `*_DEVICE` macro)
    const isGlobal = /\b__global__\b/.test(headerPrefix);
    const isDevice = !isGlobal && /(?:\b__device__\b|\b[A-Z][A-Z0-9_]*_(?:HOST_DEVICE|DEVICE)\b)/.test(headerPrefix);

    const closeBrace = findMatchingBrace(cleanSrc, openBrace);

    if (cudaOnly && !isGlobal && !isDevice) {
      // Skip regular host functions inside .cu files when scanning GPU kernels/device fns
      i = closeBrace + 1;
      continue;
    }

    const params = cleanSrc.slice(paramOpen + 1, paramClose);
    const fnStartLine = lineAt(lineStarts, declStart);
    const fnEndLine = lineAt(lineStarts, closeBrace);
    const elemBytes = inferElemBytes(params);
    const ptrCount = (params.match(/\*/g) || []).length;
    const restrictCount = (params.match(/(?:__restrict__\b|__restrict\b|restrict\b)/g) || []).length;

    fns.push({
      name: rawName,
      shortName,
      params,
      headerPrefix,
      fullHeader,
      cudaRole: isGlobal ? 'global' : (isDevice ? 'device' : null),
      startOffset: declStart,
      openBrace,
      closeBrace,
      fnLines: [fnStartLine, fnEndLine],
      elemBytes,
      restrict: ptrCount > 0 ? restrictCount >= ptrCount : true,
      snippet: rawSrc.slice(declStart, closeBrace + 1)
    });

    i = closeBrace + 1;
  }

  return fns;
}

function extractFunctions(cleanSrc, rawSrc, lineStarts) {
  return scanBraceBalancedFunctions(cleanSrc, rawSrc, lineStarts, { cudaOnly: false });
}

function extractLoopsInRange(cleanSrc, rawSrc, rawLines, lineStarts, debugRanges, rangeStart, rangeEnd, fnMeta, structSizes) {
  const loops = [];
  const loopRe = /\b(for|while)\s*\(/g;
  loopRe.lastIndex = rangeStart;
  let m;

  while ((m = loopRe.exec(cleanSrc)) !== null) {
    if (m.index >= rangeEnd) break;
    const loopKind = m[1];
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

    const startLine = lineAt(lineStarts, m.index);
    const endLine = lineAt(lineStarts, bodyEnd);
    const loopClean = cleanSrc.slice(m.index, bodyEnd + 1);
    const loopRaw = rawSrc.slice(m.index, bodyEnd + 1);

    // Only treat `while (...)` as a hardware loop when it contains array subscript indexing `arr[idx]`
    if (loopKind === 'while' && !/[A-Za-z_]\w*\s*\[[^\]]+\]/.test(loopClean)) {
      loopRe.lastIndex = bodyEnd + 1;
      continue;
    }

    // Drill down through nested `for` loops (2D & 3D nests like matmul i->j->k / i->k->j)
    let outerVar = null;
    const hv = loopKind === 'for'
      ? header.match(/(?:int|size_t|unsigned)?\s*([A-Za-z_]\w*)\s*=/)
      : header.match(/([A-Za-z_]\w*)\s*(?:<|<=|!=|>)/);
    if (hv) outerVar = hv[1];

    let nestDepth = 1;
    let activeVar = outerVar || 'i';
    const outerVars = [];
    let innerStartLine = startLine;
    let activeBody = loopClean;
    let innerHeader = header;
    const nestedForRe = /\bfor\s*\(([^)]+)\)/g;
    let nf;
    const innerSegment = cleanSrc.slice(parenClose + 1, bodyEnd);
    while ((nf = nestedForRe.exec(innerSegment)) !== null) {
      if (activeVar && !outerVars.includes(activeVar)) outerVars.push(activeVar);
      nestDepth++;
      const iv = nf[1].match(/(?:int|size_t|unsigned)?\s*([A-Za-z_]\w*)\s*=/);
      if (iv) activeVar = iv[1];
      innerHeader = nf[1].trim();
      const absInnerPos = parenClose + 1 + nf.index;
      innerStartLine = lineAt(lineStarts, absInnerPos);
      activeBody = cleanSrc.slice(absInnerPos, bodyEnd + 1);
    }
    const dims = nestDepth >= 2 ? 2 : 1;

    // Parse literal & affine runtime stride on the innermost induction variable `activeVar`
    let strideElems = 1;
    let layoutOrder = dims === 2 ? 'row' : 'linear';
    const stepRe = new RegExp(`\\b${activeVar}\\s*\\+=\\s*(\\d+)`);
    const mulRe = new RegExp(`\\[[^\\]]*\\b${activeVar}\\s*\\*\\s*(\\d+)`);
    const mulVarRe = new RegExp(`\\[[^\\]]*\\b${activeVar}\\s*\\*\\s*([A-Za-z_]\\w*)`);
    const stepM = activeBody.match(stepRe);
    const mulM = activeBody.match(mulRe);
    const mulVarM = activeBody.match(mulVarRe);

    const affine = classifyMemoryAccessGeometry(activeBody, {
      targetKind: 'cpu',
      activeVar,
      outerVars,
      loopHeader: innerHeader
    });

    if (mulM) {
      strideElems = Math.max(1, parseInt(mulM[1], 10));
    } else if (stepM) {
      strideElems = Math.max(1, parseInt(stepM[1], 10));
    } else if (affine.runtimeStrideKind === 'definite-strided' || (dims === 2 && mulVarM)) {
      // e.g. a[j * cols + i] or b[k * n + j] where inner var multiplies row stride -> col-major jump!
      layoutOrder = 'col';
      strideElems = 8; // Symbolic non-unit stride marker (row-width jump)
    }

    const runtimeStrideKind = (dims === 2 && layoutOrder === 'col' && affine.runtimeStrideKind === 'unit')
      ? 'definite-strided'
      : affine.runtimeStrideKind;
    const strideSymbol = affine.strideSymbol || (dims === 2 && layoutOrder === 'col' && mulVarM ? mulVarM[1] : null);
    const symbolicStride = Boolean((dims === 2 && layoutOrder === 'col') || affine.symbolicStride);
    const runtimeAlignContract = affine.runtimeAlignContract || null;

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
    const intentionalContract = hasIntentionalPragma(rawLines, startLine, endLine);
    const hasInPlaceDependence = dims >= 2 && Boolean(output && inputs.includes(output));
    const payload = classifyLoopPayload(activeBody, { hasAtomics: false, isCuda: false });
    const inDebugBlock = isLineInRanges(debugRanges, startLine);
    const hasObsGuard = hasObservabilityEnclosingGuard(cleanSrc, fnMeta.openBrace, m.index);
    const loopRole = (inDebugBlock || hasObsGuard || payload.hasObservabilityIo)
      ? 'observability-guarded'
      : (payload.isPureCopy ? 'data-copy' : 'compute');
    const phases = extractCpuLoopPhases(loopClean, startLine, innerStartLine, {
      layoutOrder,
      strideElems,
      intentionalContract: intentionalContract || loopRole === 'data-copy' || loopRole === 'observability-guarded',
      runtimeStrideKind,
      strideSymbol
    });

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
        loopRole,
        isPureCopy: payload.isPureCopy,
        flopsPerIter: payload.flopsPerIter,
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
        symbolicStride,
        strideSymbol,
        runtimeStrideKind,
        runtimeAlignContract,
        dependency,
        restrict: fnMeta.restrict,
        intentionalContract,
        hasInPlaceDependence
      }
    });

    // Advance past outer loop so nested inner loops belong to this entry instead of duplicating
    loopRe.lastIndex = bodyEnd + 1;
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
    if (ctx.runtimeStrideKind === 'parametric-stride' && /\[[^\]]+\]/.test(t)) {
      phases.push({
        line: ln,
        role: 'load',
        label: `load · ? runtime-stride (${ctx.strideSymbol || 's'})`,
        warn: false
      });
      continue;
    }
    if (ctx.runtimeStrideKind === 'indirect-gather' && /\[[^\]]+\]/.test(t)) {
      phases.push({
        line: ln,
        role: 'load',
        label: `load · ? runtime-gather (${ctx.strideSymbol || 'idx[..]'})`,
        warn: false
      });
      continue;
    }
    if (ctx.strideElems > 1 && /\[[^\]]+\]/.test(t)) {
      const sTag = ctx.runtimeStrideKind === 'definite-strided' && ctx.strideSymbol
        ? `s=${ctx.strideSymbol}`
        : `s${ctx.strideElems}`;
      phases.push({
        line: ln,
        role: 'load',
        label: ctx.intentionalContract ? `load · strided ${sTag} (intentional)` : `load · ⚠ strided ${sTag}`,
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
      const lineGeom = ctx.cudaAliases
        ? classifyMemoryAccessGeometry(t, {
          targetKind: 'gpu',
          cudaAliases: ctx.cudaAliases,
          excludeArrays: ctx.excludeArrays
        })
        : null;

      if (lineGeom && lineGeom.runtimeStrideKind === 'definite-strided') {
        const sym = lineGeom.strideSymbol || 'N';
        phases.push({
          line: ln,
          role: 'copy',
          label: ctx.intentionalContract ? `copy · strided s=${sym} (intentional)` : `copy · ⚠ uncoalesced s=${sym}`,
          warn: !ctx.intentionalContract
        });
        continue;
      }
      if (lineGeom && lineGeom.runtimeStrideKind === 'parametric-stride') {
        phases.push({
          line: ln,
          role: 'copy',
          label: `copy · ? runtime-stride (${lineGeom.strideSymbol || 's'})`,
          warn: false
        });
        continue;
      }
      if (lineGeom && lineGeom.runtimeStrideKind === 'indirect-gather') {
        phases.push({
          line: ln,
          role: 'copy',
          label: `copy · ? runtime-gather (${lineGeom.strideSymbol || 'idx[..]'})`,
          warn: false
        });
        continue;
      }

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

function detectDataDependentBranchInCuda(snippetClean, cudaAliases) {
  const indexVars = new Set([
    ...(cudaAliases?.laneVars || []),
    ...(cudaAliases?.uniformVars || []),
    'threadIdx.x', 'threadIdx.y', 'threadIdx.z', 'blockIdx.x', 'blockIdx.y', 'blockIdx.z',
    'blockDim.x', 'blockDim.y', 'blockDim.z', 'gridDim.x', 'gridDim.y', 'gridDim.z',
    'tid', 'idx', 'id', 'tx', 'ty', 'tz', 'bx', 'by', 'bz', 'gx', 'gy', 'row', 'col', 'i', 'j', 'k'
  ]);

  // Check `if (...)` statements in kernel body
  const ifRe = /\bif\s*\(/g;
  let m;
  while ((m = ifRe.exec(snippetClean)) !== null) {
    const open = snippetClean.indexOf('(', m.index);
    const close = findMatchingParen(snippetClean, open);
    const cond = snippetClean.slice(open + 1, close).trim();
    if (!cond) continue;
    // Skip explicit lane-ID divergence (`threadIdx.x & 1`, `threadIdx.x % 2`)
    if (/threadIdx\.[xyz]\s*(?:&\s*\d+|%\s*\d+)/.test(cond)) continue;
    // Array subscript or pointer dereference inside branch condition -> definite data-dependent branch!
    if (/\[[^\]]+\]/.test(cond) || /\*[A-Za-z_]\w*/.test(cond)) return true;
    // Pure thread/grid index bounds guard (`tid >= n`, `idx < n`, `gx < N && gy < M`, `row < M || col < N`)
    const clauses = cond.split(/&&|\|\|/).map(c => c.trim()).filter(Boolean);
    const allBoundsGuard = clauses.length > 0 && clauses.every(cl => {
      const bm = cl.match(/^!?\s*([A-Za-z_][\w.]*)\s*(?:<|<=|>|>=|==|!=)\s*([A-Za-z0-9_.*+\-\s()]+)$/);
      return Boolean(bm && indexVars.has(bm[1]));
    });
    if (allBoundsGuard) continue;
    // Non-index scalar condition (e.g. `if (val > 0.0f)`, `if (flag)`)
    if (/[A-Za-z_]\w*/.test(cond)) return true;
  }

  // Ternary operator `cond ? a : b` inside kernel body
  if (/\?[^:?\n]+:/.test(snippetClean)) return true;
  return false;
}

function hasSuspectFp64InCuda(snippetClean, params, elemBytes) {
  if (elemBytes >= 8 || /\bdouble\b/.test(params || '')) return false;
  // Strip preprocessor lines and string literals
  const code = snippetClean
    .split('\n')
    .filter(l => !l.trim().startsWith('#'))
    .join('\n')
    .replace(/"(?:\\.|[^"\\])*"/g, '""');
  // Unsuffixed decimal float literal (`1.0`, `0.5`, `1e-5`) without trailing `f`/`F`/`h`/`H`
  const unsuffixedLiteral = /(?:^|[^A-Za-z0-9_.])(?:\d+\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![fFhHuUlL\w])/;
  if (unsuffixedLiteral.test(code)) return true;
  // Double-precision math calls (`exp(`, `log(`, `sqrt(`, `sin(`, `cos(`) without `f` suffix / `__` intrinsic
  const fp64MathCall = /(?<![A-Za-z0-9_])(?:exp|log|log2|log10|sqrt|rsqrt|sin|cos|tan|tanh|pow)\s*\(/;
  return fp64MathCall.test(code);
}

export function parseCudaPreCompile(srcText, fileName = 'kernels.cu') {
  const raw = String(srcText || '').replace(/\r\n/g, '\n');
  const rawLines = raw.split('\n');
  const debugRanges = extractDebugPreprocessorRanges(rawLines);
  const clean = neutralizeAlternatePreprocessorBranches(stripCommentsPreserveLines(raw));
  const lineStarts = buildLineStarts(clean);
  const functions = [];
  const loops = [];

  const cudaFns = scanBraceBalancedFunctions(clean, raw, lineStarts, { cudaOnly: true });

  for (const fn of cudaFns) {
    const name = fn.name;
    const params = fn.params;
    const [startLine, endLine] = fn.fnLines;
    const snippetRaw = fn.snippet;
    const snippetClean = clean.slice(fn.startOffset, fn.closeBrace + 1);
    const elemBytes = fn.elemBytes;
    const cudaRole = fn.cudaRole || 'global';

    // Mechanical CUDA PRE facts
    const mulM = snippetClean.match(/\[\s*[A-Za-z_]\w*\s*\*\s*(\d+)\s*\]/);
    const literalStrideElems = mulM ? Math.max(1, parseInt(mulM[1], 10)) : 1;
    const laneLtM = snippetClean.match(/\bif\s*\([^)]*threadIdx\.x\s*<\s*(\d+)/);
    const hasExplicitLaneDiverge = /\bif\s*\([^)]*threadIdx\.[xyz]\s*(?:&\s*1|%\s*\d+)/.test(snippetClean)
      || Boolean(laneLtM && (parseInt(laneLtM[1], 10) % 32) !== 0);
    const hasWarpDivergence = hasExplicitLaneDiverge;
    const hasGlobalAtomics = /\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(/.test(snippetClean);

    // Production shared memory: extern __shared__, literal 2D [R][C], or symbolic/padded 2D [BM][BN + PAD]
    const isDynamicShared = /\bextern\s+__shared__\b/.test(snippetClean);
    const shDecl2d = snippetClean.match(/__shared__\s+(?:[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]/);
    const shDeclAny = snippetClean.match(/__shared__\s+(?:[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s+([A-Za-z_]\w*)\s*\[/);
    const sharedExclude = new Set();
    if (shDecl2d) sharedExclude.add(shDecl2d[1]);
    if (shDeclAny) sharedExclude.add(shDeclAny[1]);

    const cudaAliases = collectCudaThreadAliases(snippetClean);
    const hasDataDependentBranch = detectDataDependentBranchInCuda(snippetClean, cudaAliases);
    const affine = classifyMemoryAccessGeometry(snippetClean, {
      targetKind: 'gpu',
      cudaAliases,
      excludeArrays: sharedExclude.size > 0 ? sharedExclude : null
    });
    const strideElems = affine.runtimeStrideKind === 'definite-strided'
      ? Math.max(8, literalStrideElems)
      : Math.max(literalStrideElems, affine.literalStride || 1);
    const shColExpr = shDecl2d ? shDecl2d[3].trim() : '';
    const literalCols = /^\d+$/.test(shColExpr) ? parseInt(shColExpr, 10) : 0;
    const hasSymbolicPad = Boolean(
      shColExpr && (
        /\+\s*(?:1|PAD\w*|SKEW\w*)\s*$/i.test(shColExpr)
        || (shDecl2d && new RegExp(`\\b${shDecl2d[1]}\\s*\\[[^\\]]*\\^[^\\]]*\\]`).test(snippetClean))
      )
    );
    const sharedCols = literalCols;
    const hasColRead = shDecl2d
      ? new RegExp(`\\b${shDecl2d[1]}\\s*\\[\\s*t?x\\s*\\]\\s*\\[\\s*t?y\\s*\\]`).test(snippetClean)
      : false;
    const bankConflictWay = shDecl2d
      ? (hasSymbolicPad ? 1 : (literalCols > 0 && hasColRead ? gcd(literalCols, 32) : 1))
      : 1;

    const loopCountM = snippetClean.match(/\bfor\s*\([^;]*;\s*\w+\s*<\s*(\d+)/);
    const loopIters = loopCountM ? Math.max(1, parseInt(loopCountM[1], 10)) : 1;

    const ops = [];
    if (/\*/.test(snippetClean.replace(/\[[^\]]*\]/g, ''))) ops.push('mul');
    if (/\+[^+=]|\+=/.test(snippetClean.replace(/\+\+/g, ''))) ops.push('add');
    if (hasWarpDivergence) ops.push('branch');

    const hasShared = Boolean(shDecl2d || isDynamicShared);
    const effectiveStride = hasShared ? 1 : strideElems;
    const sourceHash = hashSource(snippetRaw);
    const intentionalContract = hasIntentionalPragma(rawLines, startLine, endLine);
    const hasSuspectFp64Literal = hasSuspectFp64InCuda(snippetClean, params, elemBytes);

    let sharedPadSafe = null;
    let sharedPadBlockReason = null;
    if (isDynamicShared && !shDecl2d) {
      sharedPadSafe = false;
      sharedPadBlockReason = 'dynamic extern __shared__ slice layout managed by launch smem bytes';
    } else if (shDecl2d) {
      ({ sharedPadSafe, sharedPadBlockReason } = checkSharedPadSafety(snippetClean, shDecl2d));
    }

    functions.push({
      name,
      cudaRole,
      fnLines: [startLine, endLine],
      sourceHash,
      restrict: true,
      elemBytes,
      snippet: snippetRaw
    });

    const phases = extractCudaPhases(snippetClean, startLine, {
      sharedName: shDecl2d ? shDecl2d[1] : null,
      bankConflictWay,
      intentionalContract,
      cudaAliases,
      excludeArrays: sharedExclude.size > 0 ? sharedExclude : null
    });

    const shape = isDynamicShared && !shDecl2d
      ? 'dynamic-shared'
      : (shDecl2d ? 'shared-tile' : (cudaRole === 'device' ? 'gpu-device' : 'gpu-map'));
    const cudaBody = snippetClean.slice(snippetClean.indexOf('{') + 1, snippetClean.lastIndexOf('}'));
    const payload = classifyLoopPayload(cudaBody, { hasAtomics: hasGlobalAtomics, isCuda: true });
    const inDebugBlock = isLineInRanges(debugRanges, startLine);
    const loopRole = (inDebugBlock || payload.hasObservabilityIo)
      ? 'observability-guarded'
      : ((payload.isPureCopy && shape !== 'shared-tile') ? 'data-copy' : 'compute');
    const layoutOrder = isDynamicShared && !shDecl2d
      ? 'dynamic-shared'
      : (shDecl2d
        ? (bankConflictWay > 1 ? `bank-${bankConflictWay}` : 'bank-padded')
        : (effectiveStride > 1 || affine.runtimeStrideKind === 'definite-strided'
          ? 'strided'
          : (affine.runtimeStrideKind === 'parametric-stride' || affine.runtimeStrideKind === 'indirect-gather'
            ? affine.runtimeStrideKind
            : 'coalesced')));

    loops.push({
      id: `${name}#L${startLine}`,
      fnName: name,
      targetKind: 'gpu',
      cudaRole,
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
        shape,
        loopRole,
        isPureCopy: payload.isPureCopy,
        flopsPerIter: payload.flopsPerIter,
        cudaRole,
        dims: shDecl2d ? 2 : 1,
        nestDepth: 1,
        layoutOrder,
        expr: cudaRole === 'device' ? `__device__ ${name}(...)` : `${name}<<<grid, block>>>`,
        inputs: [hasShared ? 'shared' : 'global'],
        output: 'out',
        ops,
        hasBranch: hasWarpDivergence,
        hasDataDependentBranch,
        hasGlobalAtomics,
        hasDynamicSmem: isDynamicShared,
        elemBytes,
        strideElems: effectiveStride,
        strideBytes: effectiveStride * elemBytes,
        symbolicStride: affine.symbolicStride,
        strideSymbol: affine.strideSymbol,
        runtimeStrideKind: affine.runtimeStrideKind,
        runtimeAlignContract: affine.runtimeAlignContract,
        dependency: 'none',
        restrict: true,
        sharedCols,
        bankConflictWay,
        sharedPadSafe,
        sharedPadBlockReason,
        intentionalContract,
        hasSuspectFp64Literal,
        loopIters
      }
    });
  }

  return { fileName, targetKind: 'gpu', functions, loops };
}

export function parsePreCompile(srcText, fileName = 'kernels.cpp') {
  if (detectTargetKind(srcText, fileName) === 'gpu') {
    return parseCudaPreCompile(srcText, fileName);
  }
  const raw = String(srcText || '').replace(/\r\n/g, '\n');
  const rawLines = raw.split('\n');
  const debugRanges = extractDebugPreprocessorRanges(rawLines);
  const clean = neutralizeAlternatePreprocessorBranches(stripCommentsPreserveLines(raw));
  const lineStarts = buildLineStarts(clean);
  const structSizes = extractStructSizes(clean);
  const fns = extractFunctions(clean, raw, lineStarts);
  const loops = [];

  for (const fn of fns) {
    const fnLoops = extractLoopsInRange(clean, raw, rawLines, lineStarts, debugRanges, fn.openBrace + 1, fn.closeBrace, fn, structSizes);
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
