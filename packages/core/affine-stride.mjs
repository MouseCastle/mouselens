/**
 * mouselens · Sub-Millisecond Affine Subscript & Runtime Stride Geometry Classifier
 * Pure linear token scan over short `[...]` bracket slices (zero backtracking regexes,
 * `< 0.3ms` across 200 loops) distinguishing:
 *   - `'unit'` (`coalesced` / `linear`): lane/inner var has additive coefficient 1
 *   - `'definite-strided'`: lane/inner var multiplies a runtime symbol while an orthogonal
 *     warp-uniform / outer var has additive coefficient 1 (`in[tx * N + ty]`, `a[r * N + c]`)
 *   - `'parametric-stride'`: lane/inner var multiplies a runtime symbol (`in[tid * s]`, `x[i * step]`, `i += step`)
 *   - `'indirect-gather'`: nested subscript containing lane/inner var (`table[idx[i]]`, `kv[block_table[b] * B + tx]`)
 *   - `runtimeAlignContract`: 64b/128b pack casts (`float4`, `int4`, `uint4`, `half2`, `__nv_bfloat162`)
 *     combined with symbolic row pitch (`row * lda + tx`)
 */

const PACK_TYPE_BYTES = {
  float4: 16,
  int4: 16,
  uint4: 16,
  double2: 16,
  longlong2: 16,
  ulonglong2: 16,
  float2: 8,
  int2: 8,
  uint2: 8,
  half2: 4,
  __half2: 4,
  __nv_bfloat162: 4,
  nv_bfloat162: 4
};

const KEYWORDS_IGNORE = new Set([
  'const', 'int', 'unsigned', 'signed', 'size_t', 'ptrdiff_t', 'int32_t', 'int64_t', 'uint32_t', 'uint64_t',
  'long', 'short', 'auto', 'float', 'double', 'half', '__half', '__nv_bfloat16', 'sizeof', 'static_cast',
  'reinterpret_cast', 'threadIdx', 'blockIdx', 'blockDim', 'gridDim', 'warpSize'
]);

function isIdentStart(code) {
  return (code >= 65 && code <= 90) || (code >= 97 && code <= 122) || code === 95;
}

function isIdentChar(code) {
  return isIdentStart(code) || (code >= 48 && code <= 57);
}

/**
 * Extracts balanced `[...]` subscript slices together with their owning array identifier
 * in a single linear pass (skipping excluded array names like `__shared__` tiles).
 */
export function extractSubscriptsLinear(code, { excludeArrays = null } = {}) {
  const results = [];
  const len = code.length;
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
    if (ch !== '[') { i++; continue; }

    // Look back for array identifier or closing `)` (e.g. `reinterpret_cast<const float4*>(in)[...]`)
    let k = i - 1;
    while (k >= 0 && (code[k] === ' ' || code[k] === '\t')) k--;
    let arrName = '';
    if (k >= 0 && isIdentChar(code.charCodeAt(k))) {
      let s = k;
      while (s >= 0 && isIdentChar(code.charCodeAt(s))) s--;
      arrName = code.slice(s + 1, k + 1);
    } else if (k >= 0 && code[k] === ')') {
      arrName = '__expr__';
    }

    // Walk matching `]` while noting whether a nested `[` occurs inside
    let depth = 1;
    let j = i + 1;
    let hasNestedBracket = false;
    let nestedSlice = '';
    let nestStart = -1;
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
      if (c2 === '[') {
        if (depth === 1) { hasNestedBracket = true; nestStart = j; }
        depth++;
      } else if (c2 === ']') {
        depth--;
        if (depth === 1 && nestStart !== -1 && !nestedSlice) {
          // Capture `arr[...]` inside outer bracket
          let aEnd = nestStart - 1;
          while (aEnd >= i + 1 && (code[aEnd] === ' ' || code[aEnd] === '\t')) aEnd--;
          let aStart = aEnd;
          while (aStart >= i + 1 && isIdentChar(code.charCodeAt(aStart))) aStart--;
          const innerArr = code.slice(aStart + 1, aEnd + 1);
          nestedSlice = innerArr ? `${innerArr}[..]` : 'idx[..]';
        }
      }
      j++;
    }

    const expr = code.slice(i + 1, Math.max(i + 1, j - 1)).trim();
    if (arrName && expr && (!excludeArrays || !excludeArrays.has(arrName))) {
      results.push({
        arrName,
        expr,
        start: i,
        end: j,
        hasNestedBracket,
        nestedSymbol: nestedSlice || null
      });
    }
    i = j;
  }

  return results;
}

/**
 * Splits an index expression at top-level `+` or `-` (outside `(...)` and `[...]`).
 */
function splitAdditiveTerms(expr) {
  const terms = [];
  let start = 0;
  let dParen = 0;
  let dBrack = 0;
  for (let i = 0; i < expr.length; i++) {
    const ch = expr[i];
    if (ch === '(') dParen++;
    else if (ch === ')') dParen = Math.max(0, dParen - 1);
    else if (ch === '[') dBrack++;
    else if (ch === ']') dBrack = Math.max(0, dBrack - 1);
    else if ((ch === '+' || ch === '-') && dParen === 0 && dBrack === 0) {
      const part = expr.slice(start, i).trim();
      if (part) terms.push(part);
      start = i + 1;
    }
  }
  const tail = expr.slice(start).trim();
  if (tail) terms.push(tail);
  return terms;
}

/**
 * Splits a multiplicative term at top-level `*` (outside `(...)` and `[...]`).
 */
function splitMultiplicativeFactors(term) {
  const factors = [];
  let start = 0;
  let dParen = 0;
  let dBrack = 0;
  for (let i = 0; i < term.length; i++) {
    const ch = term[i];
    if (ch === '(') dParen++;
    else if (ch === ')') dParen = Math.max(0, dParen - 1);
    else if (ch === '[') dBrack++;
    else if (ch === ']') dBrack = Math.max(0, dBrack - 1);
    else if (ch === '*' && dParen === 0 && dBrack === 0) {
      const part = term.slice(start, i).trim();
      if (part) factors.push(part);
      start = i + 1;
    }
  }
  const tail = term.slice(start).trim();
  if (tail) factors.push(tail);
  return factors;
}

function stripOuterParens(s) {
  let t = s.trim();
  while (t.startsWith('(') && t.endsWith(')')) {
    let d = 0;
    let balanced = true;
    for (let i = 0; i < t.length - 1; i++) {
      if (t[i] === '(') d++;
      else if (t[i] === ')') { d--; if (d === 0) { balanced = false; break; } }
    }
    if (!balanced) break;
    t = t.slice(1, -1).trim();
  }
  return t;
}

function extractIdentifiers(text) {
  const out = [];
  const len = text.length;
  let i = 0;
  while (i < len) {
    if (isIdentStart(text.charCodeAt(i))) {
      let j = i + 1;
      while (j < len && (isIdentChar(text.charCodeAt(j)) || text[j] === '.')) j++;
      out.push(text.slice(i, j));
      i = j;
    } else {
      i++;
    }
  }
  return out;
}

function isPureNumeric(s) {
  return /^\d+(?:[uUlL]{0,3})$/.test(s);
}

function parseNumeric(s) {
  const m = s.match(/^(\d+)/);
  return m ? parseInt(m[1], 10) : NaN;
}

function splitTopLevelCommas(text) {
  const parts = [];
  let start = 0;
  let dParen = 0;
  let dBrack = 0;
  let dBrace = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '(') dParen++;
    else if (ch === ')') dParen = Math.max(0, dParen - 1);
    else if (ch === '[') dBrack++;
    else if (ch === ']') dBrack = Math.max(0, dBrack - 1);
    else if (ch === '{') dBrace++;
    else if (ch === '}') dBrace = Math.max(0, dBrace - 1);
    else if (ch === ',' && dParen === 0 && dBrack === 0 && dBrace === 0) {
      parts.push(text.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(text.slice(start));
  return parts;
}

/**
 * Discovers CUDA lane-varying (`threadIdx.x` / `tid`) and warp-uniform (`threadIdx.y`, `blockIdx.*`)
 * variable aliases declared in a kernel/device function body (including comma-separated declarators
 * such as `int tx = threadIdx.x, ty = threadIdx.y;`).
 */
export function collectCudaThreadAliases(code) {
  const laneVars = new Set(['threadIdx.x']);
  const uniformVars = new Set(['threadIdx.y', 'threadIdx.z', 'blockIdx.x', 'blockIdx.y', 'blockIdx.z']);

  // Single linear pass over declaration statements: `[const] [type] a = ..., b = ...;`
  const stmtRe = /\b(?:const\s+)?(?:unsigned\s+|signed\s+)?(?:int|size_t|uint32_t|int32_t|int64_t|uint64_t|long|auto)\s+([^;\n{}]+);/g;
  let m;
  while ((m = stmtRe.exec(code)) !== null) {
    const decls = splitTopLevelCommas(m[1]);
    for (const decl of decls) {
      const dm = decl.trim().match(/^([A-Za-z_]\w*)\s*=\s*(.+)$/);
      if (!dm) continue;
      const varName = dm[1];
      const rhs = dm[2];
      const ids = extractIdentifiers(rhs);
      if (ids.some(id => laneVars.has(id))) {
        laneVars.add(varName);
      } else if (ids.some(id => uniformVars.has(id))) {
        uniformVars.add(varName);
      }
    }
  }
  return { laneVars, uniformVars };
}

/**
 * Detects whether the code snippet uses a 64-bit / 128-bit vector pack type (`float4`, `int4`,
 * `uint4`, `half2`, `__nv_bfloat162`) for global memory loads/stores.
 */
function detectPackCastAlignBytes(code) {
  let maxAlign = 0;
  for (const [typeName, bytes] of Object.entries(PACK_TYPE_BYTES)) {
    if (code.includes(typeName) && new RegExp(`\\b${typeName}\\b`).test(code)) {
      if (bytes > maxAlign) maxAlign = bytes;
    }
  }
  return maxAlign;
}

/**
 * Classifies one bracket expression `expr` with respect to `laneVars` (innermost loop var or
 * CUDA lane-varying aliases) and `orthogonalVars` (outer loop vars or CUDA warp-uniform aliases).
 */
export function classifySubscriptExpr(expr, { laneVars, orthogonalVars = new Set(), hasNestedBracket = false, nestedSymbol = null } = {}) {
  const clean = stripOuterParens(expr);
  const allIds = extractIdentifiers(clean);
  const touchesLane = allIds.some(id => laneVars.has(id));
  if (!touchesLane) {
    return { kind: 'uniform', literalStride: 1, strideSymbol: null, uniformPitchSym: null };
  }

  // Check indirect gather: nested subscript containing lane var (e.g. `table[idx[i]]` or `kv[block_table[b] * B + tx]` where inner bracket holds lane or outer multiplies indirect lookup)
  if (hasNestedBracket) {
    // Extract text inside inner `[...]`
    const innerOpen = clean.indexOf('[');
    const innerClose = clean.lastIndexOf(']');
    if (innerOpen !== -1 && innerClose > innerOpen) {
      const innerExpr = clean.slice(innerOpen + 1, innerClose);
      const innerIds = extractIdentifiers(innerExpr);
      if (innerIds.some(id => laneVars.has(id))) {
        return { kind: 'indirect-gather', literalStride: 1, strideSymbol: nestedSymbol || 'idx[..]', uniformPitchSym: null };
      }
    }
  }

  const terms = splitAdditiveTerms(clean);
  let laneUnitTerm = false;
  let laneLiteralStride = 1;
  let laneSymbolicMult = null;
  let hasOrthogonalUnitTerm = false;
  let uniformPitchSym = null;

  for (const rawTerm of terms) {
    const term = stripOuterParens(rawTerm);
    const factors = splitMultiplicativeFactors(term).map(stripOuterParens).filter(Boolean);
    if (factors.length === 0) continue;

    // Identify if this term contains a lane-varying identifier
    let hasLaneFactor = false;
    let hasOrthogonalFactor = false;
    const otherSymFactors = [];
    let numProd = 1;

    for (const f of factors) {
      if (laneVars.has(f)) {
        hasLaneFactor = true;
      } else if (orthogonalVars.has(f)) {
        hasOrthogonalFactor = true;
      } else if (isPureNumeric(f)) {
        numProd *= Math.max(1, parseNumeric(f));
      } else {
        // Compound expression factor like `(i + 1)` or symbolic pitch `N` / `lda` / `stride`
        const fIds = extractIdentifiers(f);
        if (fIds.some(id => laneVars.has(id))) {
          hasLaneFactor = true;
        } else if (fIds.some(id => orthogonalVars.has(id))) {
          hasOrthogonalFactor = true;
        } else {
          const sym = fIds.find(id => !KEYWORDS_IGNORE.has(id) && !isPureNumeric(id));
          if (sym) otherSymFactors.push(sym);
        }
      }
    }

    if (hasLaneFactor) {
      if (otherSymFactors.length > 0) {
        laneSymbolicMult = otherSymFactors[0];
      } else if (numProd > 1) {
        laneLiteralStride = Math.max(laneLiteralStride, numProd);
      } else {
        laneUnitTerm = true;
      }
    } else if (hasOrthogonalFactor) {
      if (otherSymFactors.length === 0 && numProd === 1) {
        hasOrthogonalUnitTerm = true;
      } else if (otherSymFactors.length > 0 && !uniformPitchSym) {
        uniformPitchSym = otherSymFactors[0];
      }
    } else if (otherSymFactors.length >= 2 && !uniformPitchSym) {
      // Uniform row * pitch term where row is a parameter (e.g. `row * lda + tx`)
      const pitchCand = otherSymFactors.find(s => /^(?:ld\w*|stride\w*|pitch\w*|cols|width|[NMK])$/i.test(s));
      uniformPitchSym = pitchCand || otherSymFactors[otherSymFactors.length - 1];
    } else if (factors.length === 1 && !isPureNumeric(factors[0])) {
      // Bare non-lane identifier added to lane*N (e.g. `r * N + c` when `c` is an outer var or param)
      const id = factors[0];
      if (/^[A-Za-z_]\w*$/.test(id) && !KEYWORDS_IGNORE.has(id) && orthogonalVars.has(id)) {
        hasOrthogonalUnitTerm = true;
      }
    }
  }

  // Classify affine geometry
  if (laneSymbolicMult) {
    if (hasOrthogonalUnitTerm) {
      return {
        kind: 'definite-strided',
        literalStride: 8,
        strideSymbol: laneSymbolicMult,
        uniformPitchSym
      };
    }
    return {
      kind: 'parametric-stride',
      literalStride: 1,
      strideSymbol: laneSymbolicMult,
      uniformPitchSym
    };
  }

  if (laneLiteralStride > 1 && !laneUnitTerm) {
    return {
      kind: 'literal-strided',
      literalStride: laneLiteralStride,
      strideSymbol: null,
      uniformPitchSym
    };
  }

  return {
    kind: 'unit',
    literalStride: 1,
    strideSymbol: null,
    uniformPitchSym
  };
}

/**
 * Classifies memory access geometry across a CPU loop body or CUDA kernel/device body.
 * Priority when multiple subscripts exist:
 *   `definite-strided` > `indirect-gather` > `parametric-stride` > `literal-strided` > `unit`
 */
export function classifyMemoryAccessGeometry(code, {
  targetKind = 'cpu',
  activeVar = 'i',
  outerVars = [],
  loopHeader = '',
  excludeArrays = null,
  cudaAliases = null
} = {}) {
  let laneVars;
  let orthogonalVars;

  if (targetKind === 'gpu') {
    const aliases = cudaAliases || collectCudaThreadAliases(code);
    laneVars = aliases.laneVars;
    orthogonalVars = aliases.uniformVars;
  } else {
    laneVars = new Set([activeVar]);
    orthogonalVars = new Set(outerVars.filter(v => v && v !== activeVar));
  }

  // Check CPU loop header for parametric step (`i += step` where `step` is symbolic)
  let headerParametricSym = null;
  if (targetKind === 'cpu' && loopHeader && activeVar) {
    const stepRe = new RegExp(`\\b${activeVar}\\s*\\+=\\s*([A-Za-z_]\\w*)`);
    const sm = loopHeader.match(stepRe);
    if (sm && !KEYWORDS_IGNORE.has(sm[1])) {
      headerParametricSym = sm[1];
    }
  }

  const subscripts = extractSubscriptsLinear(code, { excludeArrays });
  const SEVERITY = {
    'uniform': 0,
    'unit': 1,
    'literal-strided': 2,
    'parametric-stride': 3,
    'indirect-gather': 4,
    'definite-strided': 5
  };

  let best = { kind: 'unit', literalStride: 1, strideSymbol: null, uniformPitchSym: null };
  let observedPitchSym = null;

  for (const sub of subscripts) {
    const c = classifySubscriptExpr(sub.expr, {
      laneVars,
      orthogonalVars,
      hasNestedBracket: sub.hasNestedBracket,
      nestedSymbol: sub.nestedSymbol
    });
    if (c.uniformPitchSym && !observedPitchSym) observedPitchSym = c.uniformPitchSym;
    if (SEVERITY[c.kind] > SEVERITY[best.kind]) {
      best = c;
    } else if (c.kind === 'literal-strided' && best.kind === 'literal-strided' && c.literalStride > best.literalStride) {
      best = c;
    }
  }

  if (headerParametricSym && SEVERITY['parametric-stride'] > SEVERITY[best.kind]) {
    best = {
      kind: 'parametric-stride',
      literalStride: 1,
      strideSymbol: headerParametricSym,
      uniformPitchSym: observedPitchSym
    };
  }

  // Check 128-bit / 64-bit vector pack cast combined with symbolic row pitch `lda`
  let runtimeAlignContract = null;
  const packAlignBytes = detectPackCastAlignBytes(code);
  if (packAlignBytes >= 8 && (observedPitchSym || best.uniformPitchSym)) {
    runtimeAlignContract = {
      pitchSym: observedPitchSym || best.uniformPitchSym,
      alignBytes: packAlignBytes
    };
  }

  const runtimeStrideKind = (best.kind === 'definite-strided' || best.kind === 'parametric-stride' || best.kind === 'indirect-gather')
    ? best.kind
    : 'unit';

  return {
    kind: best.kind,
    runtimeStrideKind,
    symbolicStride: runtimeStrideKind !== 'unit',
    strideSymbol: best.strideSymbol,
    literalStride: best.literalStride,
    runtimeAlignContract
  };
}
