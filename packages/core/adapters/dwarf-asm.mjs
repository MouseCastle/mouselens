/**
 * mouselens · DWARF `.file`/`.loc` Per-Loop Assembly Analyzer (Clang & GCC · x86_64 & ARM64 NEON)
 * - Parses DWARF v4 & v5 `.file` tables first so inlined system headers (`<vector>`, `<cmath>`)
 *   never collide with user source or header line numbers.
 * - Attributes instructions strictly to `[lStart, lEnd]` of the target file to compute loop-local
 *   `stackSpills`, `gatherScatterOps`, `arithIntensity`, `guardBranches`, and `{ srcLine, text }`.
 */
import path from 'node:path';

function normFile(p) {
  const s = String(p || '').replace(/\\/g, '/');
  if (!s) return '';
  return path.posix.normalize(s).toLowerCase();
}

export function matchesTargetFile(candidatePath, targetFile) {
  if (!targetFile) return true;
  if (Array.isArray(targetFile)) {
    return targetFile.length === 0 || targetFile.some(t => matchesTargetFile(candidatePath, t));
  }
  if (!candidatePath) return false;
  const cand = normFile(candidatePath);
  const targ = normFile(targetFile);
  if (cand === targ) return true;
  const targBase = path.basename(targ);
  const candBase = path.basename(cand);
  if (candBase !== targBase) return false;
  // If target includes parent dir segments, verify suffix when candidate also has path segments
  if (targ.includes('/') && cand.includes('/')) {
    return cand.endsWith('/' + targ) || targ.endsWith('/' + cand) || cand.endsWith(targ) || targ.endsWith(cand);
  }
  return true;
}

/**
 * Parses DWARF v4 (`.file 1 "foo.cpp"`), DWARF v5 (`.file 1 "/dir" "foo.cpp"`),
 * and Windows Clang CodeView (`.cv_file 1 "C:\\dir\\foo.cpp" ...`) file tables.
 */
export function parseDwarfFileTable(asmText) {
  const table = new Map();
  for (const raw of String(asmText || '').split(/\r?\n/)) {
    const t = raw.trim();
    if (!t.startsWith('.file') && !t.startsWith('.cv_file')) continue;
    // Windows Clang CodeView: .cv_file <id> "<path>" ["checksum" <kind>]
    const cv = t.match(/^\.cv_file\s+(\d+)\s+"([^"]+)"/);
    if (cv) {
      table.set(parseInt(cv[1], 10), cv[2].replace(/\\\\/g, '\\'));
      continue;
    }
    // DWARF v5: .file <id> "<dir>" "<file>" [md5 ...]
    const v5 = t.match(/^\.file\s+(\d+)\s+"([^"]*)"\s+"([^"]+)"/);
    if (v5) {
      const id = parseInt(v5[1], 10);
      const joined = v5[2] ? `${v5[2].replace(/\/$/, '')}/${v5[3]}` : v5[3];
      table.set(id, joined);
      continue;
    }
    // DWARF v4: .file <id> "<path>"
    const v4 = t.match(/^\.file\s+(\d+)\s+"([^"]+)"/);
    if (v4) {
      table.set(parseInt(v4[1], 10), v4[2]);
    }
  }
  return table;
}

export function findTargetFileIds(fileTable, targetFile) {
  if (!fileTable || fileTable.size === 0 || !targetFile) return null;
  const ids = new Set();
  for (const [id, fPath] of fileTable.entries()) {
    if (matchesTargetFile(fPath, targetFile)) ids.add(id);
  }
  return ids;
}

/**
 * Parses `.s` assembly into source-line attributed instructions filtered strictly to `targetFile`.
 */
export function parseDwarfAsm(asmText, targetFile = null) {
  const fileTable = parseDwarfFileTable(asmText);
  const targetIds = findTargetFileIds(fileTable, targetFile);
  const instructions = []; // { fileId, srcLine, text, isPrologue, rawComment }

  let curFileId = null;
  let curLine = null;
  let inFuncPrologue = false;
  let insnSinceLabel = 0;
  let curBlockId = 0;

  for (const raw of String(asmText || '').split(/\r?\n/)) {
    const t = raw.trim();
    if (!t) continue;

    // Function or basic-block label (`.LBB0_2:`, `.LBB1_6: # =>This Inner Loop Header`, `.L3:`, `fn_name:`)
    if (/^[A-Za-z_.$][\w.$@]*:(?:\s*(?:#|\/\/|;).*)?$/.test(t)) {
      curBlockId++;
      if (!t.startsWith('.L') && !t.startsWith('LBB')) {
        inFuncPrologue = true;
        insnSinceLabel = 0;
      }
      continue;
    }

    // DWARF `.loc <fileId> <line> [col]` OR Windows Clang CodeView `.cv_loc <funcId> <fileId> <line> [col]`
    const cvLocM = t.match(/^\.cv_loc\s+\d+\s+(\d+)\s+(\d+)(?:\s+\d+)?/);
    if (cvLocM) {
      curFileId = parseInt(cvLocM[1], 10);
      curLine = parseInt(cvLocM[2], 10);
      continue;
    }
    const locM = t.match(/^\.loc\s+(\d+)\s+(\d+)(?:\s+\d+)?/);
    if (locM) {
      curFileId = parseInt(locM[1], 10);
      curLine = parseInt(locM[2], 10);
      continue;
    }

    // Skip assembler directives and pure comments
    if (t.startsWith('.') || t.startsWith('#') || t.startsWith('//') || t.startsWith(';')) continue;

    insnSinceLabel++;
    if (insnSinceLabel > 8) inFuncPrologue = false;

    const belongs = targetIds === null
      ? (curLine !== null)
      : (curFileId !== null && targetIds.has(curFileId));

    if (!belongs || !curLine) continue;

    instructions.push({
      fileId: curFileId,
      srcLine: curLine,
      blockId: curBlockId,
      text: t,
      isPrologue: inFuncPrologue
    });
  }

  return { fileTable, targetIds, instructions };
}

function isVectorInsn(txt, op) {
  if (/\b%?zmm\d+\b/i.test(txt)) return true;
  if (/\b%?ymm\d+\b/i.test(txt)) return true;
  if (/\bv?(?:add|mul|sub|div|max|min|fmadd\d*|movu|mova)(?:ps|pd)\b/i.test(op) && /\b%?xmm\d+\b/i.test(txt)) return true;
  if (/\bv\d+\.(?:4s|2d|8h)\b/i.test(txt)) return true;
  return false;
}

function isScalarComputeOrMemInsn(txt, op) {
  if (/\bv?(?:add|mul|sub|div|max|min|fmadd\d*|mov)(?:ss|sd)\b/i.test(op)) return true;
  if (/^f(?:add|mul|sub|div|madd)$/.test(op) && /\b[sd]\d+\b/i.test(txt)) return true;
  if (/^(?:ldr|str)\b/i.test(op) && /\b[sdwx]\d+\b/i.test(txt)) return true;
  if (/^(?:movl|movq|addl|addq|imull|imulq)\b/i.test(op) && /\(%r|\(%e|\[r/i.test(txt)) return true;
  return false;
}

/**
 * Extracts loop-local mechanical metrics, `{ srcLine, text }` lines, and compiler
 * loop-versioning ("fake vectorization") dual-loop fallback metadata for `[lStart, lEnd]`.
 */
export function analyzeLoopDwarfAsm(parsedAsm, [lStart, lEnd], elemBytes = 4, { restrict = true } = {}) {
  if (!parsedAsm || !Array.isArray(parsedAsm.instructions) || parsedAsm.instructions.length === 0) {
    return null;
  }

  const loopInsns = [];
  let firstIdx = -1;
  let firstVecIdx = -1;
  const blockMap = new Map(); // blockId -> { insns, hasVec, hasIdiom, scalarComputeMemCount }
  const isIdiomCallInsn = (txt) => (
    /(?:^|\s)(?:call[ql]?|jmp|bl|b)\s+.*?\b(?:_?memcpy|__memcpy_chk|_?memmove|__memmove_chk)\b|\brep\s+movs[bwdq]\b/i.test(txt)
      ? 'memcpy'
      : (/(?:^|\s)(?:call[ql]?|jmp|bl|b)\s+.*?\b(?:_?memset|__memset_chk|_?bzero)\b|\brep\s+stos[bwdq]\b/i.test(txt)
        ? 'memset'
        : null)
  );

  for (let i = 0; i < parsedAsm.instructions.length; i++) {
    const insn = parsedAsm.instructions[i];
    if (insn.srcLine >= lStart && insn.srcLine <= lEnd) {
      if (firstIdx === -1) firstIdx = i;
      loopInsns.push(insn);
      const op = insn.text.split(/\s+/)[0].toLowerCase();
      const vec = isVectorInsn(insn.text, op);
      const idiomKind = isIdiomCallInsn(insn.text);
      if (vec && firstVecIdx === -1) firstVecIdx = i;
      const bid = insn.blockId ?? 0;
      if (!blockMap.has(bid)) {
        blockMap.set(bid, { insns: [], hasVec: false, hasIdiom: false, scalarComputeMemCount: 0 });
      }
      const blk = blockMap.get(bid);
      blk.insns.push(insn);
      if (vec) blk.hasVec = true;
      if (idiomKind) blk.hasIdiom = true;
      if (!vec && !idiomKind && isScalarComputeOrMemInsn(insn.text, op)) blk.scalarComputeMemCount++;
    }
  }

  if (loopInsns.length === 0) return null;

  // Count pre-loop alias/bounds guard branches and detect immediate trip-count threshold compare
  let guardBranches = 0;
  let minVectorTripCount = null;
  const guardAnchor = firstVecIdx !== -1 ? firstVecIdx : firstIdx;
  if (guardAnchor > 0) {
    const preStart = Math.max(0, guardAnchor - 24);
    for (let i = preStart; i < guardAnchor; i++) {
      const txt = parsedAsm.instructions[i].text;
      if (/^\s*(?:ja|jae|jb|jbe|b\.hi|b\.hs|b\.lo|b\.ls)\b/i.test(txt)) {
        guardBranches++;
      }
      const cmpM = txt.match(/^\s*cmp[lq]?\s+\$(\d+)\s*,/i)
        || txt.match(/^\s*cmp\s+[wx]\d+\s*,\s*#(\d+)/i)
        || txt.match(/^\s*cmp\s+(?:dword|qword)?[^,]+,\s*(\d+)\b/i);
      if (cmpM) {
        const imm = parseInt(cmpM[1], 10);
        if (imm >= 8 && imm <= 128) {
          minVectorTripCount = minVectorTripCount === null ? imm : Math.max(minVectorTripCount, imm);
        }
      }
    }
  }

  let hasZmm = false;
  let hasYmm = false;
  let hasPackedXmm = false;
  let hasNeonVec = false;
  let hasFma = false;
  let hasBranchlessMask = false;
  let stackSpills = 0;
  let gatherScatterOps = 0;
  let vecFlops = 0;
  let scalarFlops = 0;
  let memOps = 0;
  let depChain = 0;
  let detectedIdiom = null;
  let firstIdiomLoopIdx = -1;

  for (let li = 0; li < loopInsns.length; li++) {
    const insn = loopInsns[li];
    const txt = insn.text;
    const op = txt.split(/\s+/)[0].toLowerCase();

    if (!detectedIdiom) {
      const idiomKind = isIdiomCallInsn(txt);
      if (idiomKind) {
        detectedIdiom = idiomKind;
        firstIdiomLoopIdx = li;
      }
    }

    if (/\b%?zmm\d+\b/i.test(txt)) hasZmm = true;
    else if (/\b%?ymm\d+\b/i.test(txt)) hasYmm = true;
    else if (/\bv?(?:add|mul|sub|div|max|min|fmadd\d*|movu|mova)(?:ps|pd)\b/i.test(op) && /\b%?xmm\d+\b/i.test(txt)) hasPackedXmm = true;
    else if (/\bv\d+\.(?:4s|2d|8h)\b/i.test(txt)) hasNeonVec = true;

    // FP ops (x86 AVX/AVX2/AVX-512 & ARM NEON)
    if (/\bv?fmadd\d*(?:ps|pd)\b|\bfmla\b/i.test(op)) {
      hasFma = true;
      const w = hasZmm ? (64 / elemBytes) : (hasYmm ? (32 / elemBytes) : (16 / elemBytes));
      vecFlops += w * 2;
    } else if (/\bv?(?:add|mul|sub|div|max|min)(?:ps|pd)\b/i.test(op)) {
      const w = /\b%?zmm\d+\b/i.test(txt) ? (64 / elemBytes) : (/\b%?ymm\d+\b/i.test(txt) ? (32 / elemBytes) : (16 / elemBytes));
      vecFlops += w;
    } else if (/\bf(?:add|mul|sub|div|max|min)\b/i.test(op) && /\bv\d+\.(?:4s|2d)\b/i.test(txt)) {
      const w = /\.2d\b/i.test(txt) ? 2 : 4;
      vecFlops += w;
    } else if (/\bv?fmadd\d*(?:ss|sd)\b|\bfmadd\b/i.test(op)) {
      hasFma = true;
      scalarFlops += 2;
    } else if (/\bv?(?:add|mul|sub|div|max|min)(?:ss|sd)\b/i.test(op) || (/^f(?:add|mul|sub|div)$/.test(op) && /\b[sd]\d+\b/i.test(txt))) {
      scalarFlops += 1;
      if (/\b(?:add|mul)(?:ss|sd)\b/i.test(op)) depChain++;
    }

    // Gather / scatter / shuffle / deinterleave tax (x86 & ARM NEON)
    if (
      /^(?:v?gather\w*|v?scatter\w*|v?insertps|v?extractps|v?perm\w*|v?unpck\w*|v?shufp[sd]|v?insertf128|v?extractf128|v?inserti128|v?extracti128)$/i.test(op) ||
      /^(?:ld[234]|st[234]|tbl|tbx|uzp[12]|zip[12]|trn[12])$/i.test(op)
    ) {
      gatherScatterOps++;
    }

    // Branchless predication
    if (/^(?:v?cmp\w*|v?blend\w*|v?maxp[sd]|v?minp[sd]|cmov\w*|csel|fcsel|bsl|bit|bif)$/i.test(op)) {
      hasBranchlessMask = true;
    }

    // Loop-local stack spill/reload ONLY (exclude function prologue push/sub)
    const isStackComment = /#\s*\d+-byte\s+(?:Folded\s+)?(?:Spill|Reload)/i.test(txt);
    const isStackMem = !insn.isPrologue && !/^(?:push|pop|sub|add|lea|stp|ldp)\b/i.test(op)
      && (/\(%rsp\)|\[rsp\b|\[sp,\s*#/i.test(txt));
    if (isStackComment || isStackMem) {
      stackSpills++;
    } else if (/\(%r|\(%e|\[r|\[x\d+|\[w\d+/i.test(txt) && !/^(?:lea|cmp|test|nop)\b/i.test(op)) {
      memOps++;
    }
  }

  const regBits = hasZmm ? 512 : (hasYmm ? 256 : ((hasPackedXmm || hasNeonVec) ? 128 : (elemBytes * 8)));
  const observedLanes = Math.max(1, Math.round(regBits / (elemBytes * 8)));
  const libcCopyIdiom = (observedLanes === 1 && !hasZmm && !hasYmm && !hasPackedXmm && !hasNeonVec) ? detectedIdiom : null;
  const totalFlops = vecFlops + scalarFlops;
  const memBytes = Math.max(elemBytes, memOps * (observedLanes * elemBytes));
  const arithIntensity = Number((totalFlops / Math.max(1, memBytes)).toFixed(3));

  // Detect dual-loop compiler versioning ("fake vectorization" OR conditional memcpy/memset + scalar fallback)
  let hasVecBlock = false;
  let hasIdiomBlock = false;
  let hasScalarFallbackBlock = false;
  for (const blk of blockMap.values()) {
    if (blk.hasVec) hasVecBlock = true;
    if (blk.hasIdiom) hasIdiomBlock = true;
    if (!blk.hasVec && !blk.hasIdiom && blk.insns.length >= 3 && blk.scalarComputeMemCount >= 2) {
      hasScalarFallbackBlock = true;
    }
  }

  let hasStrideOneGuard = false;
  const hasDualVec = Boolean(
    observedLanes > 1 &&
    hasVecBlock &&
    hasScalarFallbackBlock &&
    (guardBranches >= 1 || !restrict || (minVectorTripCount !== null && minVectorTripCount >= observedLanes * 2))
  );
  let idiomGuardBranches = 0;
  if ((libcCopyIdiom && hasIdiomBlock && hasScalarFallbackBlock) || hasDualVec) {
    const scanStart = Math.max(0, firstIdx - 12);
    const anchorAbsIdx = firstIdiomLoopIdx !== -1
      ? parsedAsm.instructions.indexOf(loopInsns[firstIdiomLoopIdx])
      : (firstVecIdx !== -1 ? firstVecIdx : firstIdx);
    const scanEnd = Math.max(anchorAbsIdx, firstIdx + Math.min(loopInsns.length, 16));
    for (let i = scanStart; i < scanEnd && i < parsedAsm.instructions.length; i++) {
      const txt = parsedAsm.instructions[i].text;
      if (
        /^\s*cmp[lq]?\s+\$1\s*,/i.test(txt) ||
        /^\s*cmp\s+[wx]\d+\s*,\s*#1\b/i.test(txt) ||
        /^\s*cmp\s+(?:dword|qword)?[^,]+,\s*1\b/i.test(txt)
      ) {
        hasStrideOneGuard = true;
      }
      if (/^\s*(?:je|jne|jz|jnz|ja|jae|jb|jbe|b\.eq|b\.ne|cbz|cbnz)\b/i.test(txt)) {
        idiomGuardBranches++;
      }
    }
    if (libcCopyIdiom && hasIdiomBlock && hasScalarFallbackBlock) {
      if (idiomGuardBranches === 0) idiomGuardBranches = 1;
      guardBranches = Math.max(guardBranches, idiomGuardBranches);
    } else if (hasStrideOneGuard) {
      guardBranches = Math.max(guardBranches, 1);
    }
  }

  const hasConditionalIdiom = Boolean(libcCopyIdiom && hasIdiomBlock && hasScalarFallbackBlock);

  const versionedLoop = hasConditionalIdiom
    ? {
      dualLoop: true,
      conditionalIdiom: libcCopyIdiom,
      fastPath: `IDIOMS:${libcCopyIdiom}`,
      fallbackPath: 'scalar-loop',
      guardCondition: hasStrideOneGuard ? 'stride==1' : 'runtime-guard',
      minVectorTripCount: minVectorTripCount || null,
      aliasGuarded: guardBranches >= 2
    }
    : hasDualVec
      ? {
        dualLoop: true,
        minVectorTripCount: minVectorTripCount || observedLanes,
        aliasGuarded: guardBranches >= 2,
        ...(hasStrideOneGuard ? { guardCondition: 'stride==1' } : {})
      }
      : null;

  const asmLines = loopInsns.slice(0, 40).map(x => ({ srcLine: x.srcLine, text: x.text }));
  return {
    regBits,
    observedLanes,
    hasFma,
    hasBranchlessMask,
    stackSpills,
    gatherScatterOps,
    guardBranches,
    depChain,
    arithIntensity,
    versionedLoop,
    libcCopyIdiom,
    hasConditionalIdiom,
    hasScalarFallbackBlock,
    hasStrideOneGuard,
    hotLoopAsm: asmLines.map(x => x.text),
    asmLines
  };
}
