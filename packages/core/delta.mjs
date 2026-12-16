/**
 * mouselens · Before / After Snapshot Delta Engine
 * Computes deterministic mechanical deltas between a pinned baseline IR and the current
 * compiled IR (lanes, registers, spills, occupancy, bottleneck transitions) and formats
 * compact inline badges for VS Code decorations and hover cards.
 */

const BAD_BOTTLENECKS = new Set([
  'cache-waste',
  'gather-scatter',
  'scalar-fallback',
  'latency-chain',
  'reg-spill',
  'bank-conflict',
  'warp-divergence',
  'uncoalesced'
]);

function isBad(bn) {
  return Boolean(bn && BAD_BOTTLENECKS.has(bn));
}

export function findMatchingBaselineLoop(baselineIr, loop) {
  if (!baselineIr || !Array.isArray(baselineIr.loops) || !loop) return null;
  return (
    baselineIr.loops.find(b => b.id === loop.id)
    || baselineIr.loops.find(b => b.fnName === loop.fnName && b.loopIndex === loop.loopIndex)
    || null
  );
}

/**
 * Computes a mechanical delta between `basePost` and `currPost` for a single loop/kernel.
 */
export function computePostDelta(basePost, currPost, targetKind = 'cpu') {
  if (!basePost || !currPost) return null;

  const changes = [];
  let improved = false;
  let regressed = false;

  if (targetKind === 'gpu') {
    const bLanes = basePost.activeLanes ?? basePost.lanes ?? 32;
    const cLanes = currPost.activeLanes ?? currPost.lanes ?? 32;
    if (bLanes !== cLanes) {
      changes.push(`${bLanes}w→${cLanes}w`);
      if (cLanes > bLanes) improved = true;
      else regressed = true;
    }

    const bRegs = basePost.registers ?? 0;
    const cRegs = currPost.registers ?? 0;
    if (bRegs !== cRegs) {
      changes.push(`regs ${bRegs}→${cRegs}`);
      if (cRegs < bRegs) improved = true;
      else if (cRegs > bRegs) regressed = true;
    }

    const bOcc = basePost.occupancyPct ?? 0;
    const cOcc = currPost.occupancyPct ?? 0;
    if (bOcc !== cOcc) {
      changes.push(`occ ${bOcc}%→${cOcc}%`);
      if (cOcc > bOcc) improved = true;
      else regressed = true;
    }

    const bSpill = basePost.spillBytes ?? 0;
    const cSpill = currPost.spillBytes ?? 0;
    if (bSpill !== cSpill) {
      changes.push(`spill ${bSpill}B→${cSpill}B`);
      if (cSpill < bSpill) improved = true;
      else regressed = true;
    }

    const bBank = basePost.bankConflictWay ?? 1;
    const cBank = currPost.bankConflictWay ?? 1;
    if (bBank !== cBank) {
      changes.push(`bank ${bBank}w→${cBank}w`);
      if (cBank < bBank) improved = true;
      else regressed = true;
    }
  } else {
    const bLanes = basePost.lanes ?? 1;
    const cLanes = currPost.lanes ?? 1;
    if (bLanes !== cLanes) {
      changes.push(`${bLanes}×→${cLanes}×`);
      if (cLanes > bLanes) improved = true;
      else regressed = true;
    }

    const bUtil = Math.round((basePost.cacheUtil ?? 1) * 100);
    const cUtil = Math.round((currPost.cacheUtil ?? 1) * 100);
    if (bUtil !== cUtil) {
      changes.push(`mem ${bUtil}%→${cUtil}%`);
      if (cUtil > bUtil) improved = true;
      else regressed = true;
    }

    const bSpill = basePost.bottleneck?.stackSpills ?? 0;
    const cSpill = currPost.bottleneck?.stackSpills ?? 0;
    if (bSpill !== cSpill) {
      changes.push(`spill ${bSpill}→${cSpill}`);
      if (cSpill < bSpill) improved = true;
      else regressed = true;
    }

    const bGuard = basePost.guardBranches ?? 0;
    const cGuard = currPost.guardBranches ?? 0;
    if (bGuard !== cGuard) {
      changes.push(`guard ${bGuard}→${cGuard}`);
      if (cGuard < bGuard) improved = true;
      else regressed = true;
    }
  }

  const bBn = basePost.bottleneck?.primary || '';
  const cBn = currPost.bottleneck?.primary || '';
  if (bBn && cBn && bBn !== cBn) {
    changes.push(`[${bBn}→${cBn}]`);
    if (isBad(bBn) && !isBad(cBn)) improved = true;
    else if (!isBad(bBn) && isBad(cBn)) regressed = true;
  }

  const status = regressed && !improved
    ? 'regressed'
    : (improved && !regressed ? 'improved' : (changes.length > 0 ? 'mixed' : 'unchanged'));

  const summary = changes.length > 0 ? changes.join(' · ') : 'unchanged';

  return {
    status,
    improved,
    regressed,
    changes,
    summary,
    inlineBadge: status === 'regressed'
      ? `⚠ REGRESSION: ${summary}`
      : (status === 'improved' ? `⚡ Δ ${summary}` : (status === 'mixed' ? `Δ ${summary}` : '📌 =baseline'))
  };
}

/**
 * Detects semantic / data-contract drift between baseline PRE and current PRE.
 * Note: 2D/3D out-of-place `col -> row` loop interchange preserves caller buffer layout
 * and therefore returns `contractStatus: 'preserved'`.
 */
export function computeContractDrift(basePre, currPre, { baseProfile = null, currProfile = null } = {}) {
  const contractCodes = [];
  const contractWarnings = [];
  if (!basePre || !currPre) {
    return { contractStatus: 'preserved', contractCodes, contractWarnings };
  }

  // 1. 1D stride mutation or AoS -> non-AoS layout change
  const baseDims = basePre.dims || 1;
  const currDims = currPre.dims || 1;
  if (baseDims === 1 && currDims === 1 && basePre.strideElems !== currPre.strideElems) {
    contractCodes.push('STRIDE_CONTRACT_CHANGED');
    contractWarnings.push(`1D stride s${basePre.strideElems}→s${currPre.strideElems} changed — verify upstream buffer layout matches`);
  } else if (basePre.layoutOrder === 'aos' && currPre.layoutOrder !== 'aos') {
    contractCodes.push('STRIDE_CONTRACT_CHANGED');
    contractWarnings.push(`AoS→${currPre.layoutOrder || 'linear'} layout changed — verify producer/caller ABI matches`);
  }

  // 2. Alias contract tightened (`__restrict` added)
  if (basePre.restrict === false && currPre.restrict === true) {
    contractCodes.push('ALIAS_CONTRACT_TIGHTENED');
    contractWarnings.push('__restrict added — verify callers never pass overlapping pointers');
  }

  // 3. Precision / FP associativity changed
  const elemChanged = Boolean(basePre.elemBytes && currPre.elemBytes && basePre.elemBytes !== currPre.elemBytes);
  const fpRelaxed = currPre.shape === 'reduce' && baseProfile === 'precise' && currProfile === 'fast';
  if (elemChanged || fpRelaxed) {
    contractCodes.push('PRECISION_CONTRACT_CHANGED');
    contractWarnings.push('FP precision/associativity changed — verify numerical tolerance');
  }

  // 4. Conditional branch removed
  if (basePre.hasBranch === true && currPre.hasBranch === false) {
    contractCodes.push('BRANCH_CONTRACT_CHANGED');
    contractWarnings.push('Conditional branch removed — verify edge/mask equivalence');
  }

  return {
    contractStatus: contractWarnings.length > 0 ? 'verify-contract' : 'preserved',
    contractCodes,
    contractWarnings
  };
}

/**
 * Full loop-level delta combining mechanical POST deltas with PRE semantic contract drift.
 */
export function computeLoopDelta(baseLoop, currLoop, {
  targetKind = null,
  activeProfile = 'precise',
  baseProfile = null,
  currProfile = null,
  basePost = null,
  currPost = null
} = {}) {
  const kind = targetKind || currLoop?.targetKind || baseLoop?.targetKind || 'cpu';
  const resolvePost = (loop, explicit) => {
    if (explicit) return explicit;
    if (!loop || !loop.postCompile) return null;
    return kind === 'gpu'
      ? loop.postCompile[Object.keys(loop.postCompile)[0]]
      : (loop.postCompile[activeProfile] || loop.postCompile[Object.keys(loop.postCompile)[0]]);
  };

  const bPost = resolvePost(baseLoop, basePost);
  const cPost = resolvePost(currLoop, currPost);
  const baseDelta = computePostDelta(bPost, cPost, kind);
  if (!baseDelta) return null;

  const basePre = baseLoop?.preCompile || null;
  const currPre = currLoop?.preCompile || null;
  const drift = computeContractDrift(basePre, currPre, {
    baseProfile: baseProfile || activeProfile,
    currProfile: currProfile || activeProfile
  });

  let inlineBadge = baseDelta.inlineBadge;
  if (basePre && currPre) {
    if (drift.contractStatus === 'verify-contract') {
      inlineBadge = `${inlineBadge} · ⚠ verify-contract`;
    } else if (baseDelta.status === 'improved') {
      inlineBadge = `${inlineBadge} · ✓ contract-safe`;
    }
  }

  return {
    ...baseDelta,
    contractStatus: drift.contractStatus,
    contractCodes: drift.contractCodes,
    contractWarnings: drift.contractWarnings,
    inlineBadge
  };
}
