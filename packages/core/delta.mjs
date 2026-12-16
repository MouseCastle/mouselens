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
