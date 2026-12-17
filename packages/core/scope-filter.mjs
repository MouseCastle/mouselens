/**
 * mouselens · Smart Large-File Density Gating (`packages/core/scope-filter.mjs`)
 * Prevents visual badge clutter on 3,000+ line production C++/CUDA files while leaving
 * small files (`<= maxBadges`, default 14) 100% untouched.
 */

const HIGH_SEVERITY_BOTTLENECKS = new Set([
  'reg-spill',
  'fp64-trap',
  'scalarized-load',
  'bank-conflict',
  'gather-scatter',
  'cache-waste',
  'warp-divergence',
  'uncoalesced',
  'scalar-fallback',
  'latency-chain'
]);

function scoreLoopSignal(loop, { cursorLine = 0, overlayHotLines = new Set(), activeProfile = 'precise', deltaById = null } = {}) {
  let score = 0;
  const [fnStart, fnEnd] = loop.source?.fnLines || loop.source?.loopLines || [0, 0];
  const [lStart, lEnd] = loop.source?.loopLines || [0, 0];
  const innerLine = loop.source?.innerLoopLine || lStart;

  const inCursorFunc = cursorLine > 0 && cursorLine >= fnStart && cursorLine <= fnEnd;
  const onCursorLoop = cursorLine > 0 && cursorLine >= lStart && cursorLine <= lEnd;
  if (onCursorLoop) score += 1000;
  else if (inCursorFunc) score += 500;

  // Hot overlay entry inside this loop/kernel
  for (const ovLn of overlayHotLines) {
    if (ovLn >= lStart && ovLn <= lEnd) {
      score += 400;
      break;
    }
  }

  // Active Before/After baseline delta
  const delta = deltaById ? deltaById.get(loop.id) : null;
  if (delta && delta.status !== 'unchanged') {
    score += delta.status === 'regressed' ? 350 : 250;
  }

  // POST bottleneck severity
  let post = null;
  if (loop.postCompile) {
    post = loop.targetKind === 'gpu'
      ? loop.postCompile[Object.keys(loop.postCompile)[0]]
      : (loop.postCompile[activeProfile] || loop.postCompile[Object.keys(loop.postCompile)[0]]);
  }
  const bn = post?.bottleneck?.primary || '';
  if (bn === 'reg-spill' || bn === 'fp64-trap') score += 300;
  else if (HIGH_SEVERITY_BOTTLENECKS.has(bn)) score += 200;
  if (post?.vecCode === 'NOVEC' || post?.vecCode === 'C5002') score += 120;
  if (post?.spillBytes > 0) score += 280;

  // Role prioritization: compute kernels win slots over data-copy and guarded observability sinks
  const pre = loop.preCompile;
  const role = pre?.loopRole || 'compute';
  if (role === 'compute') score += 250;
  else if (role === 'data-copy') score -= 180;
  else if (role === 'observability-guarded' && !onCursorLoop) score -= 600;

  // PRE mechanical severity (when uncompiled)
  if (!post && pre && role === 'compute') {
    if (pre.bankConflictWay > 1) score += 180;
    if (pre.hasSuspectFp64Literal) score += 160;
    if (pre.hasBranch && loop.targetKind === 'gpu') score += 140;
    if ((pre.strideElems || 1) > 1 && !pre.intentionalContract) score += 130;
    if (pre.layoutOrder === 'col' || pre.layoutOrder === 'aos') score += 120;
  }

  // Tie-breaker: preserve source order slightly
  return { score, innerLine, inCursorFunc, onCursorLoop };
}

/**
 * Filters loops/kernels for inline editor rendering according to `mouselens.lensDensity`:
 *   - `'all'` or `loops.length <= maxBadges`: shows every loop (`hiddenCount: 0`).
 *   - `'cursorFunctionOnly'`: shows only loops/kernels in the function containing `cursorLine`.
 *   - `'smart'` (default): prioritizes cursor function, hot overlay lines, active deltas,
 *     and high-severity bottlenecks up to `maxBadges` (default 14).
 */
export function filterLoopsForDisplay(loops, {
  mode = 'smart',
  maxBadges = 14,
  cursorLine = 0,
  overlayEntries = [],
  activeProfile = 'precise',
  deltaById = null
} = {}) {
  const list = Array.isArray(loops) ? loops : [];
  const totalCount = list.length;

  if (totalCount === 0 || mode === 'all') {
    return { visibleLoops: list, hiddenCount: 0, totalCount };
  }

  if (mode === 'smart') {
    // Exclude guarded observability sinks unless cursor is directly inside the loop
    const smartEligible = list.filter(l => {
      if (l.preCompile?.loopRole !== 'observability-guarded') return true;
      const [lS, lE] = l.source?.loopLines || [0, 0];
      return cursorLine > 0 && cursorLine >= lS && cursorLine <= lE;
    });
    if (smartEligible.length <= maxBadges) {
      return { visibleLoops: smartEligible, hiddenCount: totalCount - smartEligible.length, totalCount };
    }
    const overlayHotLines = new Set();
    for (const ov of (overlayEntries || [])) {
      if (ov && (ov.critical === true || (ov.pctTime != null && ov.pctTime >= 5))) {
        overlayHotLines.add(ov.line);
      }
    }

    const scored = smartEligible.map((loop, idx) => ({
      loop,
      idx,
      ...scoreLoopSignal(loop, { cursorLine, overlayHotLines, activeProfile, deltaById })
    }));

    const cap = Math.max(1, Number(maxBadges) || 14);
    const selected = scored
      .slice()
      .sort((a, b) => (b.score - a.score) || (a.idx - b.idx))
      .slice(0, cap)
      .sort((a, b) => a.idx - b.idx)
      .map(x => x.loop);

    return {
      visibleLoops: selected,
      hiddenCount: totalCount - selected.length,
      totalCount
    };
  }

  if (mode === 'cursorFunctionOnly') {
    if (cursorLine <= 0) {
      return { visibleLoops: [], hiddenCount: totalCount, totalCount };
    }
    const visible = list.filter(l => {
      const [fnS, fnE] = l.source?.fnLines || l.source?.loopLines || [0, 0];
      const [lS, lE] = l.source?.loopLines || [0, 0];
      return (cursorLine >= fnS && cursorLine <= fnE) || (cursorLine >= lS && cursorLine <= lE);
    });
    return { visibleLoops: visible, hiddenCount: totalCount - visible.length, totalCount };
  }

  return { visibleLoops: list, hiddenCount: 0, totalCount };
}
