/**
 * mouselens · Deterministic Actionable Fix Hints
 * Produces strictly mechanical, compiler/AST-proven optimization prescriptions
 * (zero speculative prose) for Hover cards and VS Code Quick Fix CodeActions.
 */

export function computeFixHints({ pre, post, targetKind = 'cpu' } = {}) {
  const hints = [];
  if (!pre && !post) return hints;

  if (targetKind === 'gpu') {
    const bankWay = post?.bankConflictWay ?? pre?.bankConflictWay ?? 1;
    const cols = pre?.sharedCols || 0;
    if (bankWay > 1 && cols > 0) {
      hints.push({
        id: 'gpu-pad-shared',
        severity: 'warn',
        title: `Pad shared tile [..][${cols}] → [..][${cols + 1}] (${bankWay}w → 1w)`,
        short: `pad [][${cols}] → [][${cols + 1}] (${bankWay}-way → 1-way)`,
        editKind: 'pad-shared',
        fromCols: cols,
        toCols: cols + 1
      });
    }

    const spillBytes = post?.spillBytes ?? 0;
    if (spillBytes > 0) {
      hints.push({
        id: 'gpu-launch-bounds',
        severity: 'warn',
        title: `Add __launch_bounds__(256, 2) to reduce register spill (${spillBytes}B)`,
        short: `add __launch_bounds__(256, 2) (spill ${spillBytes}B)`,
        editKind: 'launch-bounds'
      });
    }

    const primary = post?.bottleneck?.primary || '';
    if (primary === 'warp-divergence' || pre?.hasBranch) {
      hints.push({
        id: 'gpu-warp-diverge',
        severity: 'warn',
        title: 'Replace intra-warp branch with branchless select / warp-uniform split',
        short: 'use branchless select or warp-uniform split (16/32w → 32/32w)',
        editKind: null
      });
    }

    if (primary === 'uncoalesced' || ((pre?.strideElems || 1) > 1 && pre?.shape !== 'shared-tile')) {
      const s = post?.strideElems || pre?.strideElems || 2;
      const wastePct = Math.round((1 - (post?.sectorUtil ?? (1 / s))) * 100);
      hints.push({
        id: 'gpu-coalesce',
        severity: 'warn',
        title: `Coalesce stride-${s} global access via __shared__ tile or SoA layout`,
        short: `stride-${s} wastes ${wastePct}% of 128B sector — stage via __shared__ or transpose to SoA`,
        editKind: null
      });
    }
    return hints;
  }

  // CPU fixes
  const vecReason = String(post?.vecReason || '');
  if (vecReason === '1105' || vecReason === 'fp-reduction') {
    hints.push({
      id: 'cpu-fp-reduction',
      severity: 'warn',
      title: 'Switch to /fp:fast (-ffast-math) or unroll 4 independent accumulators',
      short: 'FP reduction blocked under precise FP — toggle /fp:fast or use 4 accumulators',
      command: 'mouselens.toggleProfile',
      editKind: null
    });
  }

  const guards = post?.guardBranches ?? 0;
  if (guards >= 2 && pre?.restrict === false) {
    hints.push({
      id: 'cpu-restrict',
      severity: 'info',
      title: 'Add __restrict to pointer parameters to remove alias guard branches',
      short: `${guards} alias guards — add __restrict to non-overlapping pointer params`,
      editKind: null
    });
  }

  const primary = post?.bottleneck?.primary || '';
  if (primary === 'cache-waste' || primary === 'gather-scatter' || (pre?.strideElems || 1) > 1) {
    if (pre?.layoutOrder === 'col') {
      hints.push({
        id: 'cpu-loop-interchange',
        severity: 'warn',
        title: 'Interchange loops (row-major inner loop) for unit-stride SIMD & 100% cache line util',
        short: 'interchange loops to row-major inner stride-1',
        editKind: null
      });
    } else if (pre?.layoutOrder === 'aos') {
      hints.push({
        id: 'cpu-aos-to-soa',
        severity: 'warn',
        title: 'Convert AoS struct array to SoA (Structure of Arrays) to remove gather/scatter',
        short: `AoS stride-${pre.strideElems} — convert to SoA for contiguous SIMD loads`,
        editKind: null
      });
    } else {
      const s = post?.strideElems || pre?.strideElems || 2;
      hints.push({
        id: 'cpu-stride',
        severity: 'warn',
        title: `Pack stride-${s} data contiguously for full 64B cache line utilization`,
        short: `stride-${s} — pack contiguous layout for unit-stride SIMD`,
        editKind: null
      });
    }
  }

  const spills = post?.bottleneck?.stackSpills ?? 0;
  if (spills > 0) {
    hints.push({
      id: 'cpu-reg-spill',
      severity: 'warn',
      title: `Reduce live temporaries / loop unroll factor (${spills} stack spills)`,
      short: `${spills} stack spills — reduce live variables inside hot loop`,
      editKind: null
    });
  }

  return hints;
}
