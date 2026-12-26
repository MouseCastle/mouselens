/**
 * mouselens · Contract-Aware Actionable Fix & Tradeoff Taxonomy
 * Distinguishes locally safe mechanical rewrites (`SAFE_LOCAL`) from blocked unsafe rewrites
 * (`BLOCK_UNSAFE`) and data/precision/alias contract tradeoffs (`CONTRACT_LAYOUT`,
 * `GUARD_PRECISION`, `GUARD_ALIAS`) so mouselens never prescribes data-corrupting changes.
 */

const LABEL_PREFIX = {
  SAFE_LOCAL: 'Fix [local-safe]',
  BLOCK_UNSAFE: 'Blocked [unsafe]',
  CONTRACT_LAYOUT: 'Tradeoff [data-contract]',
  GUARD_PRECISION: 'Tradeoff [fp-contract]',
  GUARD_ALIAS: 'Tradeoff [alias-contract]',
  GUARD_ALIGN: 'Fix [align-contract]',
  GUARD_CONTRACT: 'Hint [runtime-dispatch]',
  HINT_ALIGN: 'Hint [align-contract]'
};

function makeHint(safety, fields) {
  return {
    safety,
    labelPrefix: LABEL_PREFIX[safety] || 'Fix',
    ...fields
  };
}

export function computeFixHints({ pre, post, targetKind = 'cpu', overlay = null } = {}) {
  const hints = [];
  if (!pre && !post) return hints;

  // Respect acknowledged intentional data contracts, guarded observability sinks, and compiler libc memcpy/memset idioms
  if (pre?.intentionalContract === true) return hints;
  if (pre?.loopRole === 'observability-guarded') return hints;
  if (post?.isLibcCopyIdiom === true) return hints;

  const isQuietDataCopy = pre?.loopRole === 'data-copy' && !((overlay?.pctTime ?? 0) >= 15);

  if (targetKind === 'gpu') {
    const bankWay = post?.bankConflictWay ?? pre?.bankConflictWay ?? 1;
    const cols = pre?.sharedCols || 0;
    if (bankWay > 1 && cols > 0) {
      if (pre?.sharedPadSafe === false) {
        const reason = pre.sharedPadBlockReason || 'raw pointer / sizeof / helper reference depends on unpadded row stride';
        hints.push(makeHint('BLOCK_UNSAFE', {
          id: 'gpu-pad-shared',
          severity: 'warn',
          title: `Shared tile padding blocked (${bankWay}w conflict): ${reason}`,
          short: `1-click padding blocked — ${reason}`,
          editKind: null
        }));
      } else {
        hints.push(makeHint('SAFE_LOCAL', {
          id: 'gpu-pad-shared',
          severity: 'warn',
          title: `Pad shared tile [..][${cols}] → [..][${cols + 1}] (${bankWay}w → 1w)`,
          short: `pad [][${cols}] → [][${cols + 1}] (${bankWay}-way → 1-way)`,
          editKind: 'pad-shared',
          fromCols: cols,
          toCols: cols + 1
        }));
      }
    }

    const spillBytes = post?.spillBytes ?? 0;
    if (spillBytes > 0) {
      hints.push(makeHint('SAFE_LOCAL', {
        id: 'gpu-launch-bounds',
        severity: 'warn',
        title: `Add __launch_bounds__(256, 2) to reduce register spill (${spillBytes}B)`,
        short: `add __launch_bounds__(256, 2) (spill ${spillBytes}B)`,
        editKind: 'launch-bounds'
      }));
    }

    const primary = post?.bottleneck?.primary || '';
    if (primary === 'fp64-trap' || (post?.fp64Ops > 0 && (pre?.elemBytes || 4) < 8)) {
      const lnInfo = post?.fp64Lines?.length ? ` (L${post.fp64Lines.join(', L')})` : '';
      hints.push(makeHint('GUARD_PRECISION', {
        id: 'gpu-fp64-trap',
        severity: 'warn',
        title: `Accidental FP64 instruction in FP16/FP32 kernel${lnInfo}`,
        short: `Accidental FP64 instruction in FP16/FP32 kernel (1/64th throughput)${lnInfo} — suffix literals with 'f' (1.0f) and use __expf/sqrtf`,
        editKind: null
      }));
    }

    if (primary === 'scalarized-load' || post?.scalarizedGlobalLoad) {
      hints.push(makeHint('GUARD_ALIGN', {
        id: 'gpu-scalarized-load',
        severity: 'warn',
        title: 'Vectorize narrow FP16/BF16/INT8 global loads (verify 16B pointer alignment)',
        short: 'Use 128-bit aligned pack float4 / int4 / half2 or __align__(16) — verify caller pointer 16B alignment',
        editKind: null
      }));
    }

    if (primary === 'warp-divergence' || pre?.hasBranch) {
      hints.push(makeHint('SAFE_LOCAL', {
        id: 'gpu-warp-diverge',
        severity: 'warn',
        title: 'Replace intra-warp branch with branchless select / warp-uniform split',
        short: 'use branchless select or warp-uniform split (16/32w → 32/32w)',
        editKind: null
      }));
    }

    if (post?.globalAtomics > 0 || pre?.hasGlobalAtomics) {
      hints.push(makeHint('GUARD_CONTRACT', {
        labelPrefix: 'Hint [atomic-contention]',
        id: 'gpu-atomic-contention',
        severity: 'info',
        title: 'Global atomic contention risk (consider warp/shared aggregation)',
        short: 'Global atomic operation — if runtime indices collide (e.g. pad/bucket 0), L2 atomics serialize; consider warp-level __shfl_down_sync / shared-memory aggregation',
        editKind: null
      }));
    }

    if (primary === 'runtime-stride' || pre?.runtimeStrideKind === 'parametric-stride' || post?.ptxParametricStride) {
      const sym = pre?.strideSymbol || 'stride';
      hints.push(makeHint('GUARD_CONTRACT', {
        id: 'runtime-stride-specialize',
        severity: 'info',
        title: `Specialize unit-stride fast-path for runtime stride '${sym}'`,
        short: `Runtime stride '${sym}' — specialize a unit-stride fast-path \`if (${sym} == 1)\` for SIMD/128B coalescing while keeping the strided fallback`,
        editKind: null
      }));
    }

    if (pre?.runtimeAlignContract) {
      const { pitchSym, alignBytes = 16 } = pre.runtimeAlignContract;
      hints.push(makeHint('HINT_ALIGN', {
        id: 'runtime-align-contract',
        severity: 'info',
        title: `Verify ${alignBytes}B runtime alignment for pitch '${pitchSym}'`,
        short: `${alignBytes}B vector load with runtime pitch '${pitchSym}' — ensure base ptr & (${pitchSym} * elemBytes) are ${alignBytes}B-aligned at runtime or guard tail/unaligned rows`,
        editKind: null
      }));
    }

    if (!isQuietDataCopy && (primary === 'uncoalesced' || ((pre?.strideElems || 1) > 1 && pre?.shape !== 'shared-tile'))) {
      const s = post?.strideElems || pre?.strideElems || 2;
      const utilPct = Math.round((post?.sectorUtil ?? (1 / s)) * 100);
      hints.push(makeHint('CONTRACT_LAYOUT', {
        id: 'gpu-coalesce',
        severity: 'warn',
        title: `Coalesce stride-${s} global access (verify layout contract first)`,
        short: `stride-${s} uses ${utilPct}% of 128B sector — keep if intentional subsampling/slice (do NOT alter global index); stage via __shared__ if block processes contiguous tile`,
        editKind: null
      }));
    }
    return hints;
  }

  const guards = post?.guardBranches ?? 0;
  const vl = post?.versionedLoop;
  const warnConditionalIdiomFallback = Boolean(vl && vl.dualLoop && vl.conditionalIdiom);
  if (warnConditionalIdiomFallback) {
    const cond = vl.guardCondition || 'runtime-guard';
    const fb = vl.fallbackPath || 'scalar-loop';
    hints.push(makeHint('GUARD_ALIAS', {
      labelPrefix: 'Hint [runtime-fallback]',
      id: 'cpu-conditional-idiom-fallback',
      severity: 'info',
      title: `Conditional ${vl.fastPath || `IDIOMS:${vl.conditionalIdiom}`} (${cond}) with ${fb} fallback`,
      short: `Compiler emitted ${vl.fastPath || vl.conditionalIdiom} only for ${cond}; other runtime strides execute the ${fb} (100% cacheUtil applies to fast-path only).`,
      editKind: null
    }));
  }

  // Suppress layout-mutating / vectorization nags on pure data-copy / frame-archiving loops unless proven >=15% critical
  if (isQuietDataCopy) return hints;

  // CPU fixes & contract tradeoffs
  const vecReason = String(post?.vecReason || '');
  if (vecReason === '1105' || vecReason === 'fp-reduction') {
    hints.push(makeHint('GUARD_PRECISION', {
      id: 'cpu-fp-reduction',
      severity: 'warn',
      title: 'Switch to /fp:fast (-ffast-math) only if FP reassociation drift is acceptable, or unroll 4 accumulators',
      short: 'IEEE-754 order blocks SIMD reduction — unroll 4 accumulators for strict FP, or toggle /fp:fast only if ~1e-6 reassociation drift is acceptable',
      command: 'mouselens.toggleProfile',
      editKind: null
    }));
  }

  const warnVersionedFallback = Boolean(
    !warnConditionalIdiomFallback && post?.lanes > 1 && vl && vl.dualLoop && (
      pre?.restrict === false ||
      (vl.minVectorTripCount || 0) >= post.lanes * 2 ||
      vl.aliasGuarded
    )
  );
  if (warnVersionedFallback) {
    const minTrip = vl.minVectorTripCount || post.lanes;
    const aliasPart = pre?.restrict === false ? ' or pointers overlap (missing __restrict)' : '';
    hints.push(makeHint('GUARD_ALIAS', {
      labelPrefix: 'Hint [runtime-fallback]',
      id: 'cpu-versioned-scalar-fallback',
      severity: 'info',
      title: `Dual-loop scalar fallback emitted (N < ${minTrip}${pre?.restrict === false ? ' or aliasing' : ''})`,
      short: `Compiler emitted a scalar fallback clone — if runtime trip count < ${minTrip}${aliasPart}, execution silently falls back to 1× scalar.`,
      editKind: null
    }));
  } else if (guards >= 2 && pre?.restrict === false) {
    hints.push(makeHint('GUARD_ALIAS', {
      id: 'cpu-restrict',
      severity: 'info',
      title: 'Add __restrict ONLY if callers guarantee non-overlapping buffers (aliasing __restrict is UB)',
      short: `${guards} runtime alias guards — add __restrict ONLY if callers guarantee non-overlapping buffers (aliasing __restrict is UB)`,
      editKind: null
    }));
  }

  const primary = post?.bottleneck?.primary || '';
  if (primary === 'cache-waste' || primary === 'gather-scatter' || (pre?.strideElems || 1) > 1) {
    if (pre?.layoutOrder === 'col') {
      if (pre?.hasInPlaceDependence) {
        hints.push(makeHint('BLOCK_UNSAFE', {
          id: 'cpu-loop-interchange',
          severity: 'warn',
          title: `Loop swap blocked: in-place dependence on '${pre.output}'`,
          short: `col-major stride, but in-place read/write on '${pre.output}' blocks direct loop swap — use out-of-place buffer or tile`,
          editKind: null
        }));
      } else {
        hints.push(makeHint('SAFE_LOCAL', {
          id: 'cpu-loop-interchange',
          severity: 'warn',
          title: 'Interchange loops (row-major inner loop) for unit-stride SIMD & 100% cache line util',
          short: 'col-major inner loop — interchange inner loops (row-major stride-1) without altering caller buffer layout',
          editKind: null
        }));
      }
    } else if (pre?.layoutOrder === 'aos') {
      const s = pre.strideElems || 2;
      hints.push(makeHint('CONTRACT_LAYOUT', {
        id: 'cpu-aos-to-soa',
        severity: 'warn',
        title: `AoS stride-${s} layout tradeoff (repack to SoA only at producer boundary)`,
        short: `AoS stride-${s} reads 1/${s} of 64B cache line — keep as-is if struct layout is required by ABI/caller contract; repack to SoA only at producer boundary`,
        editKind: null
      }));
    } else {
      const s = post?.strideElems || pre?.strideElems || 2;
      hints.push(makeHint('CONTRACT_LAYOUT', {
        id: 'cpu-stride',
        severity: 'warn',
        title: `Stride-${s} layout tradeoff (do NOT alter index if required by view/channel contract)`,
        short: `reads 1/${s} of 64B cache line — keep as-is if stride-${s} is required by channel/view contract (changing index corrupts data); repack only at producer boundary`,
        editKind: null
      }));
    }
  }

  if (primary === 'runtime-stride' || pre?.runtimeStrideKind === 'parametric-stride') {
    const sym = pre?.strideSymbol || 'stride';
    hints.push(makeHint('GUARD_CONTRACT', {
      id: 'runtime-stride-specialize',
      severity: 'info',
      title: `Specialize unit-stride fast-path for runtime stride '${sym}'`,
      short: `Runtime stride '${sym}' — specialize a unit-stride fast-path \`if (${sym} == 1)\` for SIMD/128B coalescing while keeping the strided fallback`,
      editKind: null
    }));
  }

  if (pre?.runtimeAlignContract) {
    const { pitchSym, alignBytes = 16 } = pre.runtimeAlignContract;
    hints.push(makeHint('HINT_ALIGN', {
      id: 'runtime-align-contract',
      severity: 'info',
      title: `Verify ${alignBytes}B runtime alignment for pitch '${pitchSym}'`,
      short: `${alignBytes}B vector load with runtime pitch '${pitchSym}' — ensure base ptr & (${pitchSym} * elemBytes) are ${alignBytes}B-aligned at runtime or guard tail/unaligned rows`,
      editKind: null
    }));
  }

  const spills = post?.bottleneck?.stackSpills ?? 0;
  if (spills > 0) {
    hints.push(makeHint('SAFE_LOCAL', {
      id: 'cpu-reg-spill',
      severity: 'warn',
      title: `Reduce live temporaries / loop unroll factor (${spills} stack spills)`,
      short: `${spills} stack spills — reduce live variables inside hot loop`,
      editKind: null
    }));
  }

  return hints;
}
