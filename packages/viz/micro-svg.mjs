/**
 * mouselens · Zero-JS Animated SVG Generator (`packages/viz/micro-svg.mjs`)
 * Emits a tiny SMIL-animated SVG safe for VS Code Hover Markdown (`data:image/svg+xml;base64,...`).
 * Supports:
 *   - CPU 1D 64B cache-line ribbon, AoS gather/scatter warning, and 2D 4×8 row/col mini-grid
 *   - Dynamic SIMD peak lanes (`idealLanes`: NEON 4, AVX2 fp64 4, AVX2 fp32 8, AVX-512 16)
 *   - GPU CUDA 128B global sector / 32-bank shared memory + warp32 divergence + TensorCore tag
 *   - Bottom 3-Axis Hardware Peak Baseline Gauges with Before→After vertical ghost markers (`|`)
 *   - Python / External Profiler Runtime 3-Axis Hover SVG (`renderOverlayHoverSvg`)
 */

function escXml(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function getPalette(dark = false) {
  return {
    bg: dark ? '#111827' : '#FFFFFF',
    soft: dark ? '#1E293B' : '#F1F5F9',
    hair: dark ? '#334155' : '#E2E8F0',
    border: dark ? '#475569' : '#CBD5E1',
    muted: dark ? '#94A3B8' : '#64748B',
    ink: dark ? '#F1F5F9' : '#0F172A',
    blue: dark ? '#38BDF8' : '#0B6E99',
    blueFill: dark ? '#102A43' : '#EDF6FB',
    teal: dark ? '#2DD4BF' : '#0F766E',
    tealFill: dark ? '#0D3331' : '#ECF7F5',
    orange: dark ? '#FB923C' : '#C2590A',
    orangeFill: dark ? '#3B1E08' : '#FDF3EA',
    red: dark ? '#F87171' : '#DC2626',
    plum: dark ? '#A78BFA' : '#5B4B8A'
  };
}

function resolveCpuPeak(pre, post, hardware) {
  const elemBytes = (pre && pre.elemBytes) || 4;
  const hwRegBits = (hardware && hardware.regBits)
    || ((post && post.regBits >= 512) ? 512 : 256);
  const idealLanes = Math.max(1, Math.round(hwRegBits / (elemBytes * 8)));
  const isaLabel = (hardware && hardware.isaLabel)
    || (hwRegBits >= 512 ? 'AVX-512' : (hwRegBits <= 128 ? 'NEON' : 'AVX2'));
  return { elemBytes, hwRegBits, idealLanes, isaLabel };
}

function renderBaselineGaugeSvg(els, W, y0, rows, pal) {
  const lx = 44;
  const barW = W - lx - 94;
  const lineEndY = y0 + rows.length * 15 - 2;
  els.push(`<line x1="${lx + barW}" y1="${y0 - 2}" x2="${lx + barW}" y2="${lineEndY}" stroke="${pal.border}" stroke-dasharray="2,2" stroke-width="1"/>`);

  rows.forEach((row, idx) => {
    const y = y0 + idx * 15;
    const frac = Math.max(0.03, Math.min(1, Number(row.frac) || 0));
    const curX = lx + barW * frac;
    els.push(`<text x="${lx - 5}" y="${y + 8.5}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${pal.muted}" text-anchor="end">${escXml(row.label)}</text>`);
    els.push(`<rect x="${lx}" y="${y + 1}" width="${barW}" height="9" rx="1.5" fill="${pal.soft}" stroke="${pal.hair}" stroke-width="0.7"/>`);
    els.push(`<rect x="${lx}" y="${y + 1}" width="${(barW * frac).toFixed(1)}" height="9" rx="1.5" fill="${row.color}"/>`);

    // Before -> After ghost marker (`|`) + delta bridge when baseFrac is provided
    if (row.baseFrac != null && Number.isFinite(Number(row.baseFrac))) {
      const bf = Math.max(0.03, Math.min(1, Number(row.baseFrac)));
      const baseX = lx + barW * bf;
      if (Math.abs(curX - baseX) >= 1.5) {
        const bridgeCol = curX > baseX ? pal.teal : pal.orange;
        els.push(`<line data-ghost-bridge="true" x1="${baseX.toFixed(1)}" y1="${y + 5.5}" x2="${curX.toFixed(1)}" y2="${y + 5.5}" stroke="${bridgeCol}" stroke-width="1.4" stroke-dasharray="2,1.5"/>`);
      }
      els.push(`<line data-ghost="true" x1="${baseX.toFixed(1)}" y1="${y - 0.5}" x2="${baseX.toFixed(1)}" y2="${y + 11.5}" stroke="${pal.ink}" stroke-width="1.8" opacity="0.85"/>`);
    }

    els.push(`<text x="${lx + barW + 5}" y="${y + 8.5}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${row.textColor || pal.ink}">${escXml(row.valueText)}</text>`);
  });
}

export function computeAssumedMemoryUtil(assumedStrideElems, elemBytes = 4, lineBytes = 64) {
  const eb = Math.max(1, Number(elemBytes) || 4);
  const lb = Math.max(eb, Number(lineBytes) || 64);
  const elemsPerLine = Math.max(1, Math.floor(lb / eb));
  const s = Math.max(1, Number(assumedStrideElems) || 1);
  return Math.min(1, Math.max(1 / elemsPerLine, 1 / s));
}

const SM_SPECS = {
  sm_75: { maxWarpsPerSm: 32, maxRegsPerSm: 65536, maxSmemBytes: 65536 },
  sm_80: { maxWarpsPerSm: 64, maxRegsPerSm: 65536, maxSmemBytes: 167936 },
  sm_86: { maxWarpsPerSm: 48, maxRegsPerSm: 65536, maxSmemBytes: 102400 },
  sm_89: { maxWarpsPerSm: 48, maxRegsPerSm: 65536, maxSmemBytes: 102400 },
  sm_90: { maxWarpsPerSm: 64, maxRegsPerSm: 65536, maxSmemBytes: 233472 }
};

export function computeDynamicSmemOccupancy({
  arch = 'sm_86',
  registers = 32,
  staticSmemBytes = 0,
  dynamicSmemBytes = 0,
  blockThreads = 256
} = {}) {
  const key = String(arch || 'sm_86').toLowerCase().replace(/^compute_/, 'sm_');
  const spec = SM_SPECS[key] || SM_SPECS.sm_86;
  const warpsPerBlock = Math.max(1, Math.ceil((Number(blockThreads) || 256) / 32));
  const regsAligned = Math.max(8, Math.ceil((Number(registers) || 8) / 8) * 8);
  const maxWarpsByRegs = Math.floor(spec.maxRegsPerSm / (regsAligned * 32));
  const totalSmemBytes = Math.max(0, (Number(staticSmemBytes) || 0) + (Number(dynamicSmemBytes) || 0));
  const maxWarpsBySmem = totalSmemBytes > 0 ? Math.floor(spec.maxSmemBytes / totalSmemBytes) * warpsPerBlock : spec.maxWarpsPerSm;
  const activeWarps = Math.min(spec.maxWarpsPerSm, maxWarpsByRegs, maxWarpsBySmem);
  const occupancyPct = Math.min(100, Math.max(0, Math.round((activeWarps / spec.maxWarpsPerSm) * 100)));
  return {
    occupancyPct,
    activeWarps,
    totalSmemBytes,
    requiresOptInSmem: totalSmemBytes > 49152
  };
}

export function renderHoverSvg({
  pre,
  post = null,
  basePost = null,
  hardware = null,
  dirty = false,
  dark = false,
  targetKind = null,
  assumedStrideElems = null,
  assumedDynamicSmemBytes = null,
  measuredUtil = null,
  measuredActiveLanes = null
}) {
  const kind = targetKind || ((pre && (pre.shape === 'gpu-map' || pre.shape === 'shared-tile')) ? 'gpu' : 'cpu');
  const showGauges = !dirty && Boolean(post);
  const W = 380;
  const H = showGauges ? 148 : 104;
  const pal = getPalette(dark);

  const els = [];
  els.push(`<rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" rx="8" fill="${pal.bg}" stroke="${pal.hair}"/>`);

  // -------------------------------------------------------------------------
  // GPU CUDA Hover SVG (128B sector / 32-bank + warp32 + 3-Axis Baseline)
  // -------------------------------------------------------------------------
  if (kind === 'gpu') {
    const lx = 44, tw = W - lx - 10;
    const cw = tw / 32;
    const isBank = pre.shape === 'shared-tile';
    const memY = 19, memH = 14;

    els.push(`<text x="${lx - 5}" y="29" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${pal.muted}" text-anchor="end">${isBank ? '32bank' : '128B'}</text>`);

    if (dirty || !post) {
      const preEb = (pre && pre.elemBytes) || 4;
      const preStride = assumedStrideElems != null ? Math.max(1, Number(assumedStrideElems)) : (pre.strideElems || 1);
      const preUtil = assumedStrideElems != null ? computeAssumedMemoryUtil(preStride, preEb, 128) : null;
      const preHdr = isBank
        ? 'PRE · shared-tile'
        : (assumedStrideElems != null
          ? `PRE · stride ${preStride * preEb}B · ${Math.round((1 - preUtil) * 100)}% wasted (assumed s=${preStride})`
          : `PRE · global s${preStride}`);
      els.push(`<text x="${lx}" y="12" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${(preUtil != null && preUtil < 0.5) ? pal.orange : pal.blue}">${escXml(preHdr)}</text>`);
      els.push(`<rect x="${lx}" y="${memY}" width="${tw}" height="${memH}" rx="2" fill="${(preUtil != null && preUtil < 0.5) ? pal.orangeFill : pal.soft}" stroke="${(preUtil != null && preUtil < 0.5) ? pal.orange : pal.hair}" stroke-width="0.8"/>`);
      els.push(`<rect x="74" y="54" width="232" height="24" rx="12" fill="${pal.blueFill}" stroke="${pal.blue}" stroke-width="1.2" stroke-dasharray="4,3"/>`);
      els.push(`<text x="190" y="69" font-family="ui-monospace,Consolas,monospace" font-size="9.5" font-weight="700" fill="${pal.blue}" text-anchor="middle">width ? — compile to observe</text>`);
      return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
    }

    const bn = post.bottleneck || { primary: 'mem-bw', arithIntensity: 0.1 };
    const bankWay = post.bankConflictWay || 1;
    const baseSectorUtil = post.sectorUtil != null ? post.sectorUtil : 1;
    const sectorUtil = measuredUtil != null
      ? Math.min(1, Math.max(0.03125, Number(measuredUtil)))
      : (assumedStrideElems != null
        ? computeAssumedMemoryUtil(assumedStrideElems, pre.elemBytes || 4, 128)
        : baseSectorUtil);
    const activeLanes = measuredActiveLanes != null
      ? Math.max(1, Math.min(32, Number(measuredActiveLanes)))
      : (post.activeLanes != null ? post.activeLanes : 32);
    const isDiv = bn.primary === 'warp-divergence' || (measuredActiveLanes != null && activeLanes < 24);
    const isStrided = sectorUtil < 0.5;
    const isCompute = bn.primary === 'compute';
    const dynOcc = assumedDynamicSmemBytes != null
      ? computeDynamicSmemOccupancy({
        arch: post.arch || 'sm_86',
        registers: post.registers || 32,
        staticSmemBytes: post.smemBytes || 0,
        dynamicSmemBytes: assumedDynamicSmemBytes
      })
      : null;
    const bad = isDiv || isStrided || (isBank && bankWay > 1) || Boolean(dynOcc && dynOcc.occupancyPct < 50);
    const col = bad ? pal.orange : pal.teal;

    const tcTag = post.usesTensorCore ? ' · TensorCore' : (post.usesAsyncCopy ? ' · cp.async' : '');
    const costLabel = dynOcc
      ? `dyn smem ${Math.round(dynOcc.totalSmemBytes / 1024)}KB · occ ${dynOcc.occupancyPct}%${dynOcc.requiresOptInSmem ? ' (>48KB opt-in!)' : ''}`
      : (isBank
        ? (bankWay > 1 ? `${bankWay}-way serial Bank 0 (baseline: 1-way)` : `1-way conflict-free 32 banks${tcTag}`)
        : (isStrided
          ? `8x sectors for 1 warp (baseline: 1x tx)`
          : (isDiv
            ? (measuredActiveLanes != null ? `diverged ${activeLanes.toFixed(1)}/32w [measured]` : '2x pass warp divergence (baseline: 1x pass)')
            : `1x 128B sector · 32/32 threads${tcTag}`)));
    els.push(`<text x="${lx}" y="12" font-family="ui-monospace,Consolas,monospace" font-size="8.8" font-weight="700" fill="${col}">${escXml(costLabel)}</text>`);

    for (let i = 0; i < 32; i++) {
      const x = (lx + i * cw).toFixed(1);
      const fill = isBank
        ? (bankWay > 1 ? (i === 0 ? pal.orange : pal.soft) : pal.teal)
        : (isStrided ? (i % 8 === 0 ? pal.orange : pal.orangeFill) : pal.teal);
      els.push(`<rect x="${x}" y="${memY}" width="${(cw - 0.8).toFixed(1)}" height="${memH}" fill="${fill}" stroke="${pal.hair}" stroke-width="0.5"/>`);
    }

    const wy = 62;
    els.push(`<text x="${lx - 5}" y="${wy + 3}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${pal.muted}" text-anchor="end">warp32</text>`);
    for (let t = 0; t < 32; t++) {
      const cx = (lx + t * cw + cw / 2).toFixed(1);
      const activeEven = !isDiv || (t % 2 === 0);
      if (activeEven) {
        const dur = isStrided ? '1.6s' : '0.9s';
        els.push(
          `<circle cx="${cx}" cy="${wy}" r="3.1" fill="${col}">` +
            `<animate attributeName="opacity" values="${isDiv ? '1;0.2;1' : '0.35;1;0.35'}" dur="${dur}" repeatCount="indefinite"/>` +
          `</circle>`
        );
      } else {
        els.push(
          `<circle cx="${cx}" cy="${wy}" r="3.1" fill="${col}">` +
            `<animate attributeName="opacity" values="0.2;1;0.2" dur="0.9s" repeatCount="indefinite"/>` +
          `</circle>`
        );
      }
    }

    const memEff = isBank ? (1 / bankWay) : sectorUtil;
    const laneEff = activeLanes / 32;
    const roofFrac = Math.min(1, Math.log10(1 + (bn.arithIntensity || 0) * 4) / Math.log10(1 + 40));

    let baseMemEff = null, baseLaneEff = null, baseRoofFrac = null;
    if (basePost) {
      const bBank = basePost.bankConflictWay || 1;
      const bSec = basePost.sectorUtil != null ? basePost.sectorUtil : 1;
      baseMemEff = isBank ? (1 / bBank) : bSec;
      baseLaneEff = (basePost.activeLanes != null ? basePost.activeLanes : 32) / 32;
      const bAi = basePost.bottleneck?.arithIntensity || 0;
      baseRoofFrac = Math.min(1, Math.log10(1 + bAi * 4) / Math.log10(1 + 40));
    }

    renderBaselineGaugeSvg(els, W, 90, [
      {
        label: isBank ? 'Bank' : 'Mem',
        frac: memEff,
        baseFrac: baseMemEff,
        color: memEff >= 0.9 ? pal.teal : pal.orange,
        textColor: memEff >= 0.9 ? pal.teal : pal.orange,
        valueText: isBank ? (bankWay === 1 ? '100% (1w)' : `${Math.round(memEff * 100)}% (${bankWay}w!)`) : `${Math.round(memEff * 100)}% (${Math.round(1 / Math.max(0.03125, memEff))}x tx)`
      },
      {
        label: dynOcc ? 'Occ' : 'Warp',
        frac: dynOcc ? (dynOcc.occupancyPct / 100) : laneEff,
        baseFrac: dynOcc ? null : baseLaneEff,
        color: (dynOcc ? dynOcc.occupancyPct >= 50 : laneEff >= 0.9) ? pal.teal : pal.orange,
        textColor: (dynOcc ? dynOcc.occupancyPct >= 50 : laneEff >= 0.9) ? pal.teal : pal.orange,
        valueText: dynOcc
          ? `${dynOcc.occupancyPct}% (${Math.round(dynOcc.totalSmemBytes / 1024)}KB)`
          : `${activeLanes}/32 (${isDiv ? (measuredActiveLanes != null ? 'measured' : '2x pass') : '1x pass'})`
      },
      {
        label: 'Roof',
        frac: roofFrac,
        baseFrac: baseRoofFrac,
        color: isCompute ? pal.teal : pal.blue,
        textColor: isCompute ? pal.teal : pal.blue,
        valueText: `AI ${bn.arithIntensity != null ? bn.arithIntensity : 0}${post.usesTensorCore ? ' [TC]' : (isCompute ? ' [Peak]' : ' [Mem]')}`
      }
    ], pal);

    return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
  }

  // -------------------------------------------------------------------------
  // CPU Hover SVG (2D Mini-Grid OR 1D/AoS Cache-Line Ribbon + Dynamic SIMD)
  // -------------------------------------------------------------------------
  const { idealLanes, isaLabel } = resolveCpuPeak(pre, post, hardware);
  const is2D = pre.dims === 2;
  const rawStride = dirty ? pre.strideElems : (post ? post.strideElems : pre.strideElems);
  const stride = assumedStrideElems != null ? Math.max(1, Number(assumedStrideElems)) : rawStride;
  const lanes = dirty ? 0 : (post ? post.lanes : 1);
  const bn = (!dirty && post && post.bottleneck) ? post.bottleneck : { primary: 'mem-bw', arithIntensity: 0.25, gatherScatterOps: 0 };
  const isGather = !dirty && bn.primary === 'gather-scatter';
  const isVec = !dirty && lanes >= idealLanes;
  const accent = dirty ? pal.blue : (isGather ? pal.orange : (isVec ? pal.teal : pal.orange));

  if (is2D) {
    const isCol = pre.layoutOrder === 'col';
    const cols = 8, rows = 4;
    const cw = 16, ch = 12, gx = 2, gy = 2;
    const x0 = 14, y0 = 20;
    const gridW = cols * (cw + gx) - gx;

    els.push(`<text x="${x0}" y="13" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${isCol ? pal.orange : pal.muted}">${escXml((pre.inputs && pre.inputs[0]) || 'mat')} [4x8 · ${isCol ? 'col-jump' : 'row-seq'}]</text>`);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cx = x0 + c * (cw + gx);
        const cy = y0 + r * (ch + gy);
        els.push(`<rect x="${cx}" y="${cy}" width="${cw}" height="${ch}" rx="2" fill="${isCol ? pal.orangeFill : pal.soft}" stroke="${pal.hair}" stroke-width="0.7"/>`);
      }
    }

    if (!isCol && isVec) {
      const ys = Array.from({ length: rows }, (_, r) => y0 + r * (ch + gy));
      els.push(
        `<rect x="${x0}" y="${ys[0]}" width="${gridW}" height="${ch}" rx="2" fill="${accent}" opacity="0.88">` +
          `<animate attributeName="y" values="${ys.join(';')}" dur="1.6s" calcMode="discrete" repeatCount="indefinite"/>` +
        `</rect>`
      );
    } else {
      const xs = [], ys = [];
      for (let s = 0; s < 8; s++) {
        const r = isCol ? (s % rows) : Math.floor(s / cols);
        const c = isCol ? Math.floor(s / rows) : (s % cols);
        xs.push(x0 + c * (cw + gx));
        ys.push(y0 + r * (ch + gy));
      }
      els.push(
        `<rect x="${xs[0]}" y="${ys[0]}" width="${cw}" height="${ch}" rx="2" fill="${accent}">` +
          `<animate attributeName="x" values="${xs.join(';')}" dur="1.8s" calcMode="discrete" repeatCount="indefinite"/>` +
          `<animate attributeName="y" values="${ys.join(';')}" dur="1.8s" calcMode="discrete" repeatCount="indefinite"/>` +
        `</rect>`
      );
    }

    const rx = x0 + gridW + 18;
    const rw = W - rx - 12;
    const rmid = rx + rw / 2;
    if (dirty || !post) {
      els.push(`<rect x="${rx}" y="38" width="${rw}" height="24" rx="12" fill="${pal.blueFill}" stroke="${pal.blue}" stroke-width="1.2" stroke-dasharray="4,3"/>`);
      els.push(`<text x="${rmid.toFixed(1)}" y="53" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${pal.blue}" text-anchor="middle">width ? — compile</text>`);
      return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
    }

    const dGap = idealLanes > 1 ? Math.min(20, (rw - 12) / (idealLanes - 1)) : 0;
    const bx = rx + (rw - dGap * (idealLanes - 1)) / 2;
    const rOn = idealLanes > 8 ? 3.2 : 4.5;
    const rOff = idealLanes > 8 ? 2.4 : 3.2;
    els.push(`<text x="${rmid.toFixed(1)}" y="31" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${pal.muted}" text-anchor="middle">${escXml(isaLabel)} ${lanes}/${idealLanes}</text>`);
    for (let i = 0; i < idealLanes; i++) {
      const dx = (bx + i * dGap).toFixed(1);
      if (i < lanes) {
        els.push(
          `<circle cx="${dx}" cy="50" r="${rOn}" fill="${accent}">` +
            `<animate attributeName="opacity" values="0.35;1;0.35" dur="0.7s" repeatCount="indefinite"/>` +
          `</circle>`
        );
      } else {
        els.push(`<circle cx="${dx}" cy="50" r="${rOff}" fill="none" stroke="${pal.hair}" stroke-width="1.2"/>`);
      }
    }
  } else {
    const lx = 44, tw = W - lx - 10;
    const cellW = tw / 16;
    const inY = 19, inH = 14;

    const elemBytes = (pre && pre.elemBytes) || 4;
    const effUtilTop = measuredUtil != null
      ? Math.min(1, Math.max(0.0625, Number(measuredUtil)))
      : (assumedStrideElems != null
        ? computeAssumedMemoryUtil(stride, elemBytes, 64)
        : (post && post.cacheUtil != null ? post.cacheUtil : 1));
    const effStepBytes = assumedStrideElems != null ? (stride * elemBytes) : ((post && post.stepBytes) || stride * elemBytes);
    const topNote = dirty || !post
      ? (assumedStrideElems != null
        ? `PRE · stride ${effStepBytes}B · ${Math.round((1 - effUtilTop) * 100)}% line wasted (assumed s=${stride})`
        : `PRE · ${pre.shape} · stride ${pre.strideBytes || stride * elemBytes}B`)
      : (isGather && assumedStrideElems == null
        ? `AoS ${effStepBytes}B · gather/perm x${bn.gatherScatterOps || 0} (baseline: 0)`
        : (assumedStrideElems != null
          ? `stride ${effStepBytes}B · ${Math.round((1 - effUtilTop) * 100)}% line wasted (assumed s=${stride})`
          : (stride > 1
            ? `stride ${effStepBytes}B · ${Math.round((1 - effUtilTop) * 100)}% line wasted (baseline: ${elemBytes}B)`
            : (isVec ? `64B contiguous · ${lanes}/${idealLanes} ${isaLabel} (baseline: ${idealLanes}/${idealLanes})` : `scalar ${lanes}/${idealLanes} · ${Math.max(0, idealLanes - lanes)} lanes idle (baseline: ${idealLanes}/${idealLanes})`))));
    const topFill = (assumedStrideElems != null && effUtilTop < 0.5) ? pal.orange : accent;
    els.push(`<text x="${lx}" y="12" font-family="ui-monospace,Consolas,monospace" font-size="8.8" font-weight="700" fill="${topFill}">${escXml(topNote)}</text>`);
    els.push(`<text x="${lx - 5}" y="${inY + 10}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${pal.muted}" text-anchor="end">64B</text>`);
    els.push(`<rect x="${lx}" y="${inY}" width="${tw}" height="${inH}" rx="3" fill="${(stride > 1 || isGather) ? pal.orangeFill : pal.soft}" stroke="${(stride > 1 || isGather) ? pal.orange : pal.hair}" stroke-width="0.8"/>`);

    const winElems = (isVec && !isGather) ? Math.min(16, idealLanes) : 1;
    const winW = Math.max(6, winElems * cellW - 2);
    const xs = [];
    for (let idx = 0; idx < 16; idx += Math.max(1, winElems * Math.max(1, stride))) {
      xs.push((lx + idx * cellW + 1).toFixed(1));
    }
    if (xs.length === 1) xs.push(xs[0]);
    const dur = isVec ? '1.2s' : (stride > 1 ? '1.2s' : '2.4s');
    els.push(
      `<rect x="${xs[0]}" y="${inY + 1.5}" width="${winW.toFixed(1)}" height="${inH - 3}" rx="2" fill="${accent}">` +
        `<animate attributeName="x" values="${xs.join(';')}" dur="${dur}" calcMode="discrete" repeatCount="indefinite"/>` +
      `</rect>`
    );

    const midY = 60;
    if (dirty || !post) {
      els.push(`<rect x="88" y="${midY - 11}" width="204" height="22" rx="11" fill="${pal.blueFill}" stroke="${pal.blue}" stroke-width="1.2" stroke-dasharray="4,3"/>`);
      els.push(`<text x="190" y="${midY + 3.5}" font-family="ui-monospace,Consolas,monospace" font-size="9.5" font-weight="700" fill="${pal.blue}" text-anchor="middle">width ? — compile to observe</text>`);
      return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
    }

    const dotGap = idealLanes > 1 ? Math.min(34, (tw - 48) / (idealLanes - 1)) : 0;
    const bankX = lx + (tw - dotGap * (idealLanes - 1)) / 2;
    const rOn = idealLanes > 8 ? 3.5 : 5;
    const rOff = idealLanes > 8 ? 2.5 : 3.5;
    els.push(`<text x="${lx - 5}" y="${midY + 3}" font-family="ui-monospace,Consolas,monospace" font-size="${isaLabel.length > 5 ? '7.4' : '8.2'}" font-weight="700" fill="${pal.muted}" text-anchor="end">${escXml(isaLabel.toLowerCase())}</text>`);
    for (let i = 0; i < idealLanes; i++) {
      const cx = (bankX + i * dotGap).toFixed(1);
      if (i < lanes) {
        els.push(
          `<circle cx="${cx}" cy="${midY}" r="${rOn}" fill="${accent}">` +
            `<animate attributeName="opacity" values="0.35;1;0.35" dur="0.7s" repeatCount="indefinite"/>` +
          `</circle>`
        );
      } else {
        els.push(`<circle cx="${cx}" cy="${midY}" r="${rOff}" fill="none" stroke="${pal.hair}" stroke-width="1.3"/>`);
      }
    }
    if (post.guardBranches > 0) {
      els.push(`<polygon points="54,${midY - 5} 59,${midY} 54,${midY + 5} 49,${midY}" fill="${pal.plum}"/>`);
    }
  }

  // Bottom 3-Axis Hardware Peak Baseline Gauges (CPU POST + optional Before Ghost Markers)
  const baseUtil = post.cacheUtil != null ? post.cacheUtil : 1;
  const cacheUtil = measuredUtil != null
    ? Math.min(1, Math.max(0.0625, Number(measuredUtil)))
    : (assumedStrideElems != null
      ? computeAssumedMemoryUtil(assumedStrideElems, pre.elemBytes || 4, 64)
      : baseUtil);
  const ai = bn.arithIntensity != null ? bn.arithIntensity : 0.25;
  const cleanEff = isGather ? Math.max(0.08, 1 / (1 + (bn.gatherScatterOps || 0) / 4)) : Math.min(1, ai / 1.5);

  let baseCacheUtil = null, baseSimdFrac = null, baseCleanEff = null;
  if (basePost) {
    baseCacheUtil = basePost.cacheUtil != null ? basePost.cacheUtil : 1;
    baseSimdFrac = Math.min(1, (basePost.lanes || 1) / idealLanes);
    const bBn = basePost.bottleneck || {};
    const bIsGather = bBn.primary === 'gather-scatter';
    baseCleanEff = bIsGather
      ? Math.max(0.08, 1 / (1 + (bBn.gatherScatterOps || 0) / 4))
      : Math.min(1, (bBn.arithIntensity || 0) / 1.5);
  }

  renderBaselineGaugeSvg(els, W, 90, [
    {
      label: 'Cache',
      frac: cacheUtil,
      baseFrac: baseCacheUtil,
      color: cacheUtil >= 0.9 ? pal.teal : pal.orange,
      textColor: cacheUtil >= 0.9 ? pal.teal : pal.orange,
      valueText: `${Number((cacheUtil * 100).toFixed(1))}% (s${stride})`
    },
    {
      label: 'SIMD',
      frac: Math.min(1, lanes / idealLanes),
      baseFrac: baseSimdFrac,
      color: lanes >= idealLanes && !isGather ? pal.teal : pal.orange,
      textColor: lanes >= idealLanes && !isGather ? pal.teal : pal.orange,
      valueText: `${lanes}/${idealLanes}${isGather ? ' (gather!)' : ''}`
    },
    {
      label: isGather ? 'Clean' : 'Roof',
      frac: cleanEff,
      baseFrac: baseCleanEff,
      color: isGather ? pal.orange : (ai >= 0.5 ? pal.teal : pal.blue),
      textColor: isGather ? pal.orange : (ai >= 0.5 ? pal.teal : pal.blue),
      valueText: isGather ? `tax x${bn.gatherScatterOps || 0}` : `AI ${ai} F/B`
    }
  ], pal);

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
}

export function renderHoverSvgDataUri(opts) {
  const svg = renderHoverSvg(opts);
  return 'data:image/svg+xml;base64,' + Buffer.from(svg, 'utf8').toString('base64');
}

/**
 * Zero-JS Runtime 3-Axis Hover SVG for Python (`.py`) and External Profiler Overlay lines.
 */
export function renderOverlayHoverSvg({ entry, source = 'overlay', dark = false }) {
  const W = 380;
  const H = 112;
  const pal = getPalette(dark);
  const els = [];
  els.push(`<rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" rx="8" fill="${pal.bg}" stroke="${pal.hair}"/>`);

  const pct = entry?.pctTime != null ? Math.max(0, Math.min(100, Number(entry.pctTime))) : null;
  const isCrit = Boolean(entry?.critical);
  const tag = String(entry?.tag || (isCrit ? 'critical hotspot' : 'off-critical-path'));
  const detail = String(entry?.detail || '');
  const accent = isCrit ? pal.red : pal.muted;

  const hdrText = `${isCrit ? 'CRIT' : 'OFF-CRIT'} · ${source}${pct !== null ? ' · ' + pct.toFixed(1) + '% wall' : ''}`;
  els.push(`<text x="14" y="16" font-family="ui-monospace,Consolas,monospace" font-size="9.5" font-weight="700" fill="${accent}">${escXml(hdrText)}</text>`);
  els.push(`<text x="14" y="30" font-family="ui-monospace,Consolas,monospace" font-size="8.6" font-weight="600" fill="${pal.ink}">${escXml(tag.slice(0, 56))}</text>`);

  // Extract optional HBM/GPU/SM % from tag if present
  const gpuM = tag.match(/(?:GPU|HBM|SM)\s+(\d+)%/i);
  const hwUtil = gpuM ? Math.min(1, parseInt(gpuM[1], 10) / 100) : (isCrit ? 0.85 : 0.12);
  const hwLabel = gpuM ? gpuM[0] : (isCrit ? 'Hot Path' : 'Low Share');
  const wallFrac = pct !== null ? Math.max(0.03, pct / 100) : (isCrit ? 0.5 : 0.05);
  const critFrac = isCrit ? 1.0 : 0.1;

  renderBaselineGaugeSvg(els, W, 42, [
    {
      label: 'Wall',
      frac: wallFrac,
      color: isCrit ? pal.red : pal.muted,
      textColor: isCrit ? pal.red : pal.muted,
      valueText: pct !== null ? `${pct.toFixed(1)}% time` : (isCrit ? 'critical' : 'skip')
    },
    {
      label: 'HW',
      frac: hwUtil,
      color: isCrit ? pal.orange : pal.blue,
      textColor: isCrit ? pal.orange : pal.blue,
      valueText: hwLabel
    },
    {
      label: 'Gate',
      frac: critFrac,
      color: isCrit ? pal.red : pal.teal,
      textColor: isCrit ? pal.red : pal.teal,
      valueText: isCrit ? 'OPTIMIZE' : 'SKIP OPT'
    }
  ], pal);

  if (detail) {
    const clipped = detail.length > 58 ? `${detail.slice(0, 57).trimEnd()}…` : detail;
    els.push(`<text x="14" y="102" font-family="ui-monospace,Consolas,monospace" font-size="8.2" fill="${pal.blue}">Fix: ${escXml(clipped)}</text>`);
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
}

export function renderOverlayHoverSvgDataUri(opts) {
  const svg = renderOverlayHoverSvg(opts);
  return 'data:image/svg+xml;base64,' + Buffer.from(svg, 'utf8').toString('base64');
}
