/**
 * mouselens · Shared 30fps Low-Cost Canvas Micro-Scope (`packages/viz/micro-scope.js`)
 * Works identically inside VS Code WebviewView and Standalone Browser Tooltip.
 * Supports:
 *   - PRE uncompiled preview (neutral dashed `?` width — zero compiler speculation)
 *   - POST observed CPU 1D / AoS / 2D + 3-Axis Hardware Peak Baseline Gauges (Cache / SIMD / Clean-Roof)
 *   - POST observed GPU CUDA (128B sector / 32-bank / Warp32) + 3-Axis Peak Baseline Gauges (Mem-Bank / Warp / Roof)
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.MouseLensScope = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  const SCOPE_WIDTH = 396;
  const SCOPE_HEIGHT = 164;

  function computeAssumedMemoryUtil(assumedStrideElems, elemBytes, lineBytes) {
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

  function computeDynamicSmemOccupancy(opts) {
    const o = opts || {};
    const key = String(o.arch || 'sm_86').toLowerCase().replace(/^compute_/, 'sm_');
    const spec = SM_SPECS[key] || SM_SPECS.sm_86;
    const warpsPerBlock = Math.max(1, Math.ceil((Number(o.blockThreads) || 256) / 32));
    const regsAligned = Math.max(8, Math.ceil((Number(o.registers) || 8) / 8) * 8);
    const maxWarpsByRegs = Math.floor(spec.maxRegsPerSm / (regsAligned * 32));
    const totalSmemBytes = Math.max(0, (Number(o.staticSmemBytes) || 0) + (Number(o.dynamicSmemBytes) || 0));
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

  function readPalette(doc) {
    const cs = getComputedStyle(doc.documentElement);
    const g = (k, fb) => cs.getPropertyValue(k).trim() || fb;
    return {
      soft: g('--soft', '#F1F5F9'),
      muted: g('--muted', '#64748B'),
      hair: g('--hair', '#E2E8F0'),
      border: g('--border', '#CBD5E1'),
      navy: g('--navy', '#13294B'),
      blue: g('--blue', '#0B6E99'),
      blueFill: g('--blue-fill', '#EDF6FB'),
      teal: g('--teal', '#0F766E'),
      tealFill: g('--teal-fill', '#ECF7F5'),
      plum: g('--plum', '#5B4B8A'),
      plumFill: g('--plum-fill', '#F3F1FA'),
      orange: g('--orange', '#C2590A'),
      orangeFill: g('--orange-fill', '#FDF3EA')
    };
  }

  function drawMicroScope(canvas, state, simTime) {
    if (!canvas || !state || !state.pre) return;
    const {
      pre,
      post = null,
      basePost = null,
      hardware = null,
      dirty = false,
      overlap = false,
      assumedStrideElems = null,
      assumedDynamicSmemBytes = null,
      measuredUtil = null,
      measuredActiveLanes = null
    } = state;
    const targetKind = state.targetKind || (state.loop && state.loop.targetKind) || (pre.shape === 'gpu-map' || pre.shape === 'shared-tile' ? 'gpu' : 'cpu');
    const C = readPalette(canvas.ownerDocument || document);

    const dpr = Math.min(2, (typeof window !== 'undefined' ? window.devicePixelRatio : 1) || 1);
    const W = SCOPE_WIDTH, H = SCOPE_HEIGHT;
    if (canvas.width !== W * dpr || canvas.height !== H * dpr) {
      canvas.width = W * dpr;
      canvas.height = H * dpr;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    // Helper: 3-bar Baseline Comparison Gauge vs 100% Hardware Ideal Peak (+ Before->After Ghost Marker)
    function drawBaselineGauges(y0, rows) {
      const lx = 44, barW = W - lx - 96;
      ctx.save();
      ctx.strokeStyle = C.border;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(lx + barW, y0 - 2);
      ctx.lineTo(lx + barW, y0 + rows.length * 16 - 2);
      ctx.stroke();
      ctx.restore();

      rows.forEach((row, idx) => {
        const y = y0 + idx * 16;
        ctx.font = '700 9px monospace';
        ctx.fillStyle = C.muted;
        ctx.textAlign = 'right';
        ctx.fillText(row.label, lx - 6, y + 9);
        ctx.textAlign = 'left';

        ctx.fillStyle = C.soft;
        ctx.fillRect(lx, y + 1, barW, 10);
        ctx.strokeStyle = C.hair;
        ctx.lineWidth = 0.8;
        ctx.strokeRect(lx, y + 1, barW, 10);

        const frac = Math.max(0.03, Math.min(1, row.frac));
        const curX = lx + barW * frac;
        ctx.fillStyle = row.color;
        ctx.fillRect(lx, y + 1, barW * frac, 10);

        if (row.baseFrac != null && Number.isFinite(Number(row.baseFrac))) {
          const bf = Math.max(0.03, Math.min(1, Number(row.baseFrac)));
          const baseX = lx + barW * bf;
          ctx.save();
          if (Math.abs(curX - baseX) >= 1.5) {
            ctx.strokeStyle = curX > baseX ? C.teal : C.orange;
            ctx.lineWidth = 1.4;
            ctx.setLineDash([2, 1.5]);
            ctx.beginPath();
            ctx.moveTo(baseX, y + 6);
            ctx.lineTo(curX, y + 6);
            ctx.stroke();
            ctx.setLineDash([]);
          }
          ctx.strokeStyle = C.navy;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(baseX, y - 0.5);
          ctx.lineTo(baseX, y + 12.5);
          ctx.stroke();
          ctx.restore();
        }

        ctx.font = '700 9px monospace';
        ctx.fillStyle = row.textColor || C.navy;
        ctx.fillText(row.valueText, lx + barW + 6, y + 9.5);
      });
    }

    // =========================================================================
    // GPU CUDA VISUALIZER (PRE & POST)
    // =========================================================================
    if (targetKind === 'gpu') {
      const lx = 44, tw = W - lx - 10;
      const cw = tw / 32;
      const isBank = pre.shape === 'shared-tile';
      const memY = 18, memH = 15;

      ctx.font = '700 9.5px monospace';
      ctx.fillStyle = C.muted;
      ctx.textAlign = 'right';
      ctx.fillText(isBank ? '32bank' : '128B', lx - 6, 28);
      ctx.textAlign = 'left';

      if (dirty || !post) {
        const preEb = (pre && pre.elemBytes) || 4;
        const preStride = assumedStrideElems != null ? Math.max(1, Number(assumedStrideElems)) : (pre.strideElems || 1);
        const preUtil = assumedStrideElems != null ? computeAssumedMemoryUtil(preStride, preEb, 128) : null;
        const preStrided = preUtil != null && preUtil < 0.5;
        ctx.fillStyle = preStrided ? C.orange : C.blue;
        const preHdr = isBank
          ? 'PRE · shared-tile (' + (pre.sharedCols || 32) + ' cols)'
          : (assumedStrideElems != null
            ? 'PRE · stride ' + (preStride * preEb) + 'B · ' + Math.round((1 - preUtil) * 100) + '% wasted (assumed s=' + preStride + ')'
            : 'PRE · global stride ' + preStride + '×' + preEb + 'B');
        ctx.fillText(preHdr, lx, 11);
        for (let i = 0; i < 32; i++) {
          const x = lx + i * cw;
          const used = preStrided ? (i % Math.min(32, preStride) === 0) : false;
          ctx.fillStyle = preStrided ? (used ? C.orange : C.orangeFill) : (assumedStrideElems === 1 ? C.tealFill : C.soft);
          ctx.fillRect(x + 0.5, memY, cw - 1, memH);
          ctx.strokeStyle = preStrided ? (used ? C.orange : C.hair) : (assumedStrideElems === 1 ? C.teal : C.hair);
          ctx.lineWidth = 0.7;
          ctx.strokeRect(x + 0.5, memY, cw - 1, memH);
        }
        const bw = 248, bh = 24, bx = lx + (tw - bw) / 2, by = 60;
        ctx.save();
        ctx.fillStyle = C.blueFill;
        ctx.strokeStyle = C.blue;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.roundRect(bx, by, bw, bh, 12); ctx.fill(); ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = '700 10px monospace';
        ctx.fillStyle = C.blue;
        ctx.textAlign = 'center';
        ctx.fillText('warp / ptxas ? — compile to observe', lx + tw / 2, by + 15);
        ctx.restore();
        return;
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

      const totalBeats = isDiv ? 2 : (isStrided ? 8 : (isBank && bankWay > 1 ? 8 : 1));
      const beatDur = isCompute ? 0.35 : (totalBeats === 1 ? 0.7 : 0.42);
      const tb = simTime / beatDur;
      const beat = Math.floor(tb) % totalBeats;
      const phase = tb - Math.floor(tb);
      const pulse = Math.sin(phase * Math.PI);

      const whatIfSuffix = measuredUtil != null
        ? ' [measured]'
        : (assumedStrideElems != null ? ' [what-if s=' + assumedStrideElems + ']' : '');
      const costLabel = dynOcc
        ? ('dyn smem ' + Math.round(dynOcc.totalSmemBytes / 1024) + 'KB · occ ' + dynOcc.occupancyPct + '%' + (dynOcc.requiresOptInSmem ? ' (>48KB opt-in!)' : ''))
        : (isBank
          ? (bankWay > 1 ? bankWay + '-way serial on Bank 0  (baseline: 1-way)' : '1-way conflict-free across 32 banks  (baseline: 1-way)')
          : (isStrided
            ? 'tx ' + (beat + 1) + '/' + Math.max(2, Math.round(1 / Math.max(0.03125, sectorUtil))) + ' sectors for 1 warp' + whatIfSuffix
            : (isDiv
              ? (measuredActiveLanes != null ? 'diverged ' + activeLanes.toFixed(1) + '/32w [measured]' : 'pass ' + (beat + 1) + '/2 serialized  (baseline: 1× pass)')
              : '1× 128B sector · 32/32 threads' + (whatIfSuffix || '  (baseline: 1× tx)'))));
      ctx.fillStyle = (isStrided || isDiv || (isBank && bankWay > 1) || (dynOcc && dynOcc.occupancyPct < 50)) ? C.orange : C.teal;
      ctx.fillText(costLabel, lx, 11);

      for (let i = 0; i < 32; i++) {
        const x = lx + i * cw;
        let fill = C.soft, stroke = C.hair;
        if (isBank) {
          if (bankWay > 1) {
            fill = i === 0 ? C.orange : C.soft;
            stroke = i === 0 ? C.orange : C.hair;
          } else {
            fill = C.teal; stroke = C.teal;
          }
        } else if (isStrided) {
          const used = (i % 8 === 0);
          fill = used ? C.orange : C.orangeFill;
          stroke = used ? C.orange : C.hair;
        } else {
          fill = C.teal; stroke = C.teal;
        }
        ctx.fillStyle = fill;
        if (!isStrided && !(isBank && bankWay > 1)) ctx.globalAlpha = 0.25 + 0.55 * pulse;
        ctx.fillRect(x + 0.5, memY, cw - 1, memH);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = stroke; ctx.lineWidth = 0.7;
        ctx.strokeRect(x + 0.5, memY, cw - 1, memH);
      }

      const wy = 64;
      ctx.fillStyle = C.muted; ctx.textAlign = 'right';
      ctx.fillText('warp32', lx - 6, wy + 3);
      ctx.textAlign = 'left';

      for (let t = 0; t < 32; t++) {
        const tx = lx + t * cw + cw / 2;
        let active = true;
        if (isDiv) active = (t % 2) === beat;
        else if (isStrided) active = Math.floor(t / 4) === beat;
        else if (isBank && bankWay > 1) active = (t % 8) === beat;

        const bad = isDiv || isStrided || (isBank && bankWay > 1);
        const col = bad ? C.orange : C.teal;

        if (active) {
          const targetX = (isBank && bankWay > 1)
            ? (lx + cw / 2)
            : (isStrided ? lx + ((t % 4) * 8) * cw + cw / 2 : tx);
          ctx.strokeStyle = col;
          ctx.globalAlpha = 0.3;
          ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(targetX, memY + memH + 1); ctx.lineTo(tx, wy - 5); ctx.stroke();
          ctx.globalAlpha = 0.4 + 0.6 * pulse;
          ctx.fillStyle = col;
          ctx.beginPath(); ctx.arc(tx, wy, 3.2 + 1.0 * pulse, 0, Math.PI * 2); ctx.fill();
          ctx.globalAlpha = 1;
        } else {
          ctx.strokeStyle = C.border; ctx.lineWidth = 0.9;
          ctx.beginPath(); ctx.arc(tx, wy, 2.3, 0, Math.PI * 2); ctx.stroke();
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
        const bAi = (basePost.bottleneck && basePost.bottleneck.arithIntensity) || 0;
        baseRoofFrac = Math.min(1, Math.log10(1 + bAi * 4) / Math.log10(1 + 40));
      }
      drawBaselineGauges(96, [
        {
          label: isBank ? 'Bank' : 'Mem',
          frac: memEff,
          baseFrac: baseMemEff,
          color: memEff >= 0.9 ? C.teal : C.orange,
          textColor: memEff >= 0.9 ? C.teal : C.orange,
          valueText: isBank
            ? (bankWay === 1 ? '100% (1w)' : Math.round(memEff * 100) + '% (' + bankWay + 'w!)')
            : (Math.round(memEff * 100) + '% (' + Math.round(1 / Math.max(0.03125, memEff)) + '× tx)')
        },
        {
          label: dynOcc ? 'Occ' : 'Warp',
          frac: dynOcc ? (dynOcc.occupancyPct / 100) : laneEff,
          baseFrac: dynOcc ? null : baseLaneEff,
          color: (dynOcc ? dynOcc.occupancyPct >= 50 : laneEff >= 0.9) ? C.teal : C.orange,
          textColor: (dynOcc ? dynOcc.occupancyPct >= 50 : laneEff >= 0.9) ? C.teal : C.orange,
          valueText: dynOcc
            ? (dynOcc.occupancyPct + '% (' + Math.round(dynOcc.totalSmemBytes / 1024) + 'KB)')
            : (activeLanes + '/32 (' + (isDiv ? (measuredActiveLanes != null ? 'measured' : '2× pass') : '1× pass') + ')')
        },
        {
          label: 'Roof',
          frac: roofFrac,
          baseFrac: baseRoofFrac,
          color: isCompute ? C.teal : C.blue,
          textColor: isCompute ? C.teal : C.blue,
          valueText: 'AI ' + (bn.arithIntensity != null ? bn.arithIntensity : 0) + (post.usesTensorCore ? ' [TC]' : (isCompute ? ' [Peak]' : ' [Mem]'))
        }
      ]);
      return;
    }

    // =========================================================================
    // CPU VISUALIZER: 1D / AoS / 2D + Dynamic SIMD + 3-Axis Baseline Gauges
    // =========================================================================
    const elemBytes = (pre && pre.elemBytes) || 4;
    const hwRegBits = (hardware && hardware.regBits) || ((post && post.regBits >= 512) ? 512 : 256);
    const idealLanes = Math.max(1, Math.round(hwRegBits / (elemBytes * 8)));
    const isaLabel = (hardware && hardware.isaLabel) || (hwRegBits >= 512 ? 'AVX-512' : (hwRegBits <= 128 ? 'NEON' : 'AVX2'));
    const is2D = pre.dims === 2;
    const isMap = pre.shape === 'map';
    const rawStride = dirty ? pre.strideElems : (post ? post.strideElems : pre.strideElems);
    const stride = assumedStrideElems != null ? Math.max(1, Number(assumedStrideElems)) : rawStride;
    const effLanes = dirty ? 1 : (post ? ((post.guardBranches > 0 && overlap) ? 1 : post.lanes) : 1);
    const bn = (!dirty && post && post.bottleneck) ? post.bottleneck : { primary: 'mem-bw', arithIntensity: 0.25, gatherScatterOps: 0 };
    const isGather = !dirty && bn.primary === 'gather-scatter';
    const isVec = !dirty && effLanes >= idealLanes;
    const accent = dirty ? C.blue : (isGather ? C.orange : (isVec ? C.teal : C.orange));
    const accentFill = dirty ? C.blueFill : (isGather ? C.orangeFill : (isVec ? C.tealFill : C.orangeFill));

    if (is2D) {
      const isCol = pre.layoutOrder === 'col';
      const cols = 8, rows = 4, cw = 18, ch = 13, gx = 2, gy = 2;
      const x0 = 44, y0 = 18;
      const total = isCol ? 32 : (isVec ? 4 : 32);
      const cur = Math.floor(simTime / (isVec && !isCol ? 0.45 : 0.16)) % total;
      const pulse = Math.sin(((simTime / 0.45) % 1) * Math.PI);

      ctx.font = '700 9.5px monospace';
      ctx.fillStyle = dirty ? C.blue : (isCol ? C.orange : C.teal);
      ctx.fillText((pre.inputs && pre.inputs[0] ? pre.inputs[0] : 'mat') + ' [4×8]  ' + (isCol ? 'col-jump (baseline: row-seq)' : 'row-seq contiguous'), x0, 11);

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const hit = (!isCol && isVec)
            ? (r === cur)
            : (isCol ? (r === cur % rows && c === Math.floor(cur / rows)) : (r === Math.floor(cur / cols) && c === cur % cols));
          ctx.fillStyle = hit ? accent : (isCol ? C.orangeFill : C.soft);
          ctx.strokeStyle = hit ? accent : C.hair;
          ctx.fillRect(x0 + c * (cw + gx), y0 + r * (ch + gy), cw, ch);
          ctx.strokeRect(x0 + c * (cw + gx), y0 + r * (ch + gy), cw, ch);
        }
      }
      const rx = x0 + cols * (cw + gx) + 18;
      const rw = W - rx - 10;
      if (dirty || !post) {
        ctx.save();
        ctx.fillStyle = C.blueFill; ctx.strokeStyle = C.blue; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.roundRect(rx, 38, rw, 24, 12); ctx.fill(); ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = '700 9.5px monospace'; ctx.fillStyle = C.blue; ctx.textAlign = 'center';
        ctx.fillText('width ? — compile', rx + rw / 2, 53);
        ctx.restore();
        return;
      }
      const dGap = idealLanes > 1 ? Math.min(20, (rw - 12) / (idealLanes - 1)) : 0;
      const bx = rx + (rw - dGap * (idealLanes - 1)) / 2;
      ctx.textAlign = 'center'; ctx.fillStyle = C.muted;
      ctx.fillText(isaLabel + ' ' + effLanes + '/' + idealLanes, rx + rw / 2, 34);
      for (let i = 0; i < idealLanes; i++) {
        if (i < effLanes) {
          ctx.fillStyle = accent; ctx.globalAlpha = 0.35 + 0.65 * pulse;
          ctx.beginPath(); ctx.arc(bx + i * dGap, 54, (idealLanes > 8 ? 3.2 : 4.5) + 1.0 * pulse, 0, Math.PI * 2); ctx.fill(); ctx.globalAlpha = 1;
        } else {
          ctx.strokeStyle = C.border; ctx.beginPath(); ctx.arc(bx + i * dGap, 54, idealLanes > 8 ? 2.4 : 3.2, 0, Math.PI * 2); ctx.stroke();
        }
      }
      ctx.textAlign = 'left';
    } else {
      const N = 32, lx = 44, tw = W - lx - 10, gap = 6, clW = (tw - gap) / 2, cw = clW / 16;
      const cxOf = i => lx + (i < 16 ? 0 : clW + gap) + (i % 16) * cw;
      const effStepLanes = isGather ? 4 : effLanes;
      const steps = isGather ? 2 : (isVec ? (isMap ? 4 : 5) : Math.max(1, Math.ceil(N / Math.max(1, stride))));
      const beatDur = dirty ? 0.32 : (isVec ? 0.42 : 0.24);
      const tb = simTime / beatDur;
      const cur = Math.floor(tb) % steps;
      const phase = tb - Math.floor(tb);
      const pulse = Math.sin(phase * Math.PI);
      const isMerge = !dirty && !isMap && isVec && !isGather && cur === 4;

      const act = [];
      if (!isMerge) {
        for (let lIdx = 0; lIdx < effStepLanes; lIdx++) {
          const idx = isGather ? (lIdx * 8 + cur * 4) : (cur * effStepLanes + lIdx) * Math.max(1, stride);
          if (idx < N) act.push(idx);
        }
      }
      const actSet = new Set(act);

      ctx.font = '700 9.5px monospace';
      if (dirty || !post) {
        const preUtil = assumedStrideElems != null ? computeAssumedMemoryUtil(stride, elemBytes, 64) : null;
        ctx.fillStyle = (preUtil != null && preUtil < 0.5) ? C.orange : C.blue;
        const preNote = assumedStrideElems != null
          ? 'PRE · stride ' + (stride * elemBytes) + 'B · ' + Math.round((1 - preUtil) * 100) + '% line wasted (assumed s=' + stride + ')'
          : 'PRE · ' + pre.shape + ' · stride ' + pre.strideBytes + 'B' + (pre.layoutOrder === 'aos' ? ' (AoS)' : '');
        ctx.fillText(preNote, lx, 11);
      } else {
        const effUtil = measuredUtil != null
          ? Math.min(1, Math.max(0.0625, Number(measuredUtil)))
          : (assumedStrideElems != null ? computeAssumedMemoryUtil(stride, elemBytes, 64) : (post.cacheUtil != null ? post.cacheUtil : 1));
        const effStepBytes = assumedStrideElems != null ? (stride * elemBytes) : (post.stepBytes || stride * elemBytes);
        ctx.fillStyle = (isGather || stride > 1 || !isVec) ? C.orange : C.teal;
        const topNote = isGather && assumedStrideElems == null
          ? 'AoS ' + effStepBytes + 'B stride · gather/perm ×' + (bn.gatherScatterOps || 0) + '  (baseline: 0)'
          : (assumedStrideElems != null
            ? 'stride ' + effStepBytes + 'B · ' + Math.round((1 - effUtil) * 100) + '% line wasted (assumed s=' + stride + ')'
            : (stride > 1
              ? 'stride ' + effStepBytes + 'B · ' + Math.round((1 - effUtil) * 100) + '% line wasted  (baseline: ' + elemBytes + 'B)'
              : (isVec
                ? '64B contiguous · ' + effLanes + '/' + idealLanes + ' ' + isaLabel + '  (baseline: ' + idealLanes + '/' + idealLanes + ')'
                : 'scalar ' + effLanes + '/' + idealLanes + ' · ' + Math.max(0, idealLanes - effLanes) + ' lanes idle  (baseline: ' + idealLanes + '/' + idealLanes + ')')));
        ctx.fillText(topNote, lx, 11);
      }

      ctx.fillStyle = C.muted; ctx.textAlign = 'right';
      ctx.fillText('64B×2', lx - 6, 30); ctx.textAlign = 'left';
      for (let c = 0; c < 2; c++) {
        const bx = lx + c * (clW + gap);
        ctx.fillStyle = (stride > 1 || isGather) ? C.orangeFill : C.soft;
        ctx.strokeStyle = (stride > 1 || isGather) ? C.orange : C.hair;
        ctx.fillRect(bx, 18, clW, 15); ctx.strokeRect(bx, 18, clW, 15);
      }
      for (let i = 0; i < N; i++) {
        if (actSet.has(i)) { ctx.fillStyle = accent; ctx.fillRect(cxOf(i) + 0.6, 19, cw - 1.2, 13); }
      }

      const midY = 64;
      const dGap = idealLanes > 1 ? Math.min(34, (tw - 48) / (idealLanes - 1)) : 0;
      const bankX = lx + (tw - dGap * (idealLanes - 1)) / 2;
      if (dirty || !post) {
        const bw = 216, bh = 22, bx = lx + (tw - bw) / 2;
        ctx.save();
        ctx.fillStyle = C.blueFill; ctx.strokeStyle = C.blue; ctx.lineWidth = 1.2; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.roundRect(bx, midY - bh / 2, bw, bh, 11); ctx.fill(); ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = '700 10px monospace'; ctx.fillStyle = C.blue; ctx.textAlign = 'center';
        ctx.fillText('width ? — compile to observe', lx + tw / 2, midY + 3.5);
        ctx.restore();
        return;
      }

      ctx.fillStyle = C.muted; ctx.textAlign = 'right';
      ctx.fillText(isaLabel.toLowerCase(), lx - 6, midY + 3); ctx.textAlign = 'left';
      if (post.guardBranches > 0) {
        const gx = lx + 12;
        ctx.fillStyle = overlap ? C.orange : C.plum;
        ctx.beginPath();
        ctx.moveTo(gx, midY - 5); ctx.lineTo(gx + 5, midY); ctx.lineTo(gx, midY + 5); ctx.lineTo(gx - 5, midY);
        ctx.closePath(); ctx.fill();
      }
      if (post.hasFma || post.hasBranchlessMask) {
        ctx.font = '700 9px monospace'; ctx.fillStyle = C.plum; ctx.textAlign = 'right';
        ctx.fillText(post.hasFma ? 'FMA' : 'MASK', W - 8, midY + 3); ctx.textAlign = 'left';
      }
      act.forEach((idx, li) => {
        if (li >= idealLanes) return;
        ctx.strokeStyle = accent; ctx.globalAlpha = 0.35;
        ctx.beginPath(); ctx.moveTo(cxOf(idx) + cw / 2, 34); ctx.lineTo(bankX + li * dGap, midY - 7); ctx.stroke();
        ctx.globalAlpha = 1;
      });
      for (let i = 0; i < idealLanes; i++) {
        const lit = i < effLanes;
        const col = isMerge ? C.plum : accent;
        if (lit) {
          ctx.fillStyle = col; ctx.globalAlpha = 0.35 + 0.65 * pulse;
          ctx.beginPath(); ctx.arc(bankX + i * dGap, midY, (idealLanes > 8 ? 3.5 : 4.8) + 1.1 * pulse, 0, Math.PI * 2); ctx.fill(); ctx.globalAlpha = 1;
        } else {
          ctx.strokeStyle = C.border; ctx.beginPath(); ctx.arc(bankX + i * dGap, midY, idealLanes > 8 ? 2.5 : 3.4, 0, Math.PI * 2); ctx.stroke();
        }
      }
    }

    // Bottom 3-Axis Hardware Peak Baseline Gauges (CPU POST + optional Before Ghost Markers)
    if (!dirty && post) {
      const baseUtil = post.cacheUtil != null ? post.cacheUtil : 1;
      const cacheUtil = measuredUtil != null
        ? Math.min(1, Math.max(0.0625, Number(measuredUtil)))
        : (assumedStrideElems != null
          ? computeAssumedMemoryUtil(assumedStrideElems, elemBytes, 64)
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
      drawBaselineGauges(96, [
        {
          label: 'Cache',
          frac: cacheUtil,
          baseFrac: baseCacheUtil,
          color: cacheUtil >= 0.9 ? C.teal : C.orange,
          textColor: cacheUtil >= 0.9 ? C.teal : C.orange,
          valueText: Math.round(cacheUtil * 100) + '% (s' + stride + ')'
        },
        {
          label: 'SIMD',
          frac: Math.min(1, effLanes / idealLanes),
          baseFrac: baseSimdFrac,
          color: effLanes >= idealLanes && !isGather ? C.teal : C.orange,
          textColor: effLanes >= idealLanes && !isGather ? C.teal : C.orange,
          valueText: effLanes + '/' + idealLanes + (isGather ? ' (gather!)' : (post.guardBranches > 0 && overlap ? ' (alias!)' : ''))
        },
        {
          label: isGather ? 'Clean' : 'Roof',
          frac: cleanEff,
          baseFrac: baseCleanEff,
          color: isGather ? C.orange : (ai >= 0.5 ? C.teal : C.blue),
          textColor: isGather ? C.orange : (ai >= 0.5 ? C.teal : C.blue),
          valueText: isGather ? ('tax ×' + (bn.gatherScatterOps || 0)) : ('AI ' + ai + ' F/B')
        }
      ]);
    }
  }

  return { SCOPE_WIDTH, SCOPE_HEIGHT, computeAssumedMemoryUtil, computeDynamicSmemOccupancy, drawMicroScope };
});
