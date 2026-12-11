/**
 * mouselens · Zero-JS Animated SVG Generator (`packages/viz/micro-svg.mjs`)
 * Emits a tiny SMIL-animated SVG safe for VS Code Hover Markdown (`data:image/svg+xml;base64,...`).
 * Supports:
 *   - CPU 1D 64B cache-line ribbon, AoS gather/scatter warning, and 2D 4×8 row/col mini-grid
 *   - GPU CUDA 128B global sector / 32-bank shared memory + warp32 divergence
 *   - Bottom 3-Axis Hardware Peak Baseline Gauges (with 100% dashed reference line)
 */

function escXml(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function renderBaselineGaugeSvg(els, W, y0, rows, pal) {
  const lx = 44;
  const barW = W - lx - 92;
  const lineEndY = y0 + rows.length * 15 - 2;
  els.push(`<line x1="${lx + barW}" y1="${y0 - 2}" x2="${lx + barW}" y2="${lineEndY}" stroke="${pal.border}" stroke-dasharray="2,2" stroke-width="1"/>`);

  rows.forEach((row, idx) => {
    const y = y0 + idx * 15;
    const frac = Math.max(0.03, Math.min(1, Number(row.frac) || 0));
    els.push(`<text x="${lx - 5}" y="${y + 8.5}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${pal.muted}" text-anchor="end">${escXml(row.label)}</text>`);
    els.push(`<rect x="${lx}" y="${y + 1}" width="${barW}" height="9" rx="1.5" fill="${pal.soft}" stroke="${pal.hair}" stroke-width="0.7"/>`);
    els.push(`<rect x="${lx}" y="${y + 1}" width="${(barW * frac).toFixed(1)}" height="9" rx="1.5" fill="${row.color}"/>`);
    els.push(`<text x="${lx + barW + 5}" y="${y + 8.5}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${row.textColor || pal.ink}">${escXml(row.valueText)}</text>`);
  });
}

export function renderHoverSvg({ pre, post = null, dirty = false, dark = false, targetKind = null }) {
  const kind = targetKind || ((pre && (pre.shape === 'gpu-map' || pre.shape === 'shared-tile')) ? 'gpu' : 'cpu');
  const showGauges = !dirty && Boolean(post);
  const W = 380;
  const H = showGauges ? 148 : 104;

  const pal = {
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
    plum: dark ? '#A78BFA' : '#5B4B8A'
  };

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
      els.push(`<text x="${lx}" y="12" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${pal.blue}">PRE · ${isBank ? 'shared-tile' : 'global s' + (pre.strideElems || 1)}</text>`);
      els.push(`<rect x="${lx}" y="${memY}" width="${tw}" height="${memH}" rx="2" fill="${pal.soft}" stroke="${pal.hair}" stroke-width="0.8"/>`);
      els.push(`<rect x="74" y="54" width="232" height="24" rx="12" fill="${pal.blueFill}" stroke="${pal.blue}" stroke-width="1.2" stroke-dasharray="4,3"/>`);
      els.push(`<text x="190" y="69" font-family="ui-monospace,Consolas,monospace" font-size="9.5" font-weight="700" fill="${pal.blue}" text-anchor="middle">width ? — compile to observe</text>`);
      return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
    }

    const bn = post.bottleneck || { primary: 'mem-bw', arithIntensity: 0.1 };
    const bankWay = post.bankConflictWay || 1;
    const sectorUtil = post.sectorUtil != null ? post.sectorUtil : 1;
    const activeLanes = post.activeLanes != null ? post.activeLanes : 32;
    const isDiv = bn.primary === 'warp-divergence';
    const isStrided = sectorUtil < 0.5;
    const isCompute = bn.primary === 'compute';
    const bad = isDiv || isStrided || (isBank && bankWay > 1);
    const col = bad ? pal.orange : pal.teal;

    const costLabel = isBank
      ? (bankWay > 1 ? `${bankWay}-way serial Bank 0 (baseline: 1-way)` : '1-way conflict-free 32 banks (baseline: 1-way)')
      : (isStrided
        ? `8x sectors for 1 warp (baseline: 1x tx)`
        : (isDiv ? '2x pass warp divergence (baseline: 1x pass)' : '1x 128B sector · 32/32 threads (baseline: 1x tx)'));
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
    renderBaselineGaugeSvg(els, W, 90, [
      {
        label: isBank ? 'Bank' : 'Mem',
        frac: memEff,
        color: memEff >= 0.9 ? pal.teal : pal.orange,
        textColor: memEff >= 0.9 ? pal.teal : pal.orange,
        valueText: isBank ? (bankWay === 1 ? '100% (1w)' : `${Math.round(memEff * 100)}% (${bankWay}w!)`) : `${Math.round(memEff * 100)}% (${Math.round(1 / Math.max(0.03125, memEff))}x tx)`
      },
      {
        label: 'Warp',
        frac: laneEff,
        color: laneEff >= 0.9 ? pal.teal : pal.orange,
        textColor: laneEff >= 0.9 ? pal.teal : pal.orange,
        valueText: `${activeLanes}/32 (${isDiv ? '2x pass' : '1x pass'})`
      },
      {
        label: 'Roof',
        frac: roofFrac,
        color: isCompute ? pal.teal : pal.blue,
        textColor: isCompute ? pal.teal : pal.blue,
        valueText: `AI ${bn.arithIntensity != null ? bn.arithIntensity : 0}${isCompute ? ' [Peak]' : ' [Mem]'}`
      }
    ], pal);

    return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
  }

  // -------------------------------------------------------------------------
  // CPU Hover SVG (2D Mini-Grid OR 1D/AoS Cache-Line Ribbon + 3-Axis Baseline)
  // -------------------------------------------------------------------------
  const is2D = pre.dims === 2;
  const stride = dirty ? pre.strideElems : (post ? post.strideElems : pre.strideElems);
  const lanes = dirty ? 0 : (post ? post.lanes : 1);
  const bn = (!dirty && post && post.bottleneck) ? post.bottleneck : { primary: 'mem-bw', arithIntensity: 0.25, gatherScatterOps: 0 };
  const isGather = !dirty && bn.primary === 'gather-scatter';
  const isVec = !dirty && lanes >= 8;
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

    const dGap = Math.min(18, (rw - 12) / 7);
    const bx = rx + (rw - dGap * 7) / 2;
    els.push(`<text x="${rmid.toFixed(1)}" y="31" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${pal.muted}" text-anchor="middle">AVX2 ${lanes}/8</text>`);
    for (let i = 0; i < 8; i++) {
      const dx = (bx + i * dGap).toFixed(1);
      if (i < lanes) {
        els.push(
          `<circle cx="${dx}" cy="50" r="4.5" fill="${accent}">` +
            `<animate attributeName="opacity" values="0.35;1;0.35" dur="0.7s" repeatCount="indefinite"/>` +
          `</circle>`
        );
      } else {
        els.push(`<circle cx="${dx}" cy="50" r="3.2" fill="none" stroke="${pal.hair}" stroke-width="1.2"/>`);
      }
    }
  } else {
    const lx = 44, tw = W - lx - 10;
    const cellW = tw / 16;
    const inY = 19, inH = 14;

    const topNote = dirty || !post
      ? `PRE · ${pre.shape} · stride ${pre.strideBytes || stride * 4}B`
      : (isGather
        ? `AoS ${post.stepBytes || stride * 4}B · gather/perm x${bn.gatherScatterOps || 0} (baseline: 0)`
        : (stride > 1
          ? `stride ${post.stepBytes || stride * 4}B · cache waste (baseline: 4B)`
          : (isVec ? `64B contiguous · ${lanes}/8 AVX2 (baseline: 8/8)` : `scalar 1/8 · 7 lanes idle (baseline: 8/8)`)));
    els.push(`<text x="${lx}" y="12" font-family="ui-monospace,Consolas,monospace" font-size="8.8" font-weight="700" fill="${accent}">${escXml(topNote)}</text>`);
    els.push(`<text x="${lx - 5}" y="${inY + 10}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${pal.muted}" text-anchor="end">64B</text>`);
    els.push(`<rect x="${lx}" y="${inY}" width="${tw}" height="${inH}" rx="3" fill="${(stride > 1 || isGather) ? pal.orangeFill : pal.soft}" stroke="${(stride > 1 || isGather) ? pal.orange : pal.hair}" stroke-width="0.8"/>`);

    const winElems = (isVec && !isGather) ? 8 : 1;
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

    const dotGap = 24;
    const bankX = lx + (tw - dotGap * 7) / 2;
    els.push(`<text x="${lx - 5}" y="${midY + 3}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${pal.muted}" text-anchor="end">avx2</text>`);
    for (let i = 0; i < 8; i++) {
      const cx = (bankX + i * dotGap).toFixed(1);
      if (i < lanes) {
        els.push(
          `<circle cx="${cx}" cy="${midY}" r="5" fill="${accent}">` +
            `<animate attributeName="opacity" values="0.35;1;0.35" dur="0.7s" repeatCount="indefinite"/>` +
          `</circle>`
        );
      } else {
        els.push(`<circle cx="${cx}" cy="${midY}" r="3.5" fill="none" stroke="${pal.hair}" stroke-width="1.3"/>`);
      }
    }
    if (post.guardBranches > 0) {
      els.push(`<polygon points="54,${midY - 5} 59,${midY} 54,${midY + 5} 49,${midY}" fill="${pal.plum}"/>`);
    }
  }

  // Bottom 3-Axis Hardware Peak Baseline Gauges (CPU POST)
  const cacheUtil = post.cacheUtil != null ? post.cacheUtil : 1;
  const ai = bn.arithIntensity != null ? bn.arithIntensity : 0.25;
  const cleanEff = isGather ? Math.max(0.08, 1 / (1 + (bn.gatherScatterOps || 0) / 4)) : Math.min(1, ai / 1.5);
  renderBaselineGaugeSvg(els, W, 90, [
    {
      label: 'Cache',
      frac: cacheUtil,
      color: cacheUtil >= 0.9 ? pal.teal : pal.orange,
      textColor: cacheUtil >= 0.9 ? pal.teal : pal.orange,
      valueText: `${Math.round(cacheUtil * 100)}% (s${stride})`
    },
    {
      label: 'SIMD',
      frac: lanes / 8,
      color: lanes >= 8 && !isGather ? pal.teal : pal.orange,
      textColor: lanes >= 8 && !isGather ? pal.teal : pal.orange,
      valueText: `${lanes}/8${isGather ? ' (gather!)' : ''}`
    },
    {
      label: isGather ? 'Clean' : 'Roof',
      frac: cleanEff,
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
