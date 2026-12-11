/**
 * mouselens · Zero-JS Animated SVG Generator (`packages/viz/micro-svg.mjs`)
 * Emits a tiny (~2.5-3.5 KB) SMIL-animated SVG safe for VS Code Hover Markdown (`data:image/svg+xml;base64,...`).
 * Supports BOTH 1D 64B cache-line ribbon AND 2D 4×8 row/col mini-grid.
 */

function escXml(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

export function renderHoverSvg({ pre, post = null, dirty = false, dark = false }) {
  const W = 340, H = 104;
  const bg = dark ? '#111827' : '#FFFFFF';
  const soft = dark ? '#1E293B' : '#F1F5F9';
  const hair = dark ? '#334155' : '#E2E8F0';
  const muted = dark ? '#94A3B8' : '#64748B';
  const ink = dark ? '#F1F5F9' : '#0F172A';
  const blue = dark ? '#38BDF8' : '#0B6E99';
  const blueFill = dark ? '#102A43' : '#EDF6FB';
  const teal = dark ? '#2DD4BF' : '#0F766E';
  const tealFill = dark ? '#0D3331' : '#ECF7F5';
  const orange = dark ? '#FB923C' : '#C2590A';
  const orangeFill = dark ? '#3B1E08' : '#FDF3EA';
  const plum = dark ? '#A78BFA' : '#5B4B8A';

  const is2D = pre.dims === 2;
  const isMap = pre.shape === 'map';
  const stride = dirty ? pre.strideElems : (post ? post.strideElems : pre.strideElems);
  const lanes = dirty ? 0 : (post ? post.lanes : 1);
  const isVec = !dirty && lanes >= 8;
  const accent = dirty ? blue : (isVec ? teal : orange);
  const accentFill = dirty ? blueFill : (isVec ? tealFill : orangeFill);

  const els = [];
  els.push(`<rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" rx="8" fill="${bg}" stroke="${hair}"/>`);

  // -------------------------------------------------------------------------
  // 2D Mini-Grid Mode (4×8 row-major horizontal sweep vs col-major vertical jump)
  // -------------------------------------------------------------------------
  if (is2D) {
    const isCol = pre.layoutOrder === 'col';
    const cols = 8, rows = 4;
    const cw = 16, ch = 14, gx = 2, gy = 2;
    const x0 = 14, y0 = 22;
    const gridW = cols * (cw + gx) - gx;
    const gridH = rows * (ch + gy) - gy;

    els.push(`<text x="${x0}" y="14" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${muted}">${escXml((pre.inputs && pre.inputs[0]) || 'mat')} [4x8 · ${isCol ? 'col-jump' : 'row-seq'}]</text>`);

    // Static background grid cells
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cx = x0 + c * (cw + gx);
        const cy = y0 + r * (ch + gy);
        els.push(`<rect x="${cx}" y="${cy}" width="${cw}" height="${ch}" rx="2" fill="${isCol ? orangeFill : soft}" stroke="${hair}" stroke-width="0.7"/>`);
      }
    }

    // Animated sweep highlight (full row bar if vectorized row-major, else single cell stepping row or col)
    if (!isCol && isVec) {
      const ys = Array.from({ length: rows }, (_, r) => y0 + r * (ch + gy));
      els.push(
        `<rect x="${x0}" y="${ys[0]}" width="${gridW}" height="${ch}" rx="2" fill="${accent}" opacity="0.88">` +
          `<animate attributeName="y" values="${ys.join(';')}" dur="1.6s" calcMode="discrete" repeatCount="indefinite"/>` +
        `</rect>`
      );
    } else {
      // Sample 8 crisp steps along either col-major (down col 0 then col 1) or row-major (across row 0)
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

    // Right panel: 8 lane dots or uncompiled `?` + output pill
    const rx = x0 + gridW + 18;
    const rw = W - rx - 12;
    const rmid = rx + rw / 2;
    if (dirty) {
      els.push(`<rect x="${rx}" y="40" width="${rw}" height="24" rx="12" fill="${blueFill}" stroke="${blue}" stroke-width="1.2" stroke-dasharray="4,3"/>`);
      els.push(`<text x="${rmid.toFixed(1)}" y="55" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${blue}" text-anchor="middle">width ? — compile</text>`);
    } else {
      const dGap = Math.min(18, (rw - 12) / 7);
      const bx = rx + (rw - dGap * 7) / 2;
      els.push(`<text x="${rmid.toFixed(1)}" y="31" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${muted}" text-anchor="middle">${lanes}x lanes</text>`);
      for (let i = 0; i < 8; i++) {
        const dx = (bx + i * dGap).toFixed(1);
        if (i < lanes) {
          els.push(
            `<circle cx="${dx}" cy="50" r="4.5" fill="${accent}">` +
              `<animate attributeName="opacity" values="0.35;1;0.35" dur="0.7s" repeatCount="indefinite"/>` +
            `</circle>`
          );
        } else {
          els.push(`<circle cx="${dx}" cy="50" r="3.2" fill="none" stroke="${hair}" stroke-width="1.2"/>`);
        }
      }
      els.push(`<rect x="${rx + 18}" y="68" width="${rw - 36}" height="20" rx="10" fill="${accentFill}" stroke="${accent}" stroke-width="1.3"/>`);
      els.push(`<text x="${rmid.toFixed(1)}" y="81" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${ink}" text-anchor="middle">${escXml(pre.output || 'acc')}</text>`);
    }
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
  }

  // -------------------------------------------------------------------------
  // 1D 64B Cache-Line Ribbon Mode
  // -------------------------------------------------------------------------
  const lx = 26, tw = 304;
  const cellW = tw / 16;

  const inY = 10, inH = 14;
  els.push(`<text x="${lx - 5}" y="${inY + 10}" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${muted}" text-anchor="end">${escXml((pre.inputs && pre.inputs[0]) || 'a')}</text>`);
  els.push(`<rect x="${lx}" y="${inY}" width="${tw}" height="${inH}" rx="3" fill="${stride > 1 ? orangeFill : soft}" stroke="${stride > 1 ? orange : hair}" stroke-width="0.8"/>`);

  const winElems = isVec ? 8 : 1;
  const winW = Math.max(6, winElems * cellW - 2);
  const xs = [];
  for (let idx = 0; idx < 16; idx += Math.max(1, winElems * stride)) {
    xs.push((lx + idx * cellW + 1).toFixed(1));
  }
  if (xs.length === 1) xs.push(xs[0]);
  const dur = isVec ? '1.2s' : (stride > 1 ? '1.2s' : '2.4s');
  els.push(
    `<rect x="${xs[0]}" y="${inY + 1.5}" width="${winW.toFixed(1)}" height="${inH - 3}" rx="2" fill="${accent}">` +
      `<animate attributeName="x" values="${xs.join(';')}" dur="${dur}" calcMode="discrete" repeatCount="indefinite"/>` +
    `</rect>`
  );

  const midY = 52;
  if (dirty) {
    els.push(`<rect x="78" y="${midY - 11}" width="184" height="22" rx="11" fill="${blueFill}" stroke="${blue}" stroke-width="1.2" stroke-dasharray="4,3"/>`);
    els.push(`<text x="170" y="${midY + 3.5}" font-family="ui-monospace,Consolas,monospace" font-size="9.5" font-weight="700" fill="${blue}" text-anchor="middle">width ? — compile to observe</text>`);
  } else {
    const dotGap = 24;
    const bankX = lx + (tw - dotGap * 7) / 2;
    for (let i = 0; i < 8; i++) {
      const cx = (bankX + i * dotGap).toFixed(1);
      if (i < lanes) {
        els.push(
          `<circle cx="${cx}" cy="${midY}" r="5.2" fill="${accent}">` +
            `<animate attributeName="opacity" values="0.35;1;0.35" dur="0.7s" repeatCount="indefinite"/>` +
          `</circle>`
        );
      } else {
        els.push(`<circle cx="${cx}" cy="${midY}" r="3.6" fill="none" stroke="${hair}" stroke-width="1.3"/>`);
      }
    }
    if (post && post.guardBranches > 0) {
      els.push(`<polygon points="34,${midY - 5} 39,${midY} 34,${midY + 5} 29,${midY}" fill="${plum}"/>`);
    }
  }

  const outY = 78;
  if (isMap) {
    els.push(`<text x="${lx - 5}" y="${outY + 10}" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${muted}" text-anchor="end">${escXml(pre.output || 'out')}</text>`);
    els.push(`<rect x="${lx}" y="${outY}" width="${tw}" height="14" rx="3" fill="${soft}" stroke="${hair}" stroke-width="0.8"/>`);
    els.push(
      `<rect x="${xs[0]}" y="${outY + 1.5}" width="${winW.toFixed(1)}" height="11" rx="2" fill="${accent}">` +
        `<animate attributeName="x" values="${xs.join(';')}" dur="${dur}" calcMode="discrete" repeatCount="indefinite"/>` +
      `</rect>`
    );
  } else {
    const mx = (lx + tw / 2).toFixed(1);
    els.push(
      `<circle cx="${mx}" cy="${outY + 8}" r="10" fill="${accentFill}" stroke="${accent}" stroke-width="1.5">` +
        `<animate attributeName="r" values="9.5;11;9.5" dur="0.7s" repeatCount="indefinite"/>` +
      `</circle>`
    );
    els.push(`<text x="${mx}" y="${outY + 11}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" font-weight="700" fill="${ink}" text-anchor="middle">${escXml(pre.output || 'acc')}</text>`);
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${els.join('')}</svg>`;
}

export function renderHoverSvgDataUri(opts) {
  const svg = renderHoverSvg(opts);
  return 'data:image/svg+xml;base64,' + Buffer.from(svg, 'utf8').toString('base64');
}
