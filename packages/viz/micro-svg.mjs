/**
 * mouselens · Zero-JS Animated SVG Generator (`packages/viz/micro-svg.mjs`)
 * Emits a tiny (~2.5 KB) SMIL-animated SVG safe for VS Code Hover Markdown (`data:image/svg+xml;base64,...`).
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

  const isMap = pre.shape === 'map';
  const stride = dirty ? pre.strideElems : (post ? post.strideElems : pre.strideElems);
  const lanes = dirty ? 0 : (post ? post.lanes : 1);
  const isVec = !dirty && lanes >= 8;
  const accent = dirty ? blue : (isVec ? teal : orange);
  const accentFill = dirty ? blueFill : (isVec ? tealFill : orangeFill);

  const lx = 26, tw = 304;
  const cellW = tw / 16; // 16-cell 64B cache-line ribbon
  const els = [];

  els.push(`<rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" rx="8" fill="${bg}" stroke="${hair}"/>`);

  // 1. Input 64B Cache-Line Ribbon
  const inY = 10, inH = 14;
  els.push(`<text x="${lx - 5}" y="${inY + 10}" font-family="ui-monospace,Consolas,monospace" font-size="9" font-weight="700" fill="${muted}" text-anchor="end">${escXml((pre.inputs && pre.inputs[0]) || 'a')}</text>`);
  els.push(`<rect x="${lx}" y="${inY}" width="${tw}" height="${inH}" rx="3" fill="${stride > 1 ? orangeFill : soft}" stroke="${stride > 1 ? orange : hair}" stroke-width="0.8"/>`);

  // Animated read window sweeping across the 16-float 64B cache line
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

  // 2. Middle Compute Layer (8 dots or uncompiled `?`)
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

  // 3. Output Layer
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
