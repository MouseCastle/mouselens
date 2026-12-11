/**
 * mouselens · Shared 30fps Low-Cost Canvas Micro-Scope (`packages/viz/micro-scope.js`)
 * Works identically inside VS Code WebviewView and Standalone Browser Tooltip.
 * Supports:
 *   - PRE uncompiled preview (neutral dashed `?` width — zero compiler speculation)
 *   - POST observed 1D tape (contiguous / strided / map / reduce / alias-guard)
 *   - POST/PRE 2D mini-grid (row-major horizontal sweep vs col-major vertical jump)
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.MouseLensScope = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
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
    const { pre, post, dirty = false, overlap = false } = state;
    const C = readPalette(canvas.ownerDocument || document);

    const dpr = Math.min(2, (typeof window !== 'undefined' ? window.devicePixelRatio : 1) || 1);
    const W = 372, H = 118;
    if (canvas.width !== W * dpr || canvas.height !== H * dpr) {
      canvas.width = W * dpr;
      canvas.height = H * dpr;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const is2D = pre.dims === 2;
    const isMap = pre.shape === 'map';
    const stride = dirty ? pre.strideElems : (post ? post.strideElems : pre.strideElems);
    const effLanes = dirty ? 1 : (post ? ((post.guardBranches > 0 && overlap) ? 1 : post.lanes) : 1);
    const isVec = !dirty && effLanes >= 8;
    const accent = dirty ? C.blue : (isVec ? C.teal : C.orange);
    const accentFill = dirty ? C.blueFill : (isVec ? C.tealFill : C.orangeFill);

    // -----------------------------------------------------------------------
    // 2D Mini-Grid Mode (Row-Major Horizontal Sweep vs Col-Major Vertical Jump)
    // -----------------------------------------------------------------------
    if (is2D) {
      const cols = 8, rows = 4;
      const isColMajor = pre.layoutOrder === 'col';
      const cellW = 18, cellH = 14, gapX = 2, gapY = 2;
      const gridW = cols * (cellW + gapX) - gapX;
      const gridX = 26, gridY = 22;

      const totalSteps = isColMajor ? (cols * rows) : (isVec ? rows : cols * rows);
      const beatDur = isVec && !isColMajor ? 0.45 : 0.18;
      const tb = simTime / beatDur;
      const cur = Math.floor(tb) % totalSteps;
      const phase = tb - Math.floor(tb);
      const pulse = Math.sin(phase * Math.PI);

      ctx.font = '700 9.5px monospace';
      ctx.fillStyle = C.muted;
      ctx.fillText((pre.inputs[0] || 'mat') + ' [4×8 · ' + (isColMajor ? 'col-jump' : 'row-seq') + ']', gridX, 13);

      const actSet = new Set();
      const pastSet = new Set();
      if (!isColMajor && isVec) {
        for (let r = 0; r <= cur; r++) {
          for (let c = 0; c < cols; c++) {
            const k = r * cols + c;
            if (r === cur) actSet.add(k); else pastSet.add(k);
          }
        }
      } else {
        for (let s = 0; s <= cur; s++) {
          const r = isColMajor ? (s % rows) : Math.floor(s / cols);
          const c = isColMajor ? Math.floor(s / rows) : (s % cols);
          const k = r * cols + c;
          if (s === cur) actSet.add(k); else pastSet.add(k);
        }
      }

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const k = r * cols + c;
          const x = gridX + c * (cellW + gapX);
          const y = gridY + r * (cellH + gapY);
          const hit = actSet.has(k);
          const prev = pastSet.has(k);
          ctx.fillStyle = hit ? accent : (prev ? accentFill : C.soft);
          ctx.strokeStyle = hit ? accent : (isColMajor && prev ? C.orange : C.hair);
          ctx.lineWidth = hit ? 1.4 : 0.8;
          ctx.fillRect(x, y, cellW, cellH);
          ctx.strokeRect(x, y, cellW, cellH);
        }
      }

      // Right side of 2D view: 8 lane dots (or uncompiled `?`) + output dot
      const rx = gridX + gridW + 24;
      const rw = W - rx - 12;
      if (dirty) {
        ctx.save();
        ctx.fillStyle = C.blueFill;
        ctx.strokeStyle = C.blue;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.roundRect(rx, 44, rw, 24, 12); ctx.fill(); ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = '700 9.5px monospace';
        ctx.fillStyle = C.blue;
        ctx.textAlign = 'center';
        ctx.fillText('width ? — compile', rx + rw / 2, 59);
        ctx.restore();
      } else {
        const dGap = Math.min(18, (rw - 12) / 7);
        const startX = rx + (rw - dGap * 7) / 2;
        ctx.font = '700 9.5px monospace';
        ctx.fillStyle = C.muted;
        ctx.textAlign = 'center';
        ctx.fillText(effLanes + '× lanes', rx + rw / 2, 34);
        for (let i = 0; i < 8; i++) {
          const dx = startX + i * dGap;
          const lit = i < effLanes;
          if (lit) {
            ctx.fillStyle = accent;
            ctx.globalAlpha = 0.35 + 0.65 * pulse;
            ctx.beginPath(); ctx.arc(dx, 56, 4.6 + 1.4 * pulse, 0, Math.PI * 2); ctx.fill();
            ctx.globalAlpha = 1;
          } else {
            ctx.strokeStyle = C.border;
            ctx.lineWidth = 1.1;
            ctx.beginPath(); ctx.arc(dx, 56, 3.5, 0, Math.PI * 2); ctx.stroke();
          }
        }
        ctx.fillStyle = accentFill;
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.roundRect(rx + 18, 76, rw - 36, 20, 10); ctx.fill(); ctx.stroke();
        ctx.fillStyle = C.navy;
        ctx.fillText(pre.output || 'out', rx + rw / 2, 89);
        ctx.textAlign = 'left';
      }
      return;
    }

    // -----------------------------------------------------------------------
    // 1D Tape Mode (32 cells = 2× 64B cache lines)
    // -----------------------------------------------------------------------
    const N = 32;
    const lx = 26, rx = 6;
    const tw = W - lx - rx;
    const gap = 6;
    const clW = (tw - gap) / 2;
    const cw = clW / 16;
    const cxOf = i => lx + (i < 16 ? 0 : clW + gap) + (i % 16) * cw;

    const steps = isVec ? (isMap ? 4 : 5) : Math.max(1, Math.ceil(N / stride));
    const beatDur = dirty ? 0.32 : (isVec ? 0.42 : (stride > 1 ? 0.44 : 0.22));
    const tb = simTime / beatDur;
    const cur = Math.floor(tb) % steps;
    const phase = tb - Math.floor(tb);
    const isMerge = !dirty && !isMap && isVec && cur === 4;

    const act = [];
    const past = new Set();
    if (!isMerge) {
      for (let b = 0; b <= cur; b++) {
        for (let l = 0; l < effLanes; l++) {
          const idx = (b * effLanes + l) * stride;
          if (idx < N) {
            if (b === cur) act.push(idx);
            else past.add(idx);
          }
        }
      }
    } else {
      for (let i = 0; i < N; i++) past.add(i);
    }
    const actSet = new Set(act);

    function tape(y, h, lbl, col, waste) {
      ctx.font = '700 9.5px monospace';
      ctx.fillStyle = C.muted;
      ctx.textAlign = 'right';
      ctx.fillText(lbl, lx - 6, y + h / 2 + 3.5);
      ctx.textAlign = 'left';

      for (let c = 0; c < 2; c++) {
        const bx = lx + c * (clW + gap);
        const hit = act.some(i => Math.floor(i / 16) === c) || [...past].some(i => Math.floor(i / 16) === c);
        ctx.fillStyle = hit && waste ? C.orangeFill : C.soft;
        ctx.fillRect(bx, y, clW, h);
        ctx.strokeStyle = hit && waste ? C.orange : C.hair;
        ctx.lineWidth = 0.8;
        ctx.strokeRect(bx, y, clW, h);
      }
      for (let i = 0; i < N; i++) {
        const x = cxOf(i);
        if (actSet.has(i)) {
          ctx.fillStyle = col;
          ctx.fillRect(x + 0.6, y + 1, cw - 1.2, h - 2);
        } else if (past.has(i)) {
          ctx.fillStyle = col;
          ctx.globalAlpha = 0.28;
          ctx.fillRect(x + 0.6, y + 2, cw - 1.2, h - 4);
          ctx.globalAlpha = 1;
        }
      }
    }

    const inputs = pre.inputs && pre.inputs.length ? pre.inputs.slice(0, 2) : ['a'];
    const inH = inputs.length > 1 ? 11 : 14;
    tape(6, inH, inputs[0], dirty ? C.blue : (isVec ? C.blue : C.orange), stride > 1);
    let inBot = 6 + inH;
    if (inputs.length > 1) {
      tape(21, inH, inputs[1], C.plum, stride > 1);
      inBot = 21 + inH;
    }

    const midY = 62;
    const dotGap = 24;
    const bankW = dotGap * 7;
    const bankX = lx + (tw - bankW) / 2;
    const pulse = Math.sin(Math.min(1, Math.max(0, (phase - 0.15) / 0.7)) * Math.PI);

    if (dirty) {
      const bw = 206, bh = 22;
      const bx = lx + (tw - bw) / 2;
      ctx.save();
      ctx.fillStyle = C.blueFill;
      ctx.strokeStyle = C.blue;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.roundRect(bx, midY - bh / 2, bw, bh, 11); ctx.fill(); ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = '700 10px monospace';
      ctx.fillStyle = C.blue;
      ctx.textAlign = 'center';
      ctx.fillText('width ? — compile to observe', lx + tw / 2, midY + 3.5);
      ctx.restore();
      if (act.length) {
        const sx = cxOf(act[0]) + cw / 2;
        const py = inBot + (midY - 12 - inBot) * Math.min(1, phase * 1.4);
        ctx.strokeStyle = C.blue;
        ctx.globalAlpha = 0.25;
        ctx.beginPath(); ctx.moveTo(sx, inBot + 1); ctx.lineTo(sx, midY - 12); ctx.stroke();
        ctx.globalAlpha = 0.9;
        ctx.fillStyle = C.blue;
        ctx.beginPath(); ctx.arc(sx, py, 2.2, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = 1;
      }
    } else {
      if (post && post.guardBranches > 0) {
        const gx = lx + 12;
        ctx.fillStyle = overlap ? C.orange : C.plum;
        ctx.beginPath();
        ctx.moveTo(gx, midY - 5); ctx.lineTo(gx + 5, midY); ctx.lineTo(gx, midY + 5); ctx.lineTo(gx - 5, midY);
        ctx.closePath(); ctx.fill();
      }
      if (post && (post.hasFma || post.hasBranchlessMask)) {
        ctx.font = '700 9px monospace';
        ctx.fillStyle = C.plum;
        ctx.textAlign = 'right';
        ctx.fillText(post.hasFma ? 'FMA' : 'MASK', W - 8, midY + 3);
        ctx.textAlign = 'left';
      }
      act.forEach((idx, li) => {
        if (li >= 8) return;
        const sx = cxOf(idx) + cw / 2;
        const dx = bankX + li * dotGap;
        const py = inBot + (midY - 8 - inBot) * Math.min(1, phase * 1.4);
        const px = sx + (dx - sx) * Math.min(1, phase * 1.4);
        ctx.strokeStyle = accent;
        ctx.globalAlpha = 0.22;
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(sx, inBot + 1); ctx.lineTo(dx, midY - 7); ctx.stroke();
        ctx.globalAlpha = 0.9;
        ctx.fillStyle = accent;
        ctx.beginPath(); ctx.arc(px, py, 2.2, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = 1;
      });
      for (let i = 0; i < 8; i++) {
        const dx = bankX + i * dotGap;
        const lit = i < effLanes;
        const col = isMerge ? C.plum : accent;
        if (lit) {
          ctx.fillStyle = col;
          ctx.globalAlpha = 0.35 + 0.65 * pulse;
          ctx.beginPath(); ctx.arc(dx, midY, 5 + 1.8 * pulse, 0, Math.PI * 2); ctx.fill();
          ctx.globalAlpha = 1;
        } else {
          ctx.strokeStyle = C.border;
          ctx.lineWidth = 1.2;
          ctx.beginPath(); ctx.arc(dx, midY, 3.8, 0, Math.PI * 2); ctx.stroke();
        }
      }
    }

    const outY = 92;
    if (isMap) {
      tape(outY, 14, pre.output || 'out', accent, false);
    } else {
      const mx = lx + tw / 2;
      const cy = outY + 7;
      const oCol = isMerge ? C.plum : accent;
      const oBg = isMerge ? C.plumFill : accentFill;
      ctx.fillStyle = oBg;
      ctx.strokeStyle = oCol;
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(mx, cy, 10 + (isMerge || !isVec ? 1.5 * pulse : 0), 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.font = '700 8.5px monospace';
      ctx.fillStyle = C.navy;
      ctx.textAlign = 'center';
      ctx.fillText(pre.output || 'acc', mx, cy + 3);
      ctx.textAlign = 'left';
    }
  }

  return { drawMicroScope };
});
