/**
 * mouselens · External Profiler / mousetrap Overlay Protocol (`.mouselens/overlay.json`)
 * Reads runtime profile annotations (Kineto, Dynamo, Scalene, Nsight, perf, mousetrap)
 * to gate static compiler warnings by Critical-Path status, extend inline badges to Python,
 * and re-anchor drifted line numbers within ±20 lines via `code`/`func` snippet matching.
 */
import fs from 'node:fs';
import path from 'node:path';

function normPath(p) {
  if (!p) return '';
  return String(p).replace(/\\/g, '/').toLowerCase();
}

export function findOverlayFile(workspaceRoot) {
  if (!workspaceRoot) return null;
  const candidate = path.join(workspaceRoot, '.mouselens', 'overlay.json');
  return fs.existsSync(candidate) ? candidate : null;
}

export function loadOverlay(overlayPath) {
  if (!overlayPath || !fs.existsSync(overlayPath)) return null;
  try {
    const raw = JSON.parse(fs.readFileSync(overlayPath, 'utf8'));
    const list = Array.isArray(raw) ? raw : (Array.isArray(raw.entries) ? raw.entries : []);
    const entries = list
      .filter(e => e && e.file && Number.isFinite(Number(e.line)))
      .map(e => {
        const pctTime = Number.isFinite(Number(e.pctTime)) ? Number(e.pctTime) : null;
        const critical = typeof e.critical === 'boolean'
          ? e.critical
          : (pctTime !== null ? pctTime >= 5.0 : true);
        return {
          file: String(e.file),
          fileNorm: normPath(e.file),
          baseNorm: path.basename(String(e.file)).toLowerCase(),
          line: Math.max(1, Math.round(Number(e.line))),
          pctTime,
          critical,
          tag: String(e.tag || '').trim(),
          detail: String(e.detail || '').trim(),
          func: String(e.func || '').trim(),
          code: String(e.code || '').trim(),
          runtimeUncoalesced: Boolean(e.runtimeUncoalesced),
          measuredSectorsPerReq: Number.isFinite(Number(e.measuredSectorsPerReq)) ? Number(e.measuredSectorsPerReq) : null,
          runtimeCacheMiss: Boolean(e.runtimeCacheMiss),
          nonContiguousView: Boolean(e.nonContiguousView),
          retentionCopy: Boolean(e.retentionCopy),
          runtimeDiverged: Boolean(e.runtimeDiverged),
          measuredActiveLanes: Number.isFinite(Number(e.measuredActiveLanes)) ? Number(e.measuredActiveLanes) : null,
          dynamicSmemBytes: Number.isFinite(Number(e.dynamicSmemBytes ?? e.sharedMemBytes)) ? Math.max(0, Math.round(Number(e.dynamicSmemBytes ?? e.sharedMemBytes))) : 0,
          gridBlocks: Number.isFinite(Number(e.gridBlocks)) ? Math.round(Number(e.gridBlocks)) : null,
          blockThreads: Number.isFinite(Number(e.blockThreads)) ? Math.round(Number(e.blockThreads)) : null,
          tinyGrid: Boolean(e.tinyGrid),
          dynSmemCliff: Boolean(e.dynSmemCliff)
        };
      });
    return {
      path: overlayPath,
      source: (raw && raw.source) || 'overlay',
      entries
    };
  } catch {
    return null;
  }
}

/**
 * Re-anchors overlay entries whose recorded `line` drifted after edits by searching
 * within `±maxDrift` (default 20) lines for a matching trimmed `code` snippet (or `func`).
 */
export function reanchorOverlayEntries(entries, docText = null, maxDrift = 20) {
  if (!Array.isArray(entries) || entries.length === 0 || docText === null || docText === undefined) {
    return entries || [];
  }
  const lines = String(docText).replace(/\r\n/g, '\n').split('\n');
  return entries.map(e => {
    const targetCode = String(e.code || '').trim();
    const targetFunc = String(e.func || '').trim();
    if (!targetCode && !targetFunc) return e;

    const origIdx = Math.max(0, Math.min(lines.length - 1, e.line - 1));
    const atOrig = (lines[origIdx] || '').trim();
    if (targetCode && (atOrig === targetCode || atOrig.includes(targetCode))) {
      return e;
    }

    // Search outward from `e.line` up to ±maxDrift lines
    for (let delta = 1; delta <= maxDrift; delta++) {
      for (const sign of [1, -1]) {
        const idx = (e.line - 1) + sign * delta;
        if (idx < 0 || idx >= lines.length) continue;
        const txt = lines[idx].trim();
        if (targetCode && (txt === targetCode || (targetCode.length >= 6 && txt.includes(targetCode)))) {
          return { ...e, line: idx + 1, driftedBy: sign * delta };
        }
        if (!targetCode && targetFunc && new RegExp(`\\b${targetFunc.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*\\(`).test(txt)) {
          return { ...e, line: idx + 1, driftedBy: sign * delta };
        }
      }
    }
    return e;
  });
}

export function getOverlayEntriesForFile(overlay, filePath, workspaceRoot = null, docText = null) {
  if (!overlay || !Array.isArray(overlay.entries) || !filePath) return [];
  const fullNorm = normPath(filePath);
  const relNorm = workspaceRoot ? normPath(path.relative(workspaceRoot, filePath)) : '';
  const baseNorm = path.basename(filePath).toLowerCase();

  const matched = overlay.entries.filter(e => {
    if (e.fileNorm === fullNorm) return true;
    if (relNorm && (e.fileNorm === relNorm || fullNorm.endsWith('/' + e.fileNorm))) return true;
    return e.baseNorm === baseNorm && !e.file.includes('/') && !e.file.includes('\\');
  });

  return docText !== null ? reanchorOverlayEntries(matched, docText) : matched;
}

export function matchOverlayForLine(overlay, filePath, line1Based, workspaceRoot = null, docText = null) {
  const fileEntries = getOverlayEntriesForFile(overlay, filePath, workspaceRoot, docText);
  return fileEntries.find(e => e.line === line1Based) || null;
}

export function formatOverlayBadge(entry) {
  if (!entry) return '';
  const pct = entry.pctTime !== null ? `${Number(entry.pctTime.toFixed(1))}%` : '';
  if (entry.critical) {
    const parts = [`🔥 CRIT${pct ? ' ' + pct : ''}`];
    if (entry.tag) parts.push(entry.tag);
    return parts.join(' · ');
  }
  const parts = [`⚪ OFF-CRIT${pct ? ' ' + pct : ''}`];
  parts.push(entry.tag || 'skip opt');
  return parts.join(' · ');
}
