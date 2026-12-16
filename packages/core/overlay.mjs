/**
 * mouselens · External Profiler / mousetrap Overlay Protocol (`.mouselens/overlay.json`)
 * Reads runtime profile annotations (Kineto, Dynamo, Scalene, Nsight, perf, mousetrap)
 * to gate static compiler warnings by Critical-Path status and extend inline badges to Python.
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
          detail: String(e.detail || '').trim()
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

export function getOverlayEntriesForFile(overlay, filePath, workspaceRoot = null) {
  if (!overlay || !Array.isArray(overlay.entries) || !filePath) return [];
  const fullNorm = normPath(filePath);
  const relNorm = workspaceRoot ? normPath(path.relative(workspaceRoot, filePath)) : '';
  const baseNorm = path.basename(filePath).toLowerCase();

  return overlay.entries.filter(e => {
    if (e.fileNorm === fullNorm) return true;
    if (relNorm && (e.fileNorm === relNorm || fullNorm.endsWith('/' + e.fileNorm))) return true;
    return e.baseNorm === baseNorm && !e.file.includes('/') && !e.file.includes('\\');
  });
}

export function matchOverlayForLine(overlay, filePath, line1Based, workspaceRoot = null) {
  const fileEntries = getOverlayEntriesForFile(overlay, filePath, workspaceRoot);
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
