/**
 * mouselens · Real Profiler Importers (`ncu` CSV, Linux `perf` srcline, `mousetrap` JSON)
 * Converts real hardware profiler outputs into `.mouselens/overlay.json` so VS Code
 * renders live Critical-Path badges and hardware throughput/stall metrics inline.
 */
import fs from 'node:fs';
import path from 'node:path';

function parseCsvLine(line) {
  const cols = [];
  let cur = '';
  let inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQ) {
      if (ch === '"' && line[i + 1] === '"') { cur += '"'; i++; }
      else if (ch === '"') inQ = false;
      else cur += ch;
    } else if (ch === '"') {
      inQ = true;
    } else if (ch === ',') {
      cols.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  cols.push(cur.trim());
  return cols;
}

function toNum(v) {
  if (v === undefined || v === null) return NaN;
  return Number(String(v).replace(/,/g, '').replace(/%$/, '').trim());
}

function demangleKernelName(raw) {
  const s = String(raw || '').trim();
  const base = s.split('(')[0].trim();
  const parts = base.split(/\s+/);
  return parts[parts.length - 1] || base;
}

/**
 * Parses NVIDIA Nsight Compute `ncu --csv` output into overlay entries.
 * Accepts optional `kernelLocations` map: `{ [kernelName]: { file, line } }`.
 */
export function parseNcuCsv(csvText, {
  kernelLocations = {},
  defaultFile = '',
  criticalThresholdPct = 5.0
} = {}) {
  const lines = String(csvText || '').split(/\r?\n/).filter(l => l.trim() && !l.startsWith('=='));
  if (lines.length < 2) return { schemaVersion: '0.1', source: 'ncu', entries: [] };

  const headerIdx = lines.findIndex(l => /Kernel Name/i.test(l));
  if (headerIdx === -1) return { schemaVersion: '0.1', source: 'ncu', entries: [] };

  const headers = parseCsvLine(lines[headerIdx]).map(h => h.toLowerCase());
  const nameCol = headers.findIndex(h => h.includes('kernel name'));
  const metricCol = headers.findIndex(h => h === 'metric name');
  const valueCol = headers.findIndex(h => h === 'metric value');

  const kernels = new Map();
  const ensure = kName => {
    if (!kernels.has(kName)) kernels.set(kName, { duration: 0, dramPct: null, smPct: null, stall: '' });
    return kernels.get(kName);
  };

  if (metricCol !== -1 && valueCol !== -1) {
    // Long-form NCU CSV (Metric Name / Metric Value rows)
    for (let i = headerIdx + 1; i < lines.length; i++) {
      const cols = parseCsvLine(lines[i]);
      if (cols.length <= Math.max(nameCol, metricCol, valueCol)) continue;
      const kName = demangleKernelName(cols[nameCol]);
      const mName = cols[metricCol].toLowerCase();
      const val = toNum(cols[valueCol]);
      if (!kName || !Number.isFinite(val)) continue;
      const rec = ensure(kName);
      if (mName.includes('duration') || mName.includes('gpu__time')) rec.duration += val;
      else if (mName.includes('dram') && mName.includes('throughput')) rec.dramPct = val;
      else if ((mName.includes('sm__throughput') || mName.includes('compute (sm) throughput'))) rec.smPct = val;
      else if (mName.includes('stall') && mName.includes('long_scoreboard') && val >= 20) rec.stall = `stall:mem ${Math.round(val)}%`;
    }
  } else {
    // Wide-form NCU CSV
    const durCol = headers.findIndex(h => h.includes('duration') || h.includes('gpu__time'));
    const dramCol = headers.findIndex(h => h.includes('dram') && h.includes('throughput'));
    const smCol = headers.findIndex(h => h.includes('sm__throughput') || h.includes('compute (sm)'));
    for (let i = headerIdx + 1; i < lines.length; i++) {
      const cols = parseCsvLine(lines[i]);
      if (cols.length <= nameCol) continue;
      const kName = demangleKernelName(cols[nameCol]);
      if (!kName) continue;
      const rec = ensure(kName);
      if (durCol !== -1 && Number.isFinite(toNum(cols[durCol]))) rec.duration += toNum(cols[durCol]);
      if (dramCol !== -1 && Number.isFinite(toNum(cols[dramCol]))) rec.dramPct = toNum(cols[dramCol]);
      if (smCol !== -1 && Number.isFinite(toNum(cols[smCol]))) rec.smPct = toNum(cols[smCol]);
    }
  }

  let totalDur = 0;
  for (const r of kernels.values()) totalDur += r.duration;

  const entries = [];
  for (const [kName, r] of kernels.entries()) {
    const pctTime = totalDur > 0 ? Number(((r.duration / totalDur) * 100).toFixed(1)) : 0;
    const loc = kernelLocations[kName] || { file: defaultFile || `${kName}.cu`, line: 1 };
    const tags = [];
    if (r.dramPct !== null && r.smPct !== null) {
      tags.push(r.dramPct >= r.smPct ? `HBM ${Math.round(r.dramPct)}%` : `SM ${Math.round(r.smPct)}%`);
    } else if (r.dramPct !== null) {
      tags.push(`HBM ${Math.round(r.dramPct)}%`);
    } else if (r.smPct !== null) {
      tags.push(`SM ${Math.round(r.smPct)}%`);
    }
    if (r.stall) tags.push(r.stall);

    entries.push({
      file: loc.file,
      line: loc.line,
      kernel: kName,
      pctTime,
      critical: pctTime >= criticalThresholdPct,
      tag: tags.join(' · ') || 'GPU kernel'
    });
  }

  return { schemaVersion: '0.1', source: 'ncu', entries };
}

/**
 * Parses Linux `perf report --stdio -s srcline,symbol` output into overlay entries.
 */
export function parsePerfReport(reportText, { criticalThresholdPct = 5.0 } = {}) {
  const entries = [];
  for (const rawLine of String(reportText || '').split(/\r?\n/)) {
    const t = rawLine.trim();
    if (!t || t.startsWith('#')) continue;
    // Example: 42.15%  kernels.cpp:88  [.] matmul_ikj
    const m = t.match(/^(\d+(?:\.\d+)?)%\s+([^\s:]+):(\d+)(?:\s+\[.\]\s+(.+))?/);
    if (!m) continue;
    const pctTime = Number(parseFloat(m[1]).toFixed(1));
    const file = m[2];
    const line = parseInt(m[3], 10);
    const sym = (m[4] || '').trim();
    entries.push({
      file,
      line,
      pctTime,
      critical: pctTime >= criticalThresholdPct,
      tag: sym ? `perf · ${sym}` : 'perf hotspot'
    });
  }
  return { schemaVersion: '0.1', source: 'perf', entries };
}

/**
 * Parses `mousetrap` (or generic profiler) JSON reports into `.mouselens/overlay.json`.
 */
export function parseMousetrapReport(jsonText, { criticalThresholdPct = 5.0 } = {}) {
  const raw = typeof jsonText === 'string' ? JSON.parse(jsonText) : jsonText;
  const list = Array.isArray(raw)
    ? raw
    : (raw.entries || raw.hotspots || raw.findings || []);

  const entries = [];
  for (const item of list) {
    if (!item || !item.file || !Number.isFinite(Number(item.line))) continue;
    const pctRaw = item.pctTime ?? item.selfPct ?? item.gpuPct ?? item.pct;
    const pctTime = Number.isFinite(Number(pctRaw)) ? Number(Number(pctRaw).toFixed(1)) : null;
    const critical = typeof item.critical === 'boolean'
      ? item.critical
      : (pctTime !== null ? pctTime >= criticalThresholdPct : true);
    const tag = String(item.tag || item.bottleneck || item.reason || '').trim();
    entries.push({
      file: String(item.file),
      line: Math.max(1, Math.round(Number(item.line))),
      pctTime,
      critical,
      tag,
      detail: String(item.detail || '').trim()
    });
  }
  return {
    schemaVersion: '0.1',
    source: (raw && raw.source) || 'mousetrap',
    entries
  };
}

export function writeOverlayJson(outPath, overlay) {
  const abs = path.resolve(outPath);
  fs.mkdirSync(path.dirname(abs), { recursive: true });
  fs.writeFileSync(abs, JSON.stringify(overlay, null, 2) + '\n', 'utf8');
  return abs;
}
