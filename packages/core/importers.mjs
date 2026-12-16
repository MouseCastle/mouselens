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
 * Parses `mousetrap --json` outputs across all modes (`python`, pipeline `run`, `static`, `cuda`/`ncu`)
 * as well as generic profiler JSON (`entries`/`hotspots`/`findings`) into `.mouselens/overlay.json`.
 */
export function parseMousetrapReport(jsonText, {
  kernelLocations = {},
  defaultFile = '',
  criticalThresholdPct = 5.0
} = {}) {
  const raw = typeof jsonText === 'string' ? JSON.parse(jsonText) : jsonText;
  if (!raw || typeof raw !== 'object') {
    return { schemaVersion: '0.1', source: 'mousetrap', entries: [] };
  }

  const commonFile = raw.sourcePath || raw.sourceFile || defaultFile || '';
  const entries = [];
  const seen = new Set();
  const pushEntry = e => {
    if (!e.file || !Number.isFinite(e.line) || e.line < 1) return;
    const key = `${e.file}:${e.line}:${e.tag}`;
    if (seen.has(key)) return;
    seen.add(key);
    entries.push(e);
  };

  // 1. Real mousetrap `python` / pipeline `run` mode: priorities[]
  if (Array.isArray(raw.priorities)) {
    for (const p of raw.priorities) {
      const file = p?.file || commonFile;
      const line = Number(p?.line);
      if (!file || !Number.isFinite(line)) continue;
      const pctTime = Number.isFinite(Number(p.wallSharePct)) ? Number(Number(p.wallSharePct).toFixed(1)) : null;
      const tagParts = [p.verdict, p.ruleId].filter(Boolean);
      pushEntry({
        file: String(file),
        line: Math.max(1, Math.round(line)),
        pctTime,
        critical: true,
        tag: tagParts.join(' · ') || 'priority hotspot',
        detail: String(p.action || p.detail || '').trim()
      });
    }
  }

  // 2. Real mousetrap `wastedEffortWarnings[]` (off-critical-path gating)
  if (Array.isArray(raw.wastedEffortWarnings)) {
    for (const w of raw.wastedEffortWarnings) {
      let file = w?.file || commonFile;
      let line = Number(w?.line);
      if ((!Number.isFinite(line) || !file) && typeof w?.target === 'string') {
        const tm = w.target.match(/^(.+?):(\d+)$/);
        if (tm) {
          if (!w.file && /[./\\]/.test(tm[1])) file = tm[1];
          if (!Number.isFinite(line)) line = parseInt(tm[2], 10);
        }
      }
      if (!file || !Number.isFinite(line)) continue;
      const pctTime = Number.isFinite(Number(w.wallSharePct)) ? Number(Number(w.wallSharePct).toFixed(1)) : null;
      pushEntry({
        file: String(file),
        line: Math.max(1, Math.round(line)),
        pctTime,
        critical: false,
        tag: String(w.reason || w.verdict || 'skip opt').trim(),
        detail: String(w.message || w.detail || '').trim()
      });
    }
  }

  // 3. Real mousetrap `opChains[]` (Python fusion / graph break annotations)
  if (Array.isArray(raw.opChains)) {
    for (const oc of raw.opChains) {
      const file = oc?.file || commonFile;
      const line = Number(oc?.line);
      if (!file || !Number.isFinite(line)) continue;
      const pctTime = Number.isFinite(Number(oc.wallSharePct)) ? Number(Number(oc.wallSharePct).toFixed(1)) : null;
      const tag = [oc.pattern, oc.staticSafety].filter(Boolean).join(' · ') || 'op-chain';
      pushEntry({
        file: String(file),
        line: Math.max(1, Math.round(line)),
        pctTime,
        critical: typeof oc.critical === 'boolean' ? oc.critical : (pctTime !== null ? pctTime >= criticalThresholdPct : true),
        tag,
        detail: String(oc.detail || oc.action || '').trim()
      });
    }
  }

  // 4. Real mousetrap `static` (C++) mode: functions[]
  if (Array.isArray(raw.functions)) {
    for (const fn of raw.functions) {
      const file = fn?.file || commonFile;
      const line = Number(fn?.rootCause?.line ?? (Array.isArray(fn?.lines) ? fn.lines[0] : fn?.line));
      if (!file || !Number.isFinite(line)) continue;
      const vec = Boolean(fn.vectorized);
      const code = fn.rootCause?.code || fn.rootCause?.reason || '';
      pushEntry({
        file: String(file),
        line: Math.max(1, Math.round(line)),
        pctTime: Number.isFinite(Number(fn.wallSharePct)) ? Number(Number(fn.wallSharePct).toFixed(1)) : null,
        critical: !vec,
        tag: vec ? `vectorized${fn.lanes ? ' ' + fn.lanes + '×' : ''}` : `scalar${code ? ' · ' + code : ''}`,
        detail: String(fn.rootCause?.action || fn.name || '').trim()
      });
    }
  }

  // 5. Real mousetrap `cuda` / `ncu` mode: kernels[]
  if (Array.isArray(raw.kernels)) {
    const totalDur = raw.kernels.reduce((acc, k) => acc + (Number(k?.durationUs) || 0), 0);
    for (const k of raw.kernels) {
      const kName = k?.shortName || demangleKernelName(k?.kernelName || '');
      const loc = kernelLocations[kName] || {};
      const file = k?.file || loc.file || commonFile || (kName ? `${kName}.cu` : '');
      const line = Number(k?.line ?? loc.line ?? 1);
      if (!file || !Number.isFinite(line)) continue;
      const dur = Number(k?.durationUs);
      const pctTime = Number.isFinite(Number(k?.wallSharePct))
        ? Number(Number(k.wallSharePct).toFixed(1))
        : (totalDur > 0 && Number.isFinite(dur) ? Number(((dur / totalDur) * 100).toFixed(1)) : null);
      const tags = [];
      if (Number.isFinite(Number(k.dramThroughputPct))) tags.push(`HBM ${Math.round(Number(k.dramThroughputPct))}%`);
      if (Number.isFinite(Number(k.smThroughputPct))) tags.push(`SM ${Math.round(Number(k.smThroughputPct))}%`);
      if (k.verdict) tags.push(String(k.verdict));
      pushEntry({
        file: String(file),
        line: Math.max(1, Math.round(line)),
        kernel: kName || undefined,
        pctTime,
        critical: typeof k.critical === 'boolean' ? k.critical : (pctTime !== null ? pctTime >= criticalThresholdPct : true),
        tag: tags.join(' · ') || 'CUDA kernel',
        detail: String(k.action || k.detail || '').trim()
      });
    }
  }

  // 6. Generic fallback: top-level array or entries/hotspots/findings
  const list = Array.isArray(raw)
    ? raw
    : (raw.entries || raw.hotspots || raw.findings || []);

  for (const item of list) {
    const file = item?.file || commonFile;
    if (!item || !file || !Number.isFinite(Number(item.line))) continue;
    const pctRaw = item.pctTime ?? item.selfPct ?? item.gpuPct ?? item.wallSharePct ?? item.pct;
    const pctTime = Number.isFinite(Number(pctRaw)) ? Number(Number(pctRaw).toFixed(1)) : null;
    const critical = typeof item.critical === 'boolean'
      ? item.critical
      : (pctTime !== null ? pctTime >= criticalThresholdPct : true);
    const tag = String(item.tag || item.bottleneck || item.verdict || item.reason || '').trim();
    pushEntry({
      file: String(file),
      line: Math.max(1, Math.round(Number(item.line))),
      pctTime,
      critical,
      tag,
      detail: String(item.detail || item.action || '').trim()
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
