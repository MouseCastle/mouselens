/**
 * mouselens · Standalone Multi-Version Profiler Importers
 * Directly converts standard C++, CUDA, and Python profiler outputs into `.mouselens/overlay.json`
 * with zero external converters and explicit `schemaHealth` diagnostics:
 *   - NVIDIA Nsight Compute `ncu --csv` (2021–2026, Volta–Blackwell, unit-normalized)
 *   - Linux `perf report` (`--stdio` & `-t ,` field-separated)
 *   - PyTorch Kineto Chrome Trace JSON (`traceEvents`)
 *   - `py-spy` / Speedscope JSON (`shared.frames` + `sampled`/`evented` profiles)
 *   - Scalene 1.x & 2.x JSON (`n_cpu_percent_*` & `cpu_percent_*`)
 *   - Generic / `mousetrap` structured JSON hotspot reports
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
  if (v === undefined || v === null || v === '') return NaN;
  return Number(String(v).replace(/,/g, '').replace(/%$/, '').trim());
}

function demangleKernelName(raw) {
  const s = String(raw || '').trim();
  const base = s.split('(')[0].trim();
  const parts = base.split(/\s+/);
  return parts[parts.length - 1] || base;
}

/**
 * Converts Nsight Compute duration value into normalized microseconds (`us`).
 */
function durationToUs(val, unitRaw = '') {
  const u = String(unitRaw || '').trim().toLowerCase();
  if (u === 'ns' || u === 'nsecond' || u === 'nanosecond' || u === 'nanoseconds') return val / 1000;
  if (u === 'ms' || u === 'msecond' || u === 'millisecond' || u === 'milliseconds') return val * 1000;
  if (u === 's' || u === 'second' || u === 'seconds' || u === 'sec') return val * 1e6;
  // Default: us / usecond / microsecond (or unitless raw)
  return val;
}

function extractHeaderUnit(header) {
  const m = String(header || '').match(/\(([^)]+)\)/);
  return m ? m[1].trim() : '';
}

function classifyNcuMetric(metricNameLower) {
  const m = metricNameLower;
  if (m.includes('gpu__time_duration') || m === 'duration' || /\bduration\b/.test(m)) return 'duration';
  if (
    m.includes('dram__throughput') || m.includes('gpu__dram_throughput') ||
    m.includes('dram throughput') || m.includes('memory throughput')
  ) return 'dram';
  if (m.includes('sm__throughput') || m.includes('compute (sm) throughput')) return 'sm';
  if (
    m.includes('sm__pipe_tensor_cycles_active') ||
    m.includes('sm__pipe_tensor_op_hmma') ||
    m.includes('tensor core throughput')
  ) return 'tensor';
  if (m.includes('stall_long_scoreboard')) return 'stall_long';
  if (m.includes('stall_short_scoreboard')) return 'stall_short';
  if (m.includes('bank_conflicts') || m.includes('bank conflict')) return 'bank_conflict';
  return null;
}

/**
 * Parses NVIDIA Nsight Compute `ncu --csv` (2021–2026, Volta–Blackwell) into overlay entries.
 */
export function parseNcuCsv(csvText, {
  kernelLocations = {},
  defaultFile = '',
  criticalThresholdPct = 5.0
} = {}) {
  const lines = String(csvText || '').split(/\r?\n/).filter(l => l.trim() && !l.startsWith('=='));
  if (lines.length < 2) {
    return {
      schemaVersion: '0.1',
      source: 'ncu',
      entries: [],
      schemaHealth: { status: lines.length === 0 ? 'ok' : 'mismatch', warnings: lines.length === 0 ? [] : ['Empty or truncated Nsight Compute CSV.'] }
    };
  }

  const headerIdx = lines.findIndex(l => /Kernel Name/i.test(l));
  if (headerIdx === -1) {
    return {
      schemaVersion: '0.1',
      source: 'ncu',
      entries: [],
      schemaHealth: { status: 'mismatch', warnings: ['No "Kernel Name" header found in Nsight Compute CSV.'] }
    };
  }

  const rawHeaders = parseCsvLine(lines[headerIdx]);
  const headers = rawHeaders.map(h => h.toLowerCase());
  const nameCol = headers.findIndex(h => h.includes('kernel name'));
  const metricCol = headers.findIndex(h => h === 'metric name');
  const unitCol = headers.findIndex(h => h === 'metric unit');
  const valueCol = headers.findIndex(h => h === 'metric value');

  const kernels = new Map();
  const unrecognizedMetrics = new Set();
  const ensure = kName => {
    if (!kernels.has(kName)) {
      kernels.set(kName, { durationUs: null, dramPct: null, smPct: null, tcPct: null, stall: '' });
    }
    return kernels.get(kName);
  };

  if (metricCol !== -1 && valueCol !== -1) {
    // Long-form NCU CSV
    for (let i = headerIdx + 1; i < lines.length; i++) {
      const cols = parseCsvLine(lines[i]);
      if (cols.length <= Math.max(nameCol, metricCol, valueCol)) continue;
      const kName = demangleKernelName(cols[nameCol]);
      const rawMetric = cols[metricCol];
      const mName = rawMetric.toLowerCase();
      const unit = unitCol !== -1 ? (cols[unitCol] || '') : '';
      const val = toNum(cols[valueCol]);
      if (!kName) continue;
      const rec = ensure(kName);
      if (!Number.isFinite(val)) continue;

      const kind = classifyNcuMetric(mName);
      if (kind === 'duration') {
        rec.durationUs = (rec.durationUs || 0) + durationToUs(val, unit);
      } else if (kind === 'dram') {
        rec.dramPct = val;
      } else if (kind === 'sm') {
        rec.smPct = val;
      } else if (kind === 'tensor') {
        rec.tcPct = val;
      } else if (kind === 'stall_long' && val >= 20) {
        rec.stall = `stall:mem ${Math.round(val)}%`;
      } else if (kind === 'stall_short' && val >= 20 && !rec.stall) {
        rec.stall = `stall:short ${Math.round(val)}%`;
      } else if (kind === 'bank_conflict' && val > 0 && !rec.stall) {
        rec.stall = `bank-conflict ${Math.round(val)}`;
      } else if (rawMetric) {
        unrecognizedMetrics.add(rawMetric);
      }
    }
  } else {
    // Wide-form NCU CSV (check optional unit row directly under header if non-numeric)
    let unitRow = null;
    let dataStart = headerIdx + 1;
    if (dataStart < lines.length) {
      const probe = parseCsvLine(lines[dataStart]);
      if (probe.some(c => /^(?:ns|us|ms|s|%|usecond|nsecond|msecond|second)$/i.test(c.trim()))) {
        unitRow = probe;
        dataStart++;
      }
    }

    const colKinds = headers.map((h, idx) => ({
      idx,
      raw: rawHeaders[idx],
      kind: idx === nameCol ? 'name' : classifyNcuMetric(h),
      unit: (unitRow && unitRow[idx]) || extractHeaderUnit(rawHeaders[idx])
    }));

    for (let i = dataStart; i < lines.length; i++) {
      const cols = parseCsvLine(lines[i]);
      if (cols.length <= nameCol) continue;
      const kName = demangleKernelName(cols[nameCol]);
      if (!kName) continue;
      const rec = ensure(kName);
      for (const ck of colKinds) {
        if (!ck.kind || ck.kind === 'name' || ck.idx >= cols.length) continue;
        const val = toNum(cols[ck.idx]);
        if (!Number.isFinite(val)) continue;
        if (ck.kind === 'duration') rec.durationUs = (rec.durationUs || 0) + durationToUs(val, ck.unit);
        else if (ck.kind === 'dram') rec.dramPct = val;
        else if (ck.kind === 'sm') rec.smPct = val;
        else if (ck.kind === 'tensor') rec.tcPct = val;
        else if (ck.kind === 'stall_long' && val >= 20) rec.stall = `stall:mem ${Math.round(val)}%`;
        else if (ck.kind === 'stall_short' && val >= 20 && !rec.stall) rec.stall = `stall:short ${Math.round(val)}%`;
        else if (ck.kind === 'bank_conflict' && val > 0 && !rec.stall) rec.stall = `bank-conflict ${Math.round(val)}`;
      }
    }
    for (const ck of colKinds) {
      if (!ck.kind && ck.idx !== nameCol && ck.raw && !/^(?:id|process|host|context|stream|block|grid|device)/i.test(ck.raw)) {
        unrecognizedMetrics.add(ck.raw);
      }
    }
  }

  let totalDur = 0;
  let anyMatchedMetric = false;
  for (const r of kernels.values()) {
    if (r.durationUs !== null) { totalDur += r.durationUs; anyMatchedMetric = true; }
    if (r.dramPct !== null || r.smPct !== null || r.tcPct !== null) anyMatchedMetric = true;
  }

  const entries = [];
  for (const [kName, r] of kernels.entries()) {
    const pctTime = (totalDur > 0 && r.durationUs !== null)
      ? Number(((r.durationUs / totalDur) * 100).toFixed(1))
      : null;
    const loc = kernelLocations[kName] || { file: defaultFile || `${kName}.cu`, line: 1 };
    const tags = [];
    if (r.tcPct !== null && r.tcPct >= 10) tags.push(`TC ${Math.round(r.tcPct)}%`);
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
      critical: pctTime !== null ? pctTime >= criticalThresholdPct : true,
      tag: tags.join(' · ') || 'GPU kernel'
    });
  }

  const warnings = [];
  let status = 'ok';
  if (kernels.size === 0) {
    status = 'mismatch';
    warnings.push('No Nsight Compute kernel rows found in CSV.');
  } else if (!anyMatchedMetric) {
    status = 'partial';
    const sample = [...unrecognizedMetrics].slice(0, 5).join(', ');
    warnings.push(`NCU kernel rows found (${kernels.size}), but duration/throughput metrics were unrecognized${sample ? ': ' + sample : ''}.`);
  }

  return { schemaVersion: '0.1', source: 'ncu', entries, schemaHealth: { status, warnings } };
}

/**
 * Parses Linux `perf report` (`--stdio` or field-separated `-F overhead,srcline,sym -t ,`).
 */
export function parsePerfReport(reportText, { criticalThresholdPct = 5.0 } = {}) {
  const entries = [];
  let nonEmptyDataLines = 0;

  for (const rawLine of String(reportText || '').split(/\r?\n/)) {
    const t = rawLine.trim();
    if (!t || t.startsWith('#')) continue;
    nonEmptyDataLines++;

    // Format 1: Field-separated CSV (`42.15%,kernels.cpp:88,matmul_ikj` or `42.15%,kernels.cpp:88,[.] matmul_ikj`)
    if (t.includes(',')) {
      const cols = parseCsvLine(t);
      if (cols.length >= 2) {
        const pctM = cols[0].match(/^(\d+(?:\.\d+)?)%?$/);
        const locM = cols[1].match(/^([^:\s]+):(\d+)$/);
        if (pctM && locM) {
          const pctTime = Number(parseFloat(pctM[1]).toFixed(1));
          const sym = (cols[2] || '').replace(/^\[.\]\s*/, '').trim();
          entries.push({
            file: locM[1],
            line: parseInt(locM[2], 10),
            pctTime,
            critical: pctTime >= criticalThresholdPct,
            tag: sym ? `perf · ${sym}` : 'perf hotspot'
          });
          continue;
        }
      }
    }

    // Format 2: Standard `perf report --stdio` (`42.15%  kernels.cpp:88  [.] matmul_ikj`)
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

  const schemaHealth = (nonEmptyDataLines > 0 && entries.length === 0)
    ? { status: 'mismatch', warnings: ['No srcline entries recognized in perf report (run `perf report --stdio -s srcline,symbol` or `-F overhead,srcline,sym -t ,`).'] }
    : { status: 'ok', warnings: [] };

  return { schemaVersion: '0.1', source: 'perf', entries, schemaHealth };
}

/**
 * Parses `file.py(42): func_name` frames across both Windows (`C:\dir\train.py(42): step`)
 * and POSIX (`/app/train.py(42): step`) paths.
 */
function parsePythonFrameName(name = '') {
  const m = String(name || '').trim().match(/^(.+?\.py)\((\d+)\):\s*(.+)$/);
  if (!m) return null;
  return { file: m[1].trim(), line: parseInt(m[2], 10), func: m[3].trim() };
}

/**
 * Parses standard PyTorch Kineto / Chrome Trace JSON (`traceEvents` with `ph: 'X'`)
 * directly into per-line `.py` overlay entries, correlating `python_function` frames with
 * `cuda_runtime`/`cuda_driver` launches and GPU `kernel` durations.
 */
export function parseKinetoTrace(jsonText, { criticalThresholdPct = 5.0 } = {}) {
  const raw = typeof jsonText === 'string' ? JSON.parse(jsonText) : jsonText;
  const events = Array.isArray(raw) ? raw : (Array.isArray(raw?.traceEvents) ? raw.traceEvents : null);
  if (!events) {
    return {
      schemaVersion: '0.1',
      source: 'kineto',
      entries: [],
      schemaHealth: { status: 'mismatch', warnings: ['Expected Chrome Trace JSON with a "traceEvents" array.'] }
    };
  }

  const pyFramesByTid = new Map(); // tid -> [{ ts, end, file, line, func, dur }]
  const runtimeByCorr = new Map(); // corrId -> { tid, ts, dur, name, isSync }
  const gpuKernels = []; // { corrId, dur, name }
  let totalCpuOrGpuEvents = 0;

  for (const ev of events) {
    if (!ev || ev.ph !== 'X') continue;
    const dur = Number(ev.dur) || 0;
    const ts = Number(ev.ts) || 0;
    const cat = String(ev.cat || '').toLowerCase();
    const name = String(ev.name || '');
    const tid = String(ev.tid ?? '0');

    if (cat.includes('python_function') || /\.py\(\d+\):/.test(name)) {
      const parsed = parsePythonFrameName(name);
      if (parsed) {
        if (!pyFramesByTid.has(tid)) pyFramesByTid.set(tid, []);
        pyFramesByTid.get(tid).push({ ts, end: ts + dur, dur, ...parsed });
      }
      totalCpuOrGpuEvents++;
      continue;
    }

    const corrRaw = ev.args?.correlation ?? ev.args?.corr ?? ev.args?.['External id'] ?? ev.args?.external_id;
    const corrId = corrRaw !== undefined && corrRaw !== null ? String(corrRaw) : null;

    if (cat.includes('kernel') || cat === 'gpu_memcpy' || cat === 'gpu_memset') {
      gpuKernels.push({ corrId, dur, name });
      totalCpuOrGpuEvents++;
    } else if (cat.includes('cuda_runtime') || cat.includes('cuda_driver') || cat.includes('cpu_op')) {
      const isSync = /synchronize|streamwait|device_sync/i.test(name);
      if (corrId) runtimeByCorr.set(corrId, { tid, ts, dur, name, isSync });
      totalCpuOrGpuEvents++;
    }
  }

  let totalPyFrames = 0;
  for (const arr of pyFramesByTid.values()) {
    totalPyFrames += arr.length;
    arr.sort((a, b) => a.ts - b.ts);
  }

  if (totalPyFrames === 0) {
    const warnings = totalCpuOrGpuEvents > 0
      ? ['Capture torch.profiler with with_stack=True for Python line attribution.']
      : ['No completed ("ph": "X") trace events found in Kineto JSON.'];
    return {
      schemaVersion: '0.1',
      source: 'kineto',
      entries: [],
      schemaHealth: { status: totalCpuOrGpuEvents > 0 ? 'partial' : 'mismatch', warnings }
    };
  }

  // Helper: find deepest (narrowest) enclosing python_function frame for a (tid, ts)
  function findEnclosingPyFrame(tid, ts) {
    const list = pyFramesByTid.get(tid);
    if (!list) return null;
    let best = null;
    for (const f of list) {
      if (f.ts <= ts && ts <= f.end) {
        if (!best || f.dur <= best.dur) best = f;
      }
    }
    return best;
  }

  const byLoc = new Map(); // `${file}:${line}` -> { file, line, func, gpuUs, cpuUs, syncs }
  const touch = f => {
    const k = `${f.file}:${f.line}`;
    if (!byLoc.has(k)) byLoc.set(k, { file: f.file, line: f.line, func: f.func, gpuUs: 0, cpuUs: 0, syncs: 0 });
    return byLoc.get(k);
  };

  // Attribute GPU kernels back via correlation -> runtime event -> enclosing python_function
  let totalGpuUs = 0;
  for (const k of gpuKernels) {
    totalGpuUs += k.dur;
    const rt = k.corrId ? runtimeByCorr.get(k.corrId) : null;
    if (!rt) continue;
    const frame = findEnclosingPyFrame(rt.tid, rt.ts);
    if (frame) {
      const rec = touch(frame);
      rec.gpuUs += k.dur;
    }
  }

  // Attribute sync calls and CPU frame durations
  for (const rt of runtimeByCorr.values()) {
    if (rt.isSync) {
      const frame = findEnclosingPyFrame(rt.tid, rt.ts);
      if (frame) touch(frame).syncs++;
    }
  }
  let totalCpuUs = 0;
  for (const list of pyFramesByTid.values()) {
    for (const f of list) {
      const rec = touch(f);
      rec.cpuUs += f.dur;
      totalCpuUs += f.dur;
    }
  }

  const denom = totalGpuUs > 0 ? totalGpuUs : Math.max(1, totalCpuUs);
  const entries = [];
  for (const rec of byLoc.values()) {
    const primaryUs = totalGpuUs > 0 ? rec.gpuUs : rec.cpuUs;
    if (totalGpuUs > 0 && rec.gpuUs === 0 && rec.syncs === 0) continue;
    const pctTime = Number(Math.min(100, (primaryUs / denom) * 100).toFixed(1));
    const tags = [];
    if (totalGpuUs > 0) tags.push(`GPU ${Math.round(pctTime)}%`);
    else tags.push(`CPU ${Math.round(pctTime)}%`);
    if (rec.syncs > 0) tags.push('sync');
    if (rec.func) tags.push(rec.func);

    entries.push({
      file: rec.file,
      line: rec.line,
      func: rec.func,
      pctTime,
      critical: pctTime >= criticalThresholdPct || rec.syncs > 0,
      tag: tags.join(' · ')
    });
  }

  entries.sort((a, b) => (b.pctTime || 0) - (a.pctTime || 0));
  return { schemaVersion: '0.1', source: 'kineto', entries, schemaHealth: { status: 'ok', warnings: [] } };
}

/**
 * Parses standard `py-spy` / Speedscope JSON (`shared.frames` + `sampled` or `evented` profiles).
 */
export function parseSpeedscopeJson(jsonText, { criticalThresholdPct = 5.0 } = {}) {
  const raw = typeof jsonText === 'string' ? JSON.parse(jsonText) : jsonText;
  const frames = raw?.shared?.frames;
  const profiles = raw?.profiles;
  if (!Array.isArray(frames) || !Array.isArray(profiles) || profiles.length === 0) {
    return {
      schemaVersion: '0.1',
      source: 'speedscope',
      entries: [],
      schemaHealth: { status: 'mismatch', warnings: ['Expected Speedscope JSON with "shared.frames" and "profiles".'] }
    };
  }

  const weightByLoc = new Map(); // `${file}:${line}` -> { file, line, func, weight }
  let totalWeight = 0;

  const creditFrame = (frameIdx, w) => {
    const f = frames[frameIdx];
    if (!f || !f.file || !Number.isFinite(Number(f.line)) || w <= 0) return;
    const line = Math.max(1, Math.round(Number(f.line)));
    const key = `${f.file}:${line}`;
    if (!weightByLoc.has(key)) weightByLoc.set(key, { file: String(f.file), line, func: String(f.name || ''), weight: 0 });
    weightByLoc.get(key).weight += w;
    totalWeight += w;
  };

  for (const prof of profiles) {
    if (!prof) continue;
    if (prof.type === 'sampled' && Array.isArray(prof.samples)) {
      const weights = Array.isArray(prof.weights) ? prof.weights : [];
      for (let i = 0; i < prof.samples.length; i++) {
        const stack = prof.samples[i];
        const w = Number(weights[i] ?? 1);
        if (!Array.isArray(stack) || stack.length === 0) continue;
        // Credit leaf-most frame with file+line
        for (let k = stack.length - 1; k >= 0; k--) {
          const f = frames[stack[k]];
          if (f && f.file && Number.isFinite(Number(f.line))) {
            creditFrame(stack[k], w);
            break;
          }
        }
      }
    } else if (prof.type === 'evented' && Array.isArray(prof.events)) {
      const openStack = [];
      let prevAt = null;
      for (const ev of prof.events) {
        const at = Number(ev.at) || 0;
        if (prevAt !== null && at > prevAt && openStack.length > 0) {
          const topIdx = openStack[openStack.length - 1];
          creditFrame(topIdx, at - prevAt);
        }
        if (ev.type === 'O') openStack.push(ev.frame);
        else if (ev.type === 'C') openStack.pop();
        prevAt = at;
      }
    }
  }

  if (totalWeight <= 0 || weightByLoc.size === 0) {
    return {
      schemaVersion: '0.1',
      source: 'speedscope',
      entries: [],
      schemaHealth: { status: 'partial', warnings: ['Speedscope profile parsed, but no frames contained file/line attribution.'] }
    };
  }

  const entries = [];
  for (const rec of weightByLoc.values()) {
    const pctTime = Number(((rec.weight / totalWeight) * 100).toFixed(1));
    entries.push({
      file: rec.file,
      line: rec.line,
      func: rec.func,
      pctTime,
      critical: pctTime >= criticalThresholdPct,
      tag: rec.func ? `py-spy · ${rec.func}` : 'py-spy hotspot'
    });
  }
  entries.sort((a, b) => (b.pctTime || 0) - (a.pctTime || 0));
  return { schemaVersion: '0.1', source: 'speedscope', entries, schemaHealth: { status: 'ok', warnings: [] } };
}

/**
 * Parses Scalene 1.x (`n_cpu_percent_python`, `n_cpu_percent_c`, `n_gpu_percent`, `n_copy_mb_s`)
 * and Scalene 2.x (`cpu_percent_python`, `cpu_percent_c`, `gpu_percent`, `copy_mb_s`) JSON reports.
 */
export function parseScaleneJson(jsonText, { criticalThresholdPct = 5.0 } = {}) {
  const raw = typeof jsonText === 'string' ? JSON.parse(jsonText) : jsonText;
  if (!raw || typeof raw !== 'object' || !raw.files || typeof raw.files !== 'object' || Array.isArray(raw.files)) {
    return {
      schemaVersion: '0.1',
      source: 'scalene',
      entries: [],
      schemaHealth: { status: 'mismatch', warnings: ['Expected Scalene JSON with a "files" object.'] }
    };
  }

  const entries = [];
  let totalLineObjs = 0;
  let recognizedKeyCount = 0;

  for (const [filePath, fileData] of Object.entries(raw.files)) {
    const lines = Array.isArray(fileData?.lines) ? fileData.lines : [];
    for (const ln of lines) {
      if (!ln || typeof ln !== 'object') continue;
      totalLineObjs++;
      const lineNo = Number(ln.lineno ?? ln.line);
      if (!Number.isFinite(lineNo) || lineNo < 1) continue;

      const pyRaw = ln.n_cpu_percent_python ?? ln.cpu_percent_python;
      const cRaw = ln.n_cpu_percent_c ?? ln.cpu_percent_c;
      const gpuRaw = ln.n_gpu_percent ?? ln.gpu_percent;
      const copyRaw = ln.n_copy_mb_s ?? ln.copy_mb_s;

      const hasAnyKey = [pyRaw, cRaw, gpuRaw, copyRaw].some(v => v !== undefined && v !== null && Number.isFinite(Number(v)));
      if (!hasAnyKey) continue;
      recognizedKeyCount++;

      const pyPct = Number(pyRaw) || 0;
      const cPct = Number(cRaw) || 0;
      const gpuPct = Number(gpuRaw) || 0;
      const copyMb = Number(copyRaw) || 0;
      const totalPct = Number(Math.min(100, Math.max(pyPct + cPct, gpuPct)).toFixed(1));
      if (totalPct <= 0 && copyMb <= 0) continue;

      const tagParts = [];
      if (pyPct > 0) tagParts.push(`Py ${Math.round(pyPct)}%`);
      if (cPct > 0) tagParts.push(`Native ${Math.round(cPct)}%`);
      if (gpuPct > 0) tagParts.push(`GPU ${Math.round(gpuPct)}%`);
      if (copyMb >= 10) tagParts.push(`copy ${Math.round(copyMb)}MB/s`);

      entries.push({
        file: String(filePath),
        line: Math.round(lineNo),
        code: typeof ln.line === 'string' ? ln.line.trim() : '',
        pctTime: totalPct,
        critical: totalPct >= criticalThresholdPct,
        tag: tagParts.join(' · ') || 'Scalene hotspot'
      });
    }
  }

  const schemaHealth = (totalLineObjs > 0 && recognizedKeyCount === 0)
    ? { status: 'partial', warnings: ['Scalene "files[*].lines" found, but zero recognized Scalene 1.x/2.x numeric metric keys matched.'] }
    : { status: 'ok', warnings: [] };

  entries.sort((a, b) => (b.pctTime || 0) - (a.pctTime || 0));
  return { schemaVersion: '0.1', source: 'scalene', entries, schemaHealth };
}

/**
 * Parses generic structured hotspot JSON reports (including `mousetrap --json` across
 * `python`, pipeline `run`, `static`, `cuda`/`ncu` modes) into `.mouselens/overlay.json`.
 */
export function parseMousetrapReport(jsonText, {
  kernelLocations = {},
  defaultFile = '',
  criticalThresholdPct = 5.0
} = {}) {
  const raw = typeof jsonText === 'string' ? JSON.parse(jsonText) : jsonText;
  if (!raw || typeof raw !== 'object') {
    return {
      schemaVersion: '0.1',
      source: 'mousetrap',
      entries: [],
      schemaHealth: { status: 'mismatch', warnings: ['Invalid JSON report object.'] }
    };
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

  const schemaHealth = entries.length === 0
    ? { status: 'mismatch', warnings: ['No recognized hotspot entries found in structured JSON report.'] }
    : { status: 'ok', warnings: [] };

  return {
    schemaVersion: '0.1',
    source: (raw && raw.source) || 'mousetrap',
    entries,
    schemaHealth
  };
}

/**
 * Unified auto-detect router for any standard C++, CUDA, or Python profiler report.
 */
export function importProfilerReport(content, { format = 'auto', filePath = '', ...opts } = {}) {
  const fmt = String(format || 'auto').toLowerCase();
  if (fmt === 'ncu') return parseNcuCsv(content, opts);
  if (fmt === 'perf') return parsePerfReport(content, opts);
  if (fmt === 'kineto') return parseKinetoTrace(content, opts);
  if (fmt === 'speedscope') return parseSpeedscopeJson(content, opts);
  if (fmt === 'scalene') return parseScaleneJson(content, opts);
  if (fmt === 'mousetrap') return parseMousetrapReport(content, opts);

  const text = typeof content === 'string' ? content : JSON.stringify(content);
  const trimmed = text.trim();
  const ext = path.extname(String(filePath || '')).toLowerCase();

  if (fmt === 'json' || ext === '.json' || trimmed.startsWith('{') || trimmed.startsWith('[')) {
    let parsed;
    try {
      parsed = typeof content === 'string' ? JSON.parse(trimmed) : content;
    } catch (err) {
      return {
        schemaVersion: '0.1',
        source: 'json',
        entries: [],
        schemaHealth: { status: 'mismatch', warnings: [`Invalid JSON syntax: ${err.message}`] }
      };
    }
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      if (Array.isArray(parsed.traceEvents)) return parseKinetoTrace(parsed, opts);
      if (parsed.shared && Array.isArray(parsed.shared.frames) && Array.isArray(parsed.profiles)) return parseSpeedscopeJson(parsed, opts);
      if (parsed.files && typeof parsed.files === 'object' && !Array.isArray(parsed.files)) return parseScaleneJson(parsed, opts);
    }
    return parseMousetrapReport(parsed, opts);
  }

  if (ext === '.csv' || /Kernel Name/i.test(trimmed)) {
    return parseNcuCsv(text, opts);
  }
  return parsePerfReport(text, opts);
}

export function writeOverlayJson(outPath, overlay) {
  const abs = path.resolve(outPath);
  fs.mkdirSync(path.dirname(abs), { recursive: true });
  fs.writeFileSync(abs, JSON.stringify(overlay, null, 2) + '\n', 'utf8');
  return abs;
}
