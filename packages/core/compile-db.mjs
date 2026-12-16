/**
 * mouselens · compile_commands.json Loader, @response.rsp Expander & Header Host-TU Borrower
 * Discovers CMake/Ninja/Bear `compile_commands.json` from the source file's ancestor
 * directories, recursively expands `@response.rsp` files, preserves real ISA/CUDA/include
 * flags, and borrows sibling/host TU contexts when inspecting `.h`/`.hpp`/`.cuh` headers.
 */
import fs from 'node:fs';
import path from 'node:path';

const CANDIDATE_REL_PATHS = [
  'compile_commands.json',
  path.join('build', 'compile_commands.json'),
  path.join('out', 'build', 'compile_commands.json'),
  path.join('cmake-build-release', 'compile_commands.json'),
  path.join('cmake-build-debug', 'compile_commands.json')
];

export function isHeaderFile(filePath = '') {
  return /\.(?:h|hh|hpp|hxx|cuh)$/i.test(String(filePath || ''));
}

export function normalizePathKey(p) {
  if (!p) return '';
  const resolved = path.resolve(String(p));
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

export function normalizeDisplayPath(p) {
  return String(p || '').replace(/\\/g, '/');
}

export function buildLineDirective(filePath) {
  const clean = normalizeDisplayPath(filePath).replace(/"/g, '\\"');
  return `#line 1 "${clean}"\n`;
}

export function tokenizeCommand(cmd) {
  const s = String(cmd || '');
  const tokens = [];
  let cur = '';
  let quote = null;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quote) {
      if (ch === '\\' && quote === '"' && i + 1 < s.length && (s[i + 1] === '"' || s[i + 1] === '\\')) {
        cur += s[++i];
      } else if (ch === quote) {
        quote = null;
      } else {
        cur += ch;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      continue;
    }
    if (/\s/.test(ch)) {
      if (cur.length > 0) { tokens.push(cur); cur = ''; }
      continue;
    }
    cur += ch;
  }
  if (cur.length > 0) tokens.push(cur);
  return tokens;
}

export function expandResponseFiles(args, baseDir = '', depth = 0) {
  if (depth > 5 || !Array.isArray(args)) return Array.isArray(args) ? args : [];
  const out = [];
  for (const arg of args) {
    if (typeof arg === 'string' && arg.startsWith('@') && arg.length > 1) {
      const rspRef = arg.slice(1);
      const rspPath = path.isAbsolute(rspRef) ? rspRef : (baseDir ? path.resolve(baseDir, rspRef) : path.resolve(rspRef));
      if (fs.existsSync(rspPath) && fs.statSync(rspPath).isFile()) {
        try {
          const content = fs.readFileSync(rspPath, 'utf8');
          const nested = tokenizeCommand(content);
          out.push(...expandResponseFiles(nested, path.dirname(rspPath), depth + 1));
          continue;
        } catch {
          // Fall through if unreadable
        }
      }
    }
    out.push(arg);
  }
  return out;
}

export function detectCompilerFamily(bin = '') {
  const base = path.basename(String(bin || '')).toLowerCase().replace(/\.exe$/, '');
  if (!base) return 'unknown';
  if (base === 'nvcc') return 'nvcc';
  if (base === 'cl') return 'msvc';
  if (base === 'clang-cl' || base.includes('clang')) return 'clang';
  if (base === 'gcc' || base === 'g++' || base === 'cc' || base === 'c++' || /^g(\+\+|cc)-\d+/.test(base)) return 'gcc';
  return 'unknown';
}

export function findCompileCommands(sourceFile, workspaceRoot = null) {
  const startDir = sourceFile && fs.existsSync(sourceFile)
    ? path.dirname(path.resolve(sourceFile))
    : (sourceFile && path.isAbsolute(sourceFile)
      ? path.dirname(sourceFile)
      : (workspaceRoot ? path.resolve(workspaceRoot) : null));
  if (!startDir) return null;

  const stopDir = workspaceRoot ? path.resolve(workspaceRoot) : null;
  let dir = startDir;
  for (let depth = 0; depth < 8; depth++) {
    for (const rel of CANDIDATE_REL_PATHS) {
      const candidate = path.join(dir, rel);
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
        return candidate;
      }
    }
    if (stopDir && normalizePathKey(dir) === normalizePathKey(stopDir)) break;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return null;
}

function resolveDir(dirPath, baseDir) {
  if (!dirPath) return '';
  if (path.isAbsolute(dirPath)) return dirPath;
  return baseDir ? path.resolve(baseDir, dirPath) : path.resolve(dirPath);
}

export function extractCompileFlags(entry) {
  const directory = entry.directory || '';
  const rawArgs = Array.isArray(entry.arguments) && entry.arguments.length > 0
    ? entry.arguments.slice()
    : tokenizeCommand(entry.command || '');
  const args = expandResponseFiles(rawArgs, directory);

  const compilerBin = args[0] || '';
  const compilerFamily = detectCompilerFamily(compilerBin);

  const includeDirs = [];
  const quoteIncludeDirs = [];
  const systemIncludeDirs = [];
  const forcedIncludes = [];
  const defines = [];
  const passthroughFlags = [];
  let stdFlag = null;
  let cudaArch = null;
  let outputObjectPath = entry.output ? resolveDir(entry.output, directory) : null;

  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (!a) continue;

    // Capture output object path (`-o <path>` / `/Fo<path>`) without passing `-o` to live compilers
    if (a === '-o') {
      if (i + 1 < args.length && !outputObjectPath) outputObjectPath = resolveDir(args[i + 1], directory);
      i++;
      continue;
    }
    if (a.startsWith('-o') && a.length > 2 && !a.startsWith('-o2') && !a.startsWith('-o3')) {
      if (!outputObjectPath) outputObjectPath = resolveDir(a.slice(2), directory);
      continue;
    }
    if (/^\/Fo/i.test(a) && a.length > 3) {
      if (!outputObjectPath) outputObjectPath = resolveDir(a.slice(3), directory);
      continue;
    }

    // Skip blocking output / dependency / Werror flags
    if (a === '-MF' || a === '-MT' || a === '-MQ') { i++; continue; }
    if (
      a === '-c' || a === '/c' || a === '-Werror' || a === '/WX' ||
      a === '-MD' || a === '-MMD' || a === '-MP' || a === '/showIncludes' ||
      /^\/F[oaedp]/i.test(a) || /^-Werror=/.test(a)
    ) {
      continue;
    }

    // Include dirs: -I, /I, -isystem, -iquote, /external:I
    if (a === '-I' || a === '/I') {
      if (i + 1 < args.length) includeDirs.push(resolveDir(args[++i], directory));
      continue;
    }
    if ((a.startsWith('-I') || a.startsWith('/I')) && a.length > 2) {
      includeDirs.push(resolveDir(a.slice(2), directory));
      continue;
    }
    if (a === '-iquote') {
      if (i + 1 < args.length) quoteIncludeDirs.push(resolveDir(args[++i], directory));
      continue;
    }
    if (a.startsWith('-iquote') && a.length > 7) {
      quoteIncludeDirs.push(resolveDir(a.slice(7), directory));
      continue;
    }
    if (a === '-isystem' || a === '/external:I') {
      if (i + 1 < args.length) systemIncludeDirs.push(resolveDir(args[++i], directory));
      continue;
    }
    if (a.startsWith('-isystem') && a.length > 8) {
      systemIncludeDirs.push(resolveDir(a.slice(8), directory));
      continue;
    }

    // Forced includes: -include <file>, /FI<file>
    if (a === '-include' || a === '/FI') {
      if (i + 1 < args.length) forcedIncludes.push(resolveDir(args[++i], directory));
      continue;
    }
    if (a.startsWith('/FI') && a.length > 3) {
      forcedIncludes.push(resolveDir(a.slice(3), directory));
      continue;
    }

    // Defines: -D, /D
    if (a === '-D' || a === '/D') {
      if (i + 1 < args.length) defines.push(args[++i]);
      continue;
    }
    if ((a.startsWith('-D') || a.startsWith('/D')) && a.length > 2) {
      defines.push(a.slice(2));
      continue;
    }

    // Language standard
    if (a.startsWith('-std=')) { stdFlag = a.slice(5); continue; }
    if (a.startsWith('/std:')) { stdFlag = a.slice(5); continue; }

    // CUDA arch
    const archM = a.match(/(?:--cuda-gpu-arch=|--gpu-architecture=|-arch=)(sm_\d+)/i)
      || a.match(/code=(sm_\d+)/i);
    if (archM) {
      cudaArch = archM[1].toLowerCase();
      continue;
    }

    // Preserved ISA / CUDA semantics flags
    if (
      /^(?:-march=|-mcpu=|-mavx\w*|-mfma\b|-mf16c\b|-msse\w*|--expt-relaxed-constexpr|--expt-extended-lambda|-use_fast_math|--use_fast_math)/i.test(a) ||
      /^\/arch:/i.test(a)
    ) {
      passthroughFlags.push(a);
    }
  }

  return {
    directory,
    compilerBin,
    compilerFamily,
    includeDirs: [...new Set(includeDirs)],
    quoteIncludeDirs: [...new Set(quoteIncludeDirs)],
    systemIncludeDirs: [...new Set(systemIncludeDirs)],
    forcedIncludes: [...new Set(forcedIncludes)],
    defines: [...new Set(defines)],
    passthroughFlags: [...new Set(passthroughFlags)],
    stdFlag,
    cudaArch,
    outputObjectPath
  };
}

export function formatFlagsForAdapter(extracted, adapter = 'clang') {
  if (!extracted) return [];
  const flags = [];
  if (adapter === 'msvc') {
    for (const dir of [...extracted.quoteIncludeDirs, ...extracted.includeDirs, ...extracted.systemIncludeDirs]) {
      flags.push(`/I${dir}`);
    }
    for (const fi of extracted.forcedIncludes || []) {
      flags.push(`/FI${fi}`);
    }
    for (const def of extracted.defines) {
      flags.push(`/D${def}`);
    }
    if (extracted.stdFlag && extracted.stdFlag.startsWith('c++')) {
      flags.push(`/std:${extracted.stdFlag}`);
    }
    for (const pf of extracted.passthroughFlags || []) {
      if (/^\/arch:/i.test(pf)) flags.push(pf);
    }
    return flags;
  }

  // clang / gcc / nvcc share -I, -D, -std=
  for (const dir of extracted.quoteIncludeDirs || []) {
    if (adapter === 'nvcc') flags.push('-I', dir);
    else flags.push('-iquote', dir);
  }
  for (const dir of extracted.includeDirs) {
    flags.push('-I', dir);
  }
  for (const dir of extracted.systemIncludeDirs) {
    if (adapter === 'nvcc') flags.push('-I', dir);
    else flags.push('-isystem', dir);
  }
  for (const fi of extracted.forcedIncludes || []) {
    flags.push('-include', fi);
  }
  for (const def of extracted.defines) {
    flags.push(`-D${def}`);
  }
  if (extracted.stdFlag && /^c(\+\+)?\d+/.test(extracted.stdFlag)) {
    flags.push(`-std=${extracted.stdFlag}`);
  }
  for (const pf of extracted.passthroughFlags || []) {
    if (adapter === 'nvcc') {
      if (/^(?:--expt-relaxed-constexpr|--expt-extended-lambda|-use_fast_math|--use_fast_math)$/i.test(pf)) {
        flags.push(pf);
      }
    } else if (/^(?:-march=|-mcpu=|-mavx\w*|-mfma\b|-mf16c\b|-msse\w*)$/i.test(pf)) {
      flags.push(pf);
    }
  }
  return flags;
}

function resolveEntryFile(entry, dbPath) {
  if (!entry || !entry.file) return '';
  return path.isAbsolute(entry.file)
    ? entry.file
    : path.resolve(entry.directory || path.dirname(dbPath), entry.file);
}

function findHostTuForHeader(entries, headerPath, dbPath) {
  const headerBase = path.basename(headerPath);
  const headerStem = path.basename(headerPath, path.extname(headerPath)).toLowerCase();
  const headerDirNorm = normalizePathKey(path.dirname(headerPath));
  const isCudaHdr = /\.cuh$/i.test(headerPath);

  const candidates = entries
    .map(e => ({ entry: e, absFile: resolveEntryFile(e, dbPath) }))
    .filter(x => x.absFile && !isHeaderFile(x.absFile));

  if (candidates.length === 0) return null;

  // Priority 1: Sibling TU with matching stem (e.g. attention.cuh -> attention.cu, math.hpp -> math.cpp)
  const sibling = candidates.find(c => {
    const stem = path.basename(c.absFile, path.extname(c.absFile)).toLowerCase();
    return stem === headerStem && normalizePathKey(path.dirname(c.absFile)) === headerDirNorm;
  }) || candidates.find(c => path.basename(c.absFile, path.extname(c.absFile)).toLowerCase() === headerStem);
  if (sibling) return sibling;

  // Priority 2: TU on disk that explicitly #includes this header basename
  const escBase = headerBase.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const incRe = new RegExp(`#\\s*include\\s*[<"](?:[^>"]*[\\\\/])?${escBase}[>"]`);
  const includers = [];
  for (const c of candidates) {
    if (!fs.existsSync(c.absFile)) continue;
    try {
      const txt = fs.readFileSync(c.absFile, 'utf8');
      if (incRe.test(txt)) {
        const sameDir = normalizePathKey(path.dirname(c.absFile)) === headerDirNorm ? 1 : 0;
        const kindMatch = isCudaHdr ? (/\.cu$/i.test(c.absFile) ? 1 : 0) : (!/\.cu$/i.test(c.absFile) ? 1 : 0);
        includers.push({ ...c, score: sameDir * 2 + kindMatch });
      }
    } catch {
      // Ignore unreadable TU
    }
  }
  if (includers.length > 0) {
    includers.sort((a, b) => b.score - a.score);
    return includers[0];
  }

  // Priority 3: Same directory or matching language kind TU
  const sameKind = candidates.find(c => isCudaHdr ? /\.cu$/i.test(c.absFile) : !/\.cu$/i.test(c.absFile));
  return sameKind || candidates[0];
}

export function resolveCompileContext(sourceFile, { workspaceRoot = null, compileCommandsPath = '' } = {}) {
  const dbPath = (compileCommandsPath && fs.existsSync(compileCommandsPath))
    ? path.resolve(compileCommandsPath)
    : findCompileCommands(sourceFile, workspaceRoot);
  if (!dbPath) return null;

  let entries;
  try {
    entries = JSON.parse(fs.readFileSync(dbPath, 'utf8'));
  } catch {
    return null;
  }
  if (!Array.isArray(entries) || entries.length === 0) return null;

  const targetNorm = normalizePathKey(sourceFile);
  const targetBase = path.basename(sourceFile || '').toLowerCase();

  let matched = entries.find(e => normalizePathKey(resolveEntryFile(e, dbPath)) === targetNorm);
  let borrowedFromHostTu = false;
  let hostTuFile = null;

  if (!matched && targetBase && !isHeaderFile(sourceFile)) {
    const byBase = entries.filter(e => e && e.file && path.basename(e.file).toLowerCase() === targetBase);
    if (byBase.length === 1) matched = byBase[0];
  }

  if (!matched && isHeaderFile(sourceFile)) {
    const host = findHostTuForHeader(entries, sourceFile, dbPath);
    if (host) {
      matched = host.entry;
      hostTuFile = host.absFile;
      borrowedFromHostTu = true;
    }
  }

  if (!matched) return null;
  const extracted = extractCompileFlags(matched);
  return {
    compileCommandsPath: dbPath,
    matchedFile: matched.file,
    isHeader: isHeaderFile(sourceFile),
    borrowedFromHostTu,
    hostTuFile,
    ...extracted
  };
}
