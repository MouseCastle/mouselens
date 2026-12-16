/**
 * mouselens · compile_commands.json Loader & Flag Extractor
 * Discovers CMake/Ninja/Bear `compile_commands.json` from the source file's ancestor
 * directories and extracts real `-I`, `-isystem`, `-D`, `-std=`, and CUDA arch flags
 * so real-world C++/CUDA repositories compile cleanly without manual setup.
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

function normalizePath(p) {
  if (!p) return '';
  const resolved = path.resolve(String(p));
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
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

export function detectCompilerFamily(bin = '') {
  const base = path.basename(String(bin || '')).toLowerCase().replace(/\.exe$/, '');
  if (!base) return 'unknown';
  if (base === 'nvcc') return 'nvcc';
  if (base === 'cl' || base === 'clang-cl') return base === 'clang-cl' ? 'clang' : 'msvc';
  if (base.includes('clang')) return 'clang';
  if (base === 'gcc' || base === 'g++' || base === 'cc' || base === 'c++' || /^g(\+\+|cc)-\d+/.test(base)) return 'gcc';
  return 'unknown';
}

export function findCompileCommands(sourceFile, workspaceRoot = null) {
  const startDir = sourceFile && fs.existsSync(sourceFile)
    ? path.dirname(path.resolve(sourceFile))
    : (workspaceRoot ? path.resolve(workspaceRoot) : null);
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
    if (stopDir && normalizePath(dir) === normalizePath(stopDir)) break;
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
  const args = Array.isArray(entry.arguments) && entry.arguments.length > 0
    ? entry.arguments.slice()
    : tokenizeCommand(entry.command || '');

  const compilerBin = args[0] || '';
  const compilerFamily = detectCompilerFamily(compilerBin);

  const includeDirs = [];
  const systemIncludeDirs = [];
  const defines = [];
  let stdFlag = null;
  let cudaArch = null;

  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (!a) continue;

    // Include dirs: -I<dir>, -I <dir>, /I<dir>, /I <dir>, -isystem <dir>
    if (a === '-I' || a === '/I') {
      if (i + 1 < args.length) includeDirs.push(resolveDir(args[++i], directory));
      continue;
    }
    if ((a.startsWith('-I') || a.startsWith('/I')) && a.length > 2) {
      includeDirs.push(resolveDir(a.slice(2), directory));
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

    // Defines: -D<def>, -D <def>, /D<def>, /D <def>
    if (a === '-D' || a === '/D') {
      if (i + 1 < args.length) defines.push(args[++i]);
      continue;
    }
    if ((a.startsWith('-D') || a.startsWith('/D')) && a.length > 2) {
      defines.push(a.slice(2));
      continue;
    }

    // Language standard
    if (a.startsWith('-std=')) {
      stdFlag = a.slice(5);
      continue;
    }
    if (a.startsWith('/std:')) {
      stdFlag = a.slice(5);
      continue;
    }

    // CUDA arch
    const archM = a.match(/(?:--cuda-gpu-arch=|--gpu-architecture=|-arch=)(sm_\d+)/i)
      || a.match(/code=(sm_\d+)/i);
    if (archM) {
      cudaArch = archM[1].toLowerCase();
      continue;
    }
  }

  return {
    directory,
    compilerBin,
    compilerFamily,
    includeDirs: [...new Set(includeDirs)],
    systemIncludeDirs: [...new Set(systemIncludeDirs)],
    defines: [...new Set(defines)],
    stdFlag,
    cudaArch
  };
}

export function formatFlagsForAdapter(extracted, adapter = 'clang') {
  if (!extracted) return [];
  const flags = [];
  if (adapter === 'msvc') {
    for (const dir of [...extracted.includeDirs, ...extracted.systemIncludeDirs]) {
      flags.push(`/I${dir}`);
    }
    for (const def of extracted.defines) {
      flags.push(`/D${def}`);
    }
    if (extracted.stdFlag) {
      const msvcStd = extracted.stdFlag.startsWith('c++') ? extracted.stdFlag : null;
      if (msvcStd) flags.push(`/std:${msvcStd}`);
    }
    return flags;
  }

  // clang / gcc / nvcc share -I, -D, -std=
  for (const dir of extracted.includeDirs) {
    flags.push('-I', dir);
  }
  for (const dir of extracted.systemIncludeDirs) {
    if (adapter === 'nvcc') flags.push('-I', dir);
    else flags.push('-isystem', dir);
  }
  for (const def of extracted.defines) {
    flags.push(`-D${def}`);
  }
  if (extracted.stdFlag && /^c(\+\+)?\d+/.test(extracted.stdFlag)) {
    flags.push(`-std=${extracted.stdFlag}`);
  }
  return flags;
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

  const targetNorm = normalizePath(sourceFile);
  const targetBase = path.basename(sourceFile || '').toLowerCase();

  let matched = entries.find(e => {
    if (!e || !e.file) return false;
    const entryPath = path.isAbsolute(e.file) ? e.file : path.resolve(e.directory || path.dirname(dbPath), e.file);
    return normalizePath(entryPath) === targetNorm;
  });

  if (!matched && targetBase) {
    const byBase = entries.filter(e => e && e.file && path.basename(e.file).toLowerCase() === targetBase);
    if (byBase.length === 1) matched = byBase[0];
  }

  if (!matched) return null;
  const extracted = extractCompileFlags(matched);
  return {
    compileCommandsPath: dbPath,
    matchedFile: matched.file,
    ...extracted
  };
}
