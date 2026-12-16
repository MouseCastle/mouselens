/**
 * mouselens · Shared Process Execution Helper (Sync & Cancellable Async)
 * Supports AbortSignal cancellation so VS Code Extension Host and `mouselens serve`
 * never freeze or leave orphaned compiler processes on rapid edits/saves.
 */
import { spawn, spawnSync } from 'node:child_process';

function buildDeterministicEnv(env) {
  return {
    ...process.env,
    LC_ALL: 'C',
    LANG: 'C',
    LANGUAGE: 'C',
    VSLANG: '1033',
    ...(env || {})
  };
}

export function runProcessSync(bin, args, { cwd, env, windowsVerbatimArguments = false } = {}) {
  return spawnSync(bin, args, {
    cwd,
    env: buildDeterministicEnv(env),
    encoding: 'utf8',
    windowsVerbatimArguments,
    stdio: ['ignore', 'pipe', 'pipe']
  });
}

export function runProcessAsync(bin, args, { cwd, env, signal = null, windowsVerbatimArguments = false } = {}) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      const err = new Error('Compilation aborted');
      err.name = 'AbortError';
      err.code = 'ABORT_ERR';
      reject(err);
      return;
    }

    const child = spawn(bin, args, {
      cwd,
      env: buildDeterministicEnv(env),
      windowsVerbatimArguments,
      stdio: ['ignore', 'pipe', 'pipe']
    });

    let stdout = '';
    let stderr = '';
    let settled = false;

    const onAbort = () => {
      if (settled) return;
      settled = true;
      try { child.kill(); } catch {}
      const err = new Error('Compilation aborted');
      err.name = 'AbortError';
      err.code = 'ABORT_ERR';
      reject(err);
    };

    if (signal) signal.addEventListener('abort', onAbort, { once: true });

    child.stdout?.setEncoding('utf8');
    child.stderr?.setEncoding('utf8');
    child.stdout?.on('data', chunk => { stdout += chunk; });
    child.stderr?.on('data', chunk => { stderr += chunk; });

    child.on('error', err => {
      if (settled) return;
      settled = true;
      if (signal) signal.removeEventListener('abort', onAbort);
      resolve({ status: null, stdout, stderr, error: err });
    });

    child.on('close', code => {
      if (settled) return;
      settled = true;
      if (signal) signal.removeEventListener('abort', onAbort);
      resolve({ status: code, stdout, stderr, error: null });
    });
  });
}

export function isAbortError(err) {
  return Boolean(err && (err.name === 'AbortError' || err.code === 'ABORT_ERR'));
}
