/**
 * mouselens · Hardware-Execution IR v0.3
 * Pure mechanical schema (CPU SIMD & GPU SIMT/Warp target-agnostic + deterministic bottleneck metrics).
 * Zero subjective "expected lanes" or prose fields.
 */

export const IR_SCHEMA_VERSION = '0.3';

export function hashSource(str) {
  const s = String(str || '').replace(/\r\n/g, '\n').trim();
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(36);
}

/**
 * Hardware profile constants (CPU SIMD & CUDA GPU SM).
 */
export const TARGET_PROFILES = {
  'cpu-x86-avx2': {
    kind: 'cpu',
    laneWidth: 8,         // 256-bit YMM / 32-bit float
    memGranuleBytes: 64,  // L1 cache line
    bankCount: null
  },
  'cpu-x86-avx512': {
    kind: 'cpu',
    laneWidth: 16,
    memGranuleBytes: 64,
    bankCount: null
  },
  'cpu-arm-neon': {
    kind: 'cpu',
    laneWidth: 4,
    memGranuleBytes: 64,
    bankCount: null
  },
  'gpu-cuda-sm': {
    kind: 'gpu',
    laneWidth: 32,        // CUDA warp
    memGranuleBytes: 128, // Global coalesced sector
    bankCount: 32         // Shared memory banks
  }
};

export function isCudaFile(fileName = '') {
  return /\.(?:cu|cuh)$/i.test(String(fileName || ''));
}

export function detectTargetKind(srcText = '', fileName = '') {
  if (isCudaFile(fileName) || /\b__global__\b/.test(String(srcText || ''))) return 'gpu';
  return 'cpu';
}

export function computeMemUtil(strideElems, elemBytes, memGranuleBytes = 64) {
  const s = Math.max(1, Number(strideElems) || 1);
  const eb = Math.max(1, Number(elemBytes) || 4);
  const elemsPerLine = Math.max(1, memGranuleBytes / eb);
  const usedPerLine = s >= elemsPerLine ? 1 : (elemsPerLine / s);
  return Math.min(1, (usedPerLine * eb) / memGranuleBytes);
}
