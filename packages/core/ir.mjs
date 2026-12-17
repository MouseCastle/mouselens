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
    isaLabel: 'AVX2',
    regBits: 256,
    laneWidth: 8,         // 256-bit YMM / 32-bit float
    memGranuleBytes: 64,  // L1 cache line
    bankCount: null
  },
  'cpu-x86-avx512': {
    kind: 'cpu',
    isaLabel: 'AVX-512',
    regBits: 512,
    laneWidth: 16,
    memGranuleBytes: 64,
    bankCount: null
  },
  'cpu-arm-neon': {
    kind: 'cpu',
    isaLabel: 'NEON',
    regBits: 128,
    laneWidth: 4,
    memGranuleBytes: 64,
    bankCount: null
  },
  'gpu-cuda-sm': {
    kind: 'gpu',
    isaLabel: 'Warp32',
    regBits: 1024,
    laneWidth: 32,        // CUDA warp
    memGranuleBytes: 128, // Global coalesced sector
    bankCount: 32         // Shared memory banks
  }
};

/**
 * Modern CUDA SM architectural ceilings for exact theoretical occupancy calculation.
 */
export const CUDA_SM_SPECS = {
  sm_75: { arch: 'sm_75', name: 'Turing', maxWarpsPerSm: 32, maxRegsPerSm: 65536, maxSmemBytes: 65536 },
  sm_80: { arch: 'sm_80', name: 'Ampere A100', maxWarpsPerSm: 64, maxRegsPerSm: 65536, maxSmemBytes: 167936 },
  sm_86: { arch: 'sm_86', name: 'Ampere GA10x', maxWarpsPerSm: 48, maxRegsPerSm: 65536, maxSmemBytes: 102400 },
  sm_89: { arch: 'sm_89', name: 'Ada Lovelace', maxWarpsPerSm: 48, maxRegsPerSm: 65536, maxSmemBytes: 102400 },
  sm_90: { arch: 'sm_90', name: 'Hopper H100', maxWarpsPerSm: 64, maxRegsPerSm: 65536, maxSmemBytes: 233472 }
};

export function getCudaSmSpec(arch = 'sm_86') {
  const key = String(arch || 'sm_86').toLowerCase().replace(/^compute_/, 'sm_');
  return CUDA_SM_SPECS[key] || CUDA_SM_SPECS.sm_86;
}

/**
 * Computes theoretical SM warp occupancy accounting for registers, static SMEM, and runtime
 * dynamic `extern __shared__` bytes (`> 48KB` flags `cudaFuncSetAttribute` opt-in requirement).
 */
export function computeCudaOccupancy({
  arch = 'sm_86',
  registers = 32,
  staticSmemBytes = 0,
  dynamicSmemBytes = 0,
  blockThreads = 256
} = {}) {
  const smSpec = getCudaSmSpec(arch);
  const warpsPerBlock = Math.max(1, Math.ceil((Number(blockThreads) || 256) / 32));
  const regsPerThreadAligned = Math.max(8, Math.ceil((Number(registers) || 8) / 8) * 8);
  const maxWarpsByRegs = Math.floor(smSpec.maxRegsPerSm / (regsPerThreadAligned * 32));
  const totalSmemBytes = Math.max(0, (Number(staticSmemBytes) || 0) + (Number(dynamicSmemBytes) || 0));
  const maxBlocksBySmem = totalSmemBytes > 0 ? Math.floor(smSpec.maxSmemBytes / totalSmemBytes) : Math.floor(smSpec.maxWarpsPerSm / warpsPerBlock);
  const maxWarpsBySmem = totalSmemBytes > 0 ? maxBlocksBySmem * warpsPerBlock : smSpec.maxWarpsPerSm;
  const activeWarps = Math.min(smSpec.maxWarpsPerSm, maxWarpsByRegs, maxWarpsBySmem);
  const occupancyPct = Math.min(100, Math.max(0, Math.round((activeWarps / smSpec.maxWarpsPerSm) * 100)));
  return {
    occupancyPct,
    activeWarps,
    maxWarpsByRegs,
    maxWarpsBySmem,
    totalSmemBytes,
    requiresOptInSmem: totalSmemBytes > 49152,
    smSpec
  };
}

/**
 * Computes dynamic hardware peak SIMD lanes from register bit-width and element byte-width:
 *   - ARM NEON fp32 (128b / 32b) -> 4
 *   - AVX2 fp64 (256b / 64b)     -> 4
 *   - AVX2 fp32 (256b / 32b)     -> 8
 *   - AVX-512 fp32 (512b / 32b)  -> 16
 */
export function computeIdealLanes(hardware = null, elemBytes = 4) {
  if (hardware && hardware.kind === 'gpu') return hardware.laneWidth || 32;
  const regBits = (hardware && hardware.regBits) || 256;
  const eb = Math.max(1, Number(elemBytes) || 4);
  return Math.max(1, Math.round(regBits / (eb * 8)));
}

export function isCudaFile(fileName = '') {
  return /\.(?:cu|cuh)$/i.test(String(fileName || ''));
}

export function detectTargetKind(srcText = '', fileName = '') {
  if (isCudaFile(fileName) || /\b(?:__global__|__device__)\b/.test(String(srcText || ''))) return 'gpu';
  return 'cpu';
}

export function computeMemUtil(strideElems, elemBytes, memGranuleBytes = 64) {
  const s = Math.max(1, Number(strideElems) || 1);
  const eb = Math.max(1, Number(elemBytes) || 4);
  const elemsPerLine = Math.max(1, memGranuleBytes / eb);
  const usedPerLine = s >= elemsPerLine ? 1 : (elemsPerLine / s);
  return Math.min(1, (usedPerLine * eb) / memGranuleBytes);
}
