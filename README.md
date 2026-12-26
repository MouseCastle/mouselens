# mouselens

> **IDE Inline Compiler, Profiler & Optimization Lens** (VS Code / Cursor Extension + CLI) — inspect how C/C++, CUDA, and Python code maps to CPU SIMD lanes, cache lines, GPU warps, shared-memory banks, and runtime hotpaths right on your code lines.

`mouselens` brings **Compiler Explorer + Nsight/perf + Before/After Optimization Diff** directly into the editor without leaving your code. It contrasts what a loop **mechanically implies before compilation** (`PRE`, 0 ms) against what the compiler **actually emitted** (`POST`: MSVC, Clang, GCC, CUDA `nvcc`), overlays real runtime profiler data (`.mouselens/overlay.json`), and tracks **Before/After Baseline Deltas** (`⚡ Δ 1×→8× · regs 54→36 · spill 24B→0B` / `⚠ REGRESSION`).

<p align="center">
  <img src="./assets/mouselens-demo.gif" alt="mouselens VS Code inline SIMD, CUDA bank-conflict Quick Fix, 0ms What-If toggles, and standalone Python Kineto lens walkthrough" width="100%">
</p>

> Live walkthrough across C++17, CUDA FP16, and Python — inspecting prebuilt CMake `.o` / `cuobjdump` artifacts in `<50ms`, interchanging a 2D col-strided loop to unit-stride AVX2 (`1× → 8×`, `13% → 100%` cache, `✓ contract-safe` with `Git HEAD` ghost markers) while honoring `// mouselens: intentional` contracts (`ℹ`), padding a 2D CUDA shared tile (`[32][32] → [32][33]`) in 1 click, toggling `0ms` runtime-stride (`s=8`) & `64KB` dynamic-SMEM occupancy What-Ifs (`100% → 17%`), and surfacing PyTorch Kineto hidden `.contiguous()` copies & `.item()` stream syncs.

## Key Capabilities (v0.8.4)
- **Compute-First Signal, Calm Retention-Copy Mode & Compiler `memcpy` Idioms**: Mechanically separates `compute` loops from pure `data-copy` frame-archiving loops (`isPureCopy`, 0 FLOPs → calm `ℹ [copy/stage]` with zero layout-breaking warnings unless proven `>= 15%` hot) and `observability-guarded` debug/logging sinks (`#ifndef NDEBUG`, `id % 60 == 0` → hidden outside cursor, `+250` compute-first `smart` density ranking). Recognizes unconditional compiler-lowered `call memcpy`/`memset` / `rep movs*` as `✓ libc memcpy · [mem-bw]` instead of false `⚠ 1× · NOVEC`, while applying unified `fast-path-only` scoped cache estimates (`strideElems: null`, `cacheUtil: null`, `fastPathCacheUtil: 1.0`, `versionedLoop.guardCondition`) to parametric-stride loops lowered as either conditional `memcpy` (`IDIOMS:memcpy (conditional)`) or versioned SIMD (`VEC` + scalar strided fallback) across GCC and Clang.
- **Zero-Touch Runtime Stride, Loop-Versioning Guard & 0ms What-If Simulators**: Linear affine subscript analyzer (`affine-stride.mjs`, `<0.3ms`) + PTX `%tid.x × %param` provenance distinguishes `coalesced`, `definite-strided`, `parametric-stride`, `indirect-gather`, and `float4` pitch alignment. DWARF basic-block analysis catches dual-loop compiler versioning ("fake vectorization" `[guarded: N≥32 · alias]` + `Hint [runtime-fallback]`). Micro-Scope provides instant client-side **What-If Stride (`s=1` / `s=8` / `Scatter`)** and **Dyn SMEM (`0KB` / `32KB` / `64KB` / `96KB`)** occupancy toggles with zero recompilation.
- **Production C++/CUDA Readiness (`pre-ast.mjs` + Template Matrix + `.cuh` `__device__` Projection)**: Brace-balanced `#ifdef`-safe scanner (`~27ms` on 12k LoC) handles arbitrary return types (`at::Tensor`, `ggml_tensor*`, `absl::StatusOr<...>`), constructors, `operator()`, export macros, `while` loops, `__global__` & `__device__` CUDA functions, `extern __shared__` & padded symbolic tiles, data-dependent divergence (excluding tail guards), and global atomics (`Hint [atomic-contention]`). Multi-template CUDA instantiations are ranked worst-first (`Specs:` table in Hover), while multi-caller `.cuh` `__device__` PTX `.loc` projection flags `fp64-trap`, `scalarized-load`, and exact `spillLines`.
- **Prebuilt CMake Artifact Fast-Path (`<100ms`) & Disk Cache**: Auto-discovers CMake/Ninja/Bear `compile_commands.json` (plus `@response.rsp` & `.h/.hpp/.cuh` host TU borrowing), inspects fresh prebuilt `.cu.o`/`.o` artifacts via `cuobjdump`/`objdump -d -l` (x86 & ARM64) in `<100ms`, and caches compiled IR in `.mouselens/cache` (`sha256` 32-entry LRU with local `#include` invalidation) alongside async **MSVC**, **Clang**, **GCC**, and single-pass **CUDA `nvcc -ptx` + `ptxas -v`**.
- **Semantic & Data-Contract Guardrails + Pin Baseline (Manual & Git HEAD)**: Classifies recommendations by safety (`Fix [local-safe]`, `Blocked [unsafe]`, `Tradeoff [data|fp|alias-contract]`, `Fix [align-contract]`, `Hint [runtime-dispatch|runtime-fallback|atomic-contention]`), supports `// mouselens: intentional` pragmas, tracks Before/After deltas & contract drift (`⚠ verify-contract` / `✓ contract-safe`), and renders vertical ghost markers (`|`) on all 3 hardware baseline gauges.
- **Standalone Hardware-Truth Profiler Overlays & Python Runtime Hover SVG**: Directly imports **Nsight Compute (`ncu --csv`, `--page source` excessive sectors, active threads/warp divergence, atomics & dynamic SMEM)**, **Linux `perf` (`LLC-load-misses`)**, **PyTorch Kineto (launch `grid`/`block`/`shared memory` tiny-grid & smem cliff, compute non-contiguous `Input Strides` vs calm `[retention copy]` `.clone()`)**, **`py-spy` Speedscope**, **Scalene 1.x/2.x**, and **`mousetrap --json`**, automatically promoting `?` lenses to measured hardware utilization.

## Architecture

```text
mouselens/
├── packages/
│   ├── core/               # Pure Node ESM engine (zero VS Code deps)
│   │   ├── ir.mjs          # Hardware-Execution IR v0.3 (CPU SIMD + CUDA GPU SM)
│   │   ├── affine-stride.mjs # Sub-ms linear affine subscript & runtime alignment geometry classifier
│   │   ├── pre-ast.mjs     # Mechanical C/C++ (#ifdef-safe, O(N), ctor/operator()) & CUDA parser + line phases
│   │   ├── compile-db.mjs  # compile_commands.json auto-discovery, @rsp & outputObjectPath extraction
│   │   ├── artifact-fastpath.mjs # Prebuilt CMake .cu.o/.o fast-path (`cuobjdump` / `objdump -d -l`)
│   │   ├── scope-filter.mjs # Smart large-file badge density gating (`smart` / `cursorFunctionOnly` / `all`)
│   │   ├── delta.mjs       # Before/After Baseline Snapshot delta, regression & contract-drift detector
│   │   ├── fixes.mjs       # Contract-aware deterministic fix-hint & Quick Fix generator
│   │   ├── overlay.mjs     # .mouselens/overlay.json Critical-Path, ±20 drift re-anchoring & Python loader
│   │   ├── importers.mjs   # Multi-version ncu CSV, perf, Kineto, Speedscope, Scalene & mousetrap importers
│   │   ├── proc.mjs        # Locale-pinned sync & AbortSignal-cancellable async process runner
│   │   └── adapters/
│   │       ├── dwarf-asm.mjs # DWARF v4/v5 .file/.loc target filter & per-loop x86/NEON ASM analyzer
│   │       ├── msvc.mjs    # Real MSVC cl.exe (/O2 /arch:AVX2 /Qvec-report:2 /FAs) + line-mapped ASM
│   │       ├── clang.mjs   # Clang (-O2 -g1 -Rpass=loop-vectorize) adapter (x86 AVX2/512 & ARM NEON)
│   │       ├── gcc.mjs     # GCC (-O3 -g1 -fopt-info-vec-all) adapter
│   │       └── cuda.mjs    # Single-pass CUDA nvcc (-ptx -lineinfo) + ptxas -v + .loc/mangling matcher
│   ├── viz/
│   │   ├── micro-scope.js  # Shared 30fps Canvas renderer (CPU 1D/AoS/2D + GPU Warp/Bank + 3-axis baseline)
│   │   └── micro-svg.mjs   # Zero-JS SMIL Animated SVG generator for VS Code Hover
│   ├── cli/
│   │   └── mouselens.mjs   # `analyze`, `serve`, and `import` CLI (.cpp, .cu, ncu/perf/mousetrap)
│   └── vscode/             # VS Code Extension (Inline Badges + Hover SVG + Quick Fix + Side Webview)
├── examples/
│   ├── kernels.cpp         # Base single-loop, multi-loop FMA+ReLU, and 2D row/col kernels
│   ├── kernels_complex.cpp # 3D MatMul (ijk/ikj/rowptr), AoS vs SoA gather trap, 1D stencil
│   └── kernels_cuda.cu     # Coalesced, strided, warp divergence, 32-way bank conflict vs padded, FMA peak
└── test/mouselens.test.mjs # End-to-end CPU + CUDA + compile_db + delta + importer suite (`npm test`)
```

## Quick Start

```bash
# Run full test suite (67 tests: PRE AST, loopRole/memcpy idioms, conditional memcpy & versioned SIMD scoping, affine runtime-stride, loop-versioning, Dyn-SMEM What-If, divergence/atomics, PTX provenance, MSVC, Clang/GCC, CUDA nvcc, template matrix, .cuh __device__, fast-path/cache, llama.cpp hardening, density gating, contract guardrails, profilers, VSIX)
npm test

# Inspect CPU or CUDA kernels from the CLI
npm run analyze
npm run analyze:complex
npm run analyze:cuda

# Import any standard profiler report (auto-detects ncu CSV, perf, PyTorch Kineto, py-spy Speedscope, Scalene 1.x/2.x, or mousetrap JSON)
node packages/cli/mouselens.mjs import --report trace.json
node packages/cli/mouselens.mjs import --ncu report.csv --source examples/kernels_cuda.cu
node packages/cli/mouselens.mjs import --perf perf_srcline.txt

# Launch standalone browser micro-scope with live compilation (http://127.0.0.1:4173)
npm run serve
npm run serve:cuda
```

### Installing as a Standalone VS Code Extension (`.vsix`)
```bash
# Build self-contained .vsix (embeds runtime/core & runtime/viz, zero dependencies)
npm run package:vsix

# Install into your local VS Code
code --install-extension dist/mouselens-vscode-0.8.4.vsix
```

- **Shortcuts & Commands**:
  - `Ctrl+Alt+M` (`Cmd+Alt+M`) or ⚡ title button: **Compile & Observe Current File**
  - 📌 / Git-compare title buttons: **Pin Current Snapshot as Baseline**, **Pin Baseline from Git HEAD** (`mouselens.pinBaselineFromGitHead`), and **Clear Pinned Baseline**
  - `Ctrl+.` on highlighted bottleneck lines: **mouselens Quick Fix** (FP32/FP16/BF16 shared padding, `__launch_bounds__`, `/fp:fast`)
  - Command Palette: **Import Profiler Report** (`mouselens.importReport`), **Cycle Phase Badges Mode** (`mouselens.togglePhaseBadges`), **Toggle CPU Compiler Profile**
- **Settings**: `mouselens.compiler` (`auto|msvc|clang|gcc`), `mouselens.compileCommandsPath`, `mouselens.defaultCpuProfile`, `mouselens.cudaArch`, `mouselens.msvcPath`, `mouselens.clangPath`, `mouselens.gccPath`, `mouselens.nvccPath`, `mouselens.autoCompileOnSave`, `mouselens.phaseBadgesMode` (`activeLoopOnly|all|warningsOnly|off`), `mouselens.lensDensity` (`smart|all|cursorFunctionOnly`).

## Scope & Intentional Limitations
- **Static `PRE`/`POST` vs. runtime hardware truth**: Static compilation reveals emitted instructions, vector widths, register spills, and compiler loop-versioning guards, but cannot infer runtime branch frequencies, dynamic trip counts, or actual runtime stride distributions. Loops with unknown runtime strides or conditional fast-paths report scoped estimates (`strideElems: null`, `cacheUtil: null`, `fastPathCacheUtil` with explicit guard condition) until promoted by an imported hardware profiler overlay (`.mouselens/overlay.json`).
- **Lightweight lens, not a full CFG emulator or profiler replacement**: `mouselens` intentionally avoids full assembly CFG reconstruction, general-purpose instruction interpretation, and duplicating dedicated hardware profilers (`ncu`, `perf`, Kineto) or `mousetrap` diagnosis workflows.
- **Platform & toolchain test coverage**: GCC and Clang compilation paths are verified on Linux; live MSVC (`cl.exe`) and CUDA (`nvcc`/`ptxas`) compilation tests execute automatically when those toolchains are installed and are skipped otherwise.

## Companion Ecosystem
- [**mousepeek**](https://github.com/MouseCastle/mousepeek): Bounded 3-step code navigation, AST search & symbol-diff verification (CLI/MCP)
- [**mousepad**](https://github.com/MouseCastle/mousepad): General-purpose knowledge authoring, incremental learning books & offline SVG/Canvas/HTML visualization
- [**mousetrap**](https://github.com/MouseCastle/mousetrap): Cross-layer mechanical bottleneck diagnosis & optimization guardrail engine (CLI/MCP)
- [**mouselens**](https://github.com/MouseCastle/mouselens): IDE inline compiler, profiler & Before/After optimization lens (VS Code / Cursor + CLI)

## License
MIT — see [LICENSE](./LICENSE).
