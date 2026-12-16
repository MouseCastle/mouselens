# mouselens

> **IDE Inline Compiler, Profiler & Optimization Lens** (VS Code / Cursor Extension + CLI) — inspect how C/C++, CUDA, and Python code maps to CPU SIMD lanes, cache lines, GPU warps, shared-memory banks, and runtime hotpaths right on your code lines.

`mouselens` brings **Compiler Explorer + Nsight/perf + Before/After Optimization Diff** directly into the editor without leaving your code. It contrasts what a loop **mechanically implies before compilation** (`PRE`, 0 ms) against what the compiler **actually emitted** (`POST`: MSVC, Clang, GCC, CUDA `nvcc`), overlays real runtime profiler data (`.mouselens/overlay.json`), and tracks **Before/After Baseline Deltas** (`⚡ Δ 1×→8× · regs 54→36 · spill 24B→0B` / `⚠ REGRESSION`).

## Key Capabilities (v0.4.0)
- **Real Repository & Header Support (`compile_commands.json` + `@response.rsp` + `.h/.hpp/.cuh` Host TU)**: Auto-discovers CMake/Ninja/Bear `compile_commands.json`, recursively expands `@response.rsp` files, borrows host `.cpp`/`.cu` TU contexts with shadow include dirs for unsaved `.h`/`.hpp`/`.cuh` headers, and dispatches asynchronously across **MSVC**, **Clang** (`-g1 -Rpass`), **GCC** (`-g1 -fopt-info-vec-all`), and single-pass **CUDA `nvcc -ptx` + `ptxas -v`** (with C++ name-mangled & TensorCore/FP16/SM75–90 support).
- **Pin Baseline (Manual & Git HEAD) + 3-Axis Ghost Markers**: Pin the current snapshot (`📌`) or compile directly from `git show HEAD:<file>` (`mouselens.pinBaselineFromGitHead`, persisted in `workspaceState`), inspect inline deltas (`⚡ Δ 1×→8× · regs 54→36 · spill 24B→0B` / `⚠ REGRESSION`), and see Before→After vertical ghost markers (`|`) on all 3 hardware baseline gauges.
- **Cursor-Focus Phase Lens (`activeLoopOnly`) & Deterministic Quick Fixes**: Defaults `mouselens.phaseBadgesMode` to `"activeLoopOnly"` so inner `shared`/`index`/`copy`/`sync`/`compute` badges expand only inside the cursor's active loop/kernel, with 1-click Quick Fixes (`Ctrl+.`) and cursor-synced ASM/PTX line highlighting.
- **Dynamic Hardware Peak Baselines**: Adapts SIMD peak lanes dynamically (`NEON 4/4`, `AVX2 fp64 4/4`, `AVX2 fp32 8/8`, `AVX-512 16/16`) and modern CUDA SM ceilings (`sm_75` through `sm_90` Hopper H100).
- **External Profiler Overlay, ±20 Drift Tracking & Python Runtime Hover SVG**: Watches `.mouselens/overlay.json` (imported via CLI or 1-click `mouselens.importReport` for `ncu`, `perf`, and all `mousetrap --json` modes), re-anchors drifted lines within `±20` lines, and renders a 3-axis Runtime Hover SVG on `.py` and overlay lines.

## Architecture

```text
mouselens/
├── packages/
│   ├── core/               # Pure Node ESM engine (zero VS Code deps)
│   │   ├── ir.mjs          # Hardware-Execution IR v0.3 (CPU SIMD + CUDA GPU SM)
│   │   ├── pre-ast.mjs     # Mechanical C/C++ (multi-loop, 3D nest, AoS) & CUDA parser + line phases
│   │   ├── compile-db.mjs  # compile_commands.json auto-discovery & flag inheritance
│   │   ├── delta.mjs       # Before/After Baseline Snapshot delta & regression detector
│   │   ├── fixes.mjs       # Deterministic mechanical fix-hint & Quick Fix generator
│   │   ├── overlay.mjs     # .mouselens/overlay.json Critical-Path, ±20 drift re-anchoring & Python loader
│   │   ├── importers.mjs   # Nsight Compute (ncu CSV), Linux perf, and mousetrap JSON importers
│   │   ├── proc.mjs        # Sync & AbortSignal-cancellable async process runner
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
# Run full test suite (40 tests: PRE AST, MSVC, Clang/GCC, CUDA nvcc, headers, contract guardrails, Kineto/Speedscope/Scalene/ncu/perf, VSIX)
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
code --install-extension dist/mouselens-vscode-0.4.3.vsix
```

- **Shortcuts & Commands**:
  - `Ctrl+Alt+M` (`Cmd+Alt+M`) or ⚡ title button: **Compile & Observe Current File**
  - 📌 / Git-compare title buttons: **Pin Current Snapshot as Baseline**, **Pin Baseline from Git HEAD** (`mouselens.pinBaselineFromGitHead`), and **Clear Pinned Baseline**
  - `Ctrl+.` on highlighted bottleneck lines: **mouselens Quick Fix** (FP32/FP16/BF16 shared padding, `__launch_bounds__`, `/fp:fast`)
  - Command Palette: **Import Profiler Report** (`mouselens.importReport`), **Cycle Phase Badges Mode** (`mouselens.togglePhaseBadges`), **Toggle CPU Compiler Profile**
- **Settings**: `mouselens.compiler` (`auto|msvc|clang|gcc`), `mouselens.compileCommandsPath`, `mouselens.defaultCpuProfile`, `mouselens.cudaArch`, `mouselens.msvcPath`, `mouselens.clangPath`, `mouselens.gccPath`, `mouselens.nvccPath`, `mouselens.autoCompileOnSave`, `mouselens.phaseBadgesMode` (`activeLoopOnly|all|warningsOnly|off`).

## Companion Ecosystem
- **mousepeek**: Code structure exploration (CLI/MCP)
- **mousepad**: Offline live technical documentation & visualization
- **mousetrap**: Cross-layer bottleneck diagnosis & optimization guardrail engine (CLI/MCP)
- **mouselens**: IDE inline compiler, profiler & Before/After optimization lens (VS Code / Cursor)

## License
MIT — see [LICENSE](./LICENSE).
