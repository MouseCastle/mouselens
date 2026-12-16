# mouselens

> **IDE Inline Compiler, Profiler & Optimization Lens** (VS Code / Cursor Extension + CLI) — inspect how C/C++, CUDA, and Python code maps to CPU SIMD lanes, cache lines, GPU warps, shared-memory banks, and runtime hotpaths right on your code lines.

`mouselens` brings **Compiler Explorer + Nsight/perf + Before/After Optimization Diff** directly into the editor without leaving your code. It contrasts what a loop **mechanically implies before compilation** (`PRE`, 0 ms) against what the compiler **actually emitted** (`POST`: MSVC, Clang, GCC, CUDA `nvcc`), overlays real runtime profiler data (`.mouselens/overlay.json`), and tracks **Before/After Baseline Deltas** (`⚡ Δ 1×→8× · regs 54→36 · spill 24B→0B` / `⚠ REGRESSION`).

## Key Capabilities (v0.3.0)
- **Real Repository Support (`compile_commands.json` + Multi-Compiler)**: Auto-discovers CMake/Ninja/Bear `compile_commands.json` to inherit `-I`, `-isystem`, `-D`, `-std=`, and `--cuda-gpu-arch=`, and dispatches across **MSVC** (Windows AVX2), **Clang** (`-Rpass=loop-vectorize`, Linux/macOS/Windows), **GCC** (`-fopt-info-vec-all`), and **CUDA `nvcc/ptxas`**.
- **Pin Baseline & Inline Delta (`📌 Pin Baseline`)**: Pin the current compiled snapshot before refactoring or applying an AI agent patch, then inspect inline Before/After deltas and automatic regression alerts (`⚠ REGRESSION`) on recompile.
- **Line-Level Role Phases & Deterministic Quick Fixes**: Highlights `shared`, `index`, `copy`, `sync`, `branch`, `compute`, `load`, and `reduce` lines inside kernels/loops, and offers 1-click VS Code Quick Fixes (`Ctrl+.`) for compiler/AST-proven fixes (e.g., `[32][32] → [32][33]` shared padding, `__launch_bounds__`, `/fp:fast` toggle).
- **Cursor-Synced ASM/PTX Line Highlighting**: Preserves MSVC `/FAs` and CUDA `-lineinfo` `.loc` source mappings so moving the cursor highlights and scrolls to the exact emitted instructions in the sidebar Micro-Scope.
- **External Profiler Overlay & Python Support (`.mouselens/overlay.json`)**: Watches `.mouselens/overlay.json` (imported via `mouselens import --ncu | --perf | --mousetrap`) for Critical-Path gating (`🔥 CRIT` vs `⚪ OFF-CRIT · skip opt`) across C/C++, CUDA, and Python (`.py`).
- **POST-Line Source-of-Truth Fallback**: Even when static `pre-ast` misses modern C++ syntax (trailing returns, lambdas, macros), compiler remarks still synthesize line-anchored POST badges.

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
│   │   ├── overlay.mjs     # .mouselens/overlay.json Critical-Path & Python loader
│   │   ├── importers.mjs   # Nsight Compute (ncu CSV), Linux perf, and mousetrap JSON importers
│   │   └── adapters/
│   │       ├── msvc.mjs    # Real MSVC cl.exe (/O2 /arch:AVX2 /Qvec-report:2 /FAs) + line-mapped ASM
│   │       ├── clang.mjs   # Clang (-Rpass=loop-vectorize) adapter (x86 AVX2/512 & ARM NEON)
│   │       ├── gcc.mjs     # GCC (-fopt-info-vec-all) adapter
│   │       └── cuda.mjs    # Real CUDA nvcc (-cubin -Xptxas -v + -ptx -lineinfo) + .loc PTX map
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
# Run full test suite (18 tests: PRE AST, MSVC, CUDA nvcc, compile_commands, Clang/GCC, delta, overlay, VSIX)
npm test

# Inspect CPU or CUDA kernels from the CLI
npm run analyze
npm run analyze:complex
npm run analyze:cuda

# Import real profiler outputs into .mouselens/overlay.json for VS Code Critical-Path gating
node packages/cli/mouselens.mjs import --ncu report.csv --source examples/kernels_cuda.cu
node packages/cli/mouselens.mjs import --perf perf_srcline.txt
node packages/cli/mouselens.mjs import --mousetrap report.json

# Launch standalone browser micro-scope with live compilation (http://127.0.0.1:4173)
npm run serve
npm run serve:cuda
```

### Installing as a Standalone VS Code Extension (`.vsix`)
```bash
# Build self-contained .vsix (embeds runtime/core & runtime/viz, zero dependencies)
npm run package:vsix

# Install into your local VS Code
code --install-extension dist/mouselens-vscode-0.3.0.vsix
```

- **Shortcuts & Commands**:
  - `Ctrl+Alt+M` (`Cmd+Alt+M`) or ⚡ title button: **Compile & Observe Current File**
  - 📌 title button: **Pin Current Snapshot as Baseline** (and **Clear Pinned Baseline**)
  - `Ctrl+.` on highlighted bottleneck lines: **mouselens Quick Fix** (shared padding, `__launch_bounds__`, `/fp:fast`)
  - Command Palette: **Toggle Line-Level Phase Badges** / **Toggle CPU Compiler Profile**
- **Settings**: `mouselens.compiler` (`auto|msvc|clang|gcc`), `mouselens.compileCommandsPath`, `mouselens.defaultCpuProfile`, `mouselens.cudaArch`, `mouselens.msvcPath`, `mouselens.clangPath`, `mouselens.gccPath`, `mouselens.nvccPath`, `mouselens.autoCompileOnSave`, `mouselens.showPhaseBadges`.

## Companion Ecosystem
- **mousepeek**: Code structure exploration (CLI/MCP)
- **mousepad**: Offline live technical documentation & visualization
- **mousetrap**: Cross-layer bottleneck diagnosis & optimization guardrail engine (CLI/MCP)
- **mouselens**: IDE inline compiler, profiler & Before/After optimization lens (VS Code / Cursor)

## License
MIT — see [LICENSE](./LICENSE).
