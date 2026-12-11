# Changelog

All notable changes to `mouselens` are documented here.
Package versions (`package.json` & `packages/vscode/package.json`) follow Lockstep SemVer (`0.MINOR.PATCH` pre-1.0).
`IR_SCHEMA_VERSION` (`packages/core/ir.mjs`) is bumped independently only when the IR schema contract changes.

## [0.2.2] - 2026-12-11
- **Public Release Stabilization (Tutorial Visualization Scope)**:
  - Hardened `msvc.mjs` toolchain discovery with `INCLUDE`/`LIB` environment guard and direct Visual Studio path fallback (works even when COM/`vswhere.exe` is restricted).
  - Added root MIT `LICENSE` and updated `README.md` to clarify `mouselens` as a focused educational/tutorial micro-visualization tool alongside the companion `mousetrap` bottleneck analysis engine.

## [0.2.1] - 2026-12-11
- **VSIX Packaging (`scripts/package-vsix.mjs`)**: Added zero-dependency self-contained `.vsix` builder (`npm run package:vsix`) embedding `runtime/core` and `runtime/viz` + generated 128×128 PNG icon.
- **Portable Toolchain Auto-Discovery**:
  - `msvc.mjs`: Auto-discovers `cl.exe` via `PATH` or Windows `vswhere.exe` + `vcvars64.bat` (with locale-agnostic version parsing for non-English Windows banners).
  - `cuda.mjs`: Auto-discovers `nvcc` via `PATH` / `CUDA_PATH` / standard CUDA Toolkit dirs and passes `-ccbin` automatically on Windows.
- **VS Code Extension (`packages/vscode`)**: Dual-mode runtime loader (`packaged` vs `dev`), workspace settings (`mouselens.*`), `Ctrl+Alt+M` keybinding, editor title compile action, `OutputChannel` logging, and isolated VSIX unpack regression test (`npm test` 10/10 PASS).

## [0.2.0] - 2026-12-11
- **IR v0.3**: Unified CPU SIMD + CUDA GPU SM schema with deterministic `bottleneck` metrics (`primary`, `arithIntensity`, `memUtil`, `gatherScatterOps`, `depChain`, `stackSpills`, `occupancyPct`).
- **Core (`packages/core`)**:
  - 3D nested loop innermost drilling (`matmul_ijk` / `matmul_ikj` / `matmul_ikj_rowptr`) and `struct` AoS stride extraction (`step_aos`).
  - Mechanical MSVC bottleneck classifier catching fake-green AoS vectorization (`C5001 8×` with heavy `vinsertps`/`vperm` gather tax).
  - Real CUDA adapter (`packages/core/adapters/cuda.mjs`) using `nvcc -cubin -Xptxas -v` + `-ptx -lineinfo` for coalescing, warp divergence, 32-way shared bank conflicts, register pressure, and occupancy.
- **Viz (`packages/viz`)**:
  - Added GPU CUDA 128B sector / 32-bank / Warp32 animated view to `micro-scope.js` and `micro-svg.mjs`.
  - Added `actual vs baseline` headers and bottom 3-axis Hardware Peak Baseline Gauges (100% dashed reference line).
- **CLI & VS Code (`packages/cli`, `packages/vscode`)**:
  - Added `.cu` / `cuda-cpp` support, `[bottleneck]` inline badges/hover chips, and `ASM/PTX` drawer.
  - Added `examples/kernels_complex.cpp`, `examples/kernels_cuda.cu`, and 9-case CPU + CUDA regression suite.

## [0.1.0] - 2026-12-11
- Initial standalone `mouselens` repository (`core`, `viz`, `cli`, `vscode`).
- Mechanical PRE (AST) vs real MSVC POST (AVX2) multi-loop & 2D row/col inspection with Hover Animated SVG and live 30fps sidebar micro-scope.
