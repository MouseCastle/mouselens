# MouseLens - CPU & GPU Performance Insights

**See how your code maps to hardware.**

Visualize SIMD vectorization, compiler optimizations, cache access, CUDA warps, shared-memory access, and runtime profiling for **C/C++**, **CUDA**, and **Python** directly inside VS Code / Cursor.

## Features

- **Source-Level `PRE` Inline Badges & Line Roles**: Shows loop shape, stride, 2D/3D layout, AoS struct stride, CUDA shared-memory bank geometry, and line-level role badges (`shared`, `index`, `copy`, `sync`, `branch`, `compute`, `load`, `reduce`) without executing your program.
- **Compiler `POST` Inspection (`compile_commands.json` + Multi-Compiler)**: Auto-discovers `compile_commands.json` and inspects **MSVC**, **Clang**, **GCC**, **CUDA `nvcc/ptxas`**, or fresh prebuilt `.o`/`.cu.o` artifacts (`<100ms` via `objdump`/`cuobjdump`) with `.mouselens/cache`.
- **Compute-First Signal & Scoped `memcpy`/SIMD Estimates**: Separates `compute` loops from `data-copy` (`ℹ [copy/stage]`) and `observability-guarded` sinks (`⚪ [sink:guarded]`), recognizes unconditional `memcpy`/`memset` lowering as `✓ libc memcpy · [mem-bw]`, and scopes parametric-stride conditional `memcpy` and versioned SIMD cache estimates strictly to `fast-path-only`.
- **Runtime Stride, Loop Versioning & Interactive What-If**: Classifies definite transpose striding, parametric strides, indirect gathers, `float4` pitch alignment, dual-loop compiler versioning (`[guarded: N≥32 · alias]`), data-dependent branches, and global atomics, with instant client-side **What-If Stride** and **Dyn SMEM (`0KB`/`32KB`/`64KB`/`96KB`)** toggles in Micro-Scope.
- **Production C++/CUDA & Template Matrix**: Supports arbitrary C++ return types/export macros, `__global__` and `__device__` `.cuh` helpers, worst-first template specialization tables in Hover, and `fp64-trap` / `scalarized-load` / `spillLines` reporting.
- **Pin Baseline (Manual & Git HEAD) + Ghost Markers**: Pin a snapshot (`📌`) or compare against `Git HEAD` (`mouselens.pinBaselineFromGitHead`), showing inline deltas and Before→After vertical ghost markers (`|`) on all three baseline gauges.
- **1-Click Profiler Overlays & Python Runtime Hover SVG**: Import `ncu.csv`, `perf.txt`, PyTorch Kineto, `py-spy` Speedscope, Scalene 1.x/2.x, or `mousetrap.json` into `.mouselens/overlay.json` (with `±20`-line drift re-anchoring and Critical-Path gating `🔥 CRIT` / `⚪ OFF-CRIT`) to promote static estimates to measured hardware evidence.
- **Hover Animated SVG, Quick Fixes & Live Micro-Scope**: Hover any loop/kernel for a 3-axis hardware baseline SVG + `Fix:` prescription, apply 1-click fixes with `Ctrl+.` (`tile[32][32] → [32][33]`, `__launch_bounds__`, `/fp:fast`), and sync cursor position with emitted ASM/PTX in the 30 fps Micro-Scope sidebar.
- **Smart Large-File Density**: `mouselens.lensDensity` (`"smart"` default) keeps large files uncluttered, while `mouselens.phaseBadgesMode` (`"activeLoopOnly"` default) expands line-level role badges only inside the active loop.

## Shortcuts & Commands

- `Ctrl+Alt+M` (`Cmd+Alt+M` on macOS) or ⚡ icon in editor title bar: **mouselens: Compile & Observe Current File**
- 📌 / Git-compare icons in editor title bar: **mouselens: Pin Current Snapshot as Baseline**, **mouselens: Pin Baseline from Git HEAD**, and **mouselens: Clear Pinned Baseline**
- `Ctrl+.` on highlighted bottleneck lines: **mouselens Quick Fix** (shared-memory padding, `__launch_bounds__`, `/fp:fast`)
- Command Palette: **mouselens: Import Profiler Report**, **mouselens: Toggle Line-Level Phase Badges**, **mouselens: Toggle CPU Compiler Profile**

## Settings

- `mouselens.compiler`: `auto` | `msvc` | `clang` | `gcc`
- `mouselens.compileCommandsPath`: optional explicit path to `compile_commands.json`
- `mouselens.defaultCpuProfile`: `precise` | `fast`
- `mouselens.cudaArch`: target SM architecture (default `sm_86`)
- `mouselens.msvcPath` / `mouselens.clangPath` / `mouselens.gccPath` / `mouselens.nvccPath`: optional explicit compiler paths
- `mouselens.autoCompileOnSave`: re-compile automatically on save (`false` by default)
- `mouselens.phaseBadgesMode`: `activeLoopOnly` (default) | `all` | `warningsOnly` | `off`
- `mouselens.lensDensity`: `smart` (default) | `all` | `cursorFunctionOnly`

## Scope & Limitations

- Static `PRE`/`POST` analysis does not infer runtime branch frequencies, dynamic trip counts, or actual runtime stride distributions; emitted SIMD width is not measured speedup, and estimated cache-line utilization is not measured cache hit rate. Parametric-stride and conditional fast-path loops report scoped estimates until promoted by an imported profiler overlay (`.mouselens/overlay.json`).
- Intended as a lightweight inline compiler/profiler lens rather than a full assembly CFG interpreter or standalone profiler replacement.
