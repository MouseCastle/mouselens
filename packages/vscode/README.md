# MouseLens - CPU & GPU Performance Insights

**See how your code maps to hardware.**

Visualize SIMD vectorization, compiler optimizations, cache access, CUDA warps, shared-memory access, and runtime profiling for **C/C++**, **CUDA**, and **Python** directly inside VS Code / Cursor.

## Features
- **0 ms PRE Inline Badges & Line-Level Phases**: Shows loop shape, stride, 2D/3D layout, AoS struct stride, CUDA shared-memory bank geometry, and subtle line-level role badges (`shared`, `index`, `copy`, `sync`, `branch`, `compute`, `load`, `reduce`).
- **Real Repository Compilation (`compile_commands.json` + Multi-Compiler)**: Auto-discovers `compile_commands.json` and supports **MSVC**, **Clang**, **GCC**, and **CUDA `nvcc/ptxas`**.
- **Pin Baseline (Manual & Git HEAD) + Ghost Markers**: Pin a snapshot (`📌`) or compare directly against `Git HEAD` (`mouselens.pinBaselineFromGitHead`), with inline deltas and Before→After vertical ghost markers (`|`) on all 3 baseline gauges.
- **Compute-First Lens, Calm Retention Copies & Scoped `memcpy`/SIMD Estimates**: Mechanically distinguishes `compute`, `data-copy` (`ℹ [copy/stage]`), and `observability-guarded` debug/logging sinks (`⚪ [sink:guarded]`), recognizes unconditional compiler `memcpy`/`memset` lowering as `✓ libc memcpy · [mem-bw]`, applies `fast-path-only` scoped cache estimates to parametric-stride conditional `memcpy` and versioned SIMD loops, and prioritizes compute kernels in large files.
- **Zero-Touch Runtime Stride, Loop-Versioning Guard & 0ms What-If**: Classifies definite transpose striding, parametric runtime strides, indirect gathers, `float4` pitch alignment, dual-loop compiler versioning (`[guarded: N≥32 · alias]`), data-dependent branches, and global atomics, with instant **What-If Stride** & **Dyn SMEM (`0KB`/`32KB`/`64KB`/`96KB`)** pills in Micro-Scope and automatic promotion from `ncu`, `perf`, and Kineto launch-geometry overlays.
- **Production C++/CUDA & Template Matrix**: Supports arbitrary C++ return types/export macros (`at::Tensor`, `ggml_tensor*`, `TORCH_API`), `__global__` & `__device__` `.cuh` helpers, worst-first template specialization tables in Hover, `fp64-trap` / `scalarized-load` / `spillLines`, and `<100ms` prebuilt CMake artifact fast-path + `.mouselens/cache`.
- **Smart Large-File Density & Cursor-Focus Lens**: `mouselens.lensDensity` (`"smart"` default) keeps 3,000+ line files clean (`<= 14` priority badges + status bar count), while `mouselens.phaseBadgesMode` (`"activeLoopOnly"` default) expands line-level role badges only inside the active loop/kernel.
- **1-Click Profiler Import & Python Runtime Hover SVG**: Run **mouselens: Import Profiler Report** (`ncu.csv`, `perf.txt`, PyTorch Kineto, `py-spy` Speedscope, Scalene 1.x/2.x, or `mousetrap.json`) to populate `.mouselens/overlay.json` with `±20`-line drift re-anchoring and Runtime Hover SVGs on `.py` files.
- **Hover Animated SVG + Deterministic Quick Fixes**: Hover any loop/kernel for a 3-axis hardware baseline SVG + 1-line `Fix:` prescription, and press `Ctrl+.` for 1-click fixes (`tile[32][32] → [32][33]`, `__launch_bounds__`, `/fp:fast`).
- **Live 30 fps Micro-Scope Sidebar & Cursor-Synced ASM/PTX**: Moving your cursor highlights and scrolls directly to the corresponding MSVC ASM or CUDA PTX (`.loc`) instructions.
- **External Profiler Overlay (`.mouselens/overlay.json`)**: Watches `.mouselens/overlay.json` (imported from `ncu`, `perf`, or `mousetrap`) for Critical-Path gating (`🔥 CRIT` vs `⚪ OFF-CRIT`) across C/C++, CUDA, and Python (`.py`).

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
- Static `PRE`/`POST` analysis does not infer runtime branch frequencies, dynamic trip counts, or actual runtime stride distributions; parametric-stride and conditional fast-path loops report scoped estimates until promoted by an imported profiler overlay (`.mouselens/overlay.json`).
- Intended as a lightweight inline compiler/profiler lens rather than a full assembly CFG interpreter or standalone profiler replacement.
