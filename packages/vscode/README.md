# mouselens for VS Code

Inline compiler, profiler, and Before/After optimization lens for **C/C++**, **CUDA**, and **Python** right inside VS Code / Cursor.

## Features
- **0 ms PRE Inline Badges & Line-Level Phases**: Shows loop shape, stride, 2D/3D layout, AoS struct stride, CUDA shared-memory bank geometry, and subtle line-level role badges (`shared`, `index`, `copy`, `sync`, `branch`, `compute`, `load`, `reduce`).
- **Real Repository Compilation (`compile_commands.json` + Multi-Compiler)**: Auto-discovers `compile_commands.json` and supports **MSVC**, **Clang**, **GCC**, and **CUDA `nvcc/ptxas`**.
- **Pin Baseline (Manual & Git HEAD) + Ghost Markers**: Pin a snapshot (`📌`) or compare directly against `Git HEAD` (`mouselens.pinBaselineFromGitHead`), with inline deltas and Before→After vertical ghost markers (`|`) on all 3 baseline gauges.
- **Cursor-Focus Phase Lens**: `mouselens.phaseBadgesMode` defaults to `"activeLoopOnly"` (expands `shared`/`copy`/`sync`/`compute` line badges only inside the active loop/kernel under the cursor).
- **1-Click Profiler Import & Python Runtime Hover SVG**: Run **mouselens: Import Profiler Report** (`ncu.csv`, `perf.txt`, `mousetrap.json`) to populate `.mouselens/overlay.json` with `±20`-line drift re-anchoring and Runtime Hover SVGs on `.py` files.
- **Hover Animated SVG + Deterministic Quick Fixes**: Hover any loop/kernel for a 3-axis hardware baseline SVG + 1-line `Fix:` prescription, and press `Ctrl+.` for 1-click fixes (`tile[32][32] → [32][33]`, `__launch_bounds__`, `/fp:fast`).
- **Live 30 fps Micro-Scope Sidebar & Cursor-Synced ASM/PTX**: Moving your cursor highlights and scrolls directly to the corresponding MSVC ASM or CUDA PTX (`.loc`) instructions.
- **External Profiler Overlay (`.mouselens/overlay.json`)**: Watches `.mouselens/overlay.json` (imported from `ncu`, `perf`, or `mousetrap`) for Critical-Path gating (`🔥 CRIT` vs `⚪ OFF-CRIT`) across C/C++, CUDA, and Python (`.py`).

## Shortcuts & Commands
- `Ctrl+Alt+M` (`Cmd+Alt+M` on macOS) or ⚡ icon in editor title bar: **mouselens: Compile & Observe Current File**
- 📌 icon in editor title bar: **mouselens: Pin Current Snapshot as Baseline**
- Command Palette: **mouselens: Clear Pinned Baseline**, **mouselens: Toggle Line-Level Phase Badges**, **mouselens: Toggle CPU Compiler Profile**

## Settings
- `mouselens.compiler`: `auto` | `msvc` | `clang` | `gcc`
- `mouselens.compileCommandsPath`: optional explicit path to `compile_commands.json`
- `mouselens.defaultCpuProfile`: `precise` | `fast`
- `mouselens.cudaArch`: target SM architecture (default `sm_86`)
- `mouselens.msvcPath` / `mouselens.clangPath` / `mouselens.gccPath` / `mouselens.nvccPath`: optional explicit compiler paths
- `mouselens.autoCompileOnSave`: re-compile automatically on save (`false` by default)
- `mouselens.phaseBadgesMode`: `activeLoopOnly` (default) | `all` | `warningsOnly` | `off`
