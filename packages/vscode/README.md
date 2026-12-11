# mouselens for VS Code

Mechanical **PRE (AST)** vs. **POST (MSVC AVX2 / CUDA `nvcc`)** hardware execution inspector right inside your editor.

## Features
- **0 ms PRE inline badges**: Shows literal loop shape, stride, 2D/3D layout, AoS struct stride, and CUDA shared-memory bank geometry as you edit.
- **Hover Animated SVG**: Hover any C/C++ loop or CUDA `__global__` kernel to see an animated cache-line / warp scope with **3-axis Hardware Peak Baseline Gauges** (`Cache · SIMD · Clean/Roof` or `Mem/Bank · Warp · Roof`).
- **Live 30 fps Micro-Scope Sidebar**: Cursor-synced Canvas inspector with `/fp:precise <-> /fp:fast`, `alias`, and `ASM/PTX` toggles.
- **Zero-config Windows toolchain discovery**: Automatically locates MSVC (`cl.exe` via PATH or `vswhere.exe` + `vcvars64.bat`) and CUDA (`nvcc.exe` via PATH or `CUDA_PATH`).

## Shortcuts & Commands
- `Ctrl+Alt+M` (`Cmd+Alt+M` on macOS) or ⚡ icon in editor title bar: **mouselens: Compile & Observe Current File**
- Command Palette: **mouselens: Toggle CPU Compiler Profile (/fp:precise <-> /fp:fast)**

## Settings
- `mouselens.defaultCpuProfile`: `precise` | `fast`
- `mouselens.cudaArch`: target SM architecture (default `sm_86`)
- `mouselens.msvcPath`: optional explicit path to `cl.exe`
- `mouselens.nvccPath`: optional explicit path to `nvcc.exe`
- `mouselens.autoCompileOnSave`: re-compile automatically on save (`false` by default)
