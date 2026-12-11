# mouselens

> **Educational & tutorial micro-visualization tool** for seeing how C/C++ and CUDA loops map to CPU SIMD lanes, cache lines, AoS/SoA strides, and GPU warps/shared-memory banks — before and after compilation.

`mouselens` is intentionally scoped as a **visual learning & teaching lens** (standalone browser micro-scope + VS Code hover/sidebar extension). It contrasts what a loop **mechanically implies before compilation** (`PRE`) against what the compiler **actually emitted** (`POST`: MSVC AVX2 or CUDA `nvcc`), calibrated against 100% hardware-peak baseline gauges with zero subjective prose.

> **Looking for production bottleneck analysis?** For cross-platform (Windows/Linux/macOS) multi-thread pipeline profiling, Roofline bandwidth diagnosis, and AI coding agent MCP integration, see the companion analysis engine **MouseTrap**.

## Architecture

```text
mouselens/
├── packages/
│   ├── core/               # Pure Node ESM engine (zero VS Code deps)
│   │   ├── ir.mjs          # Hardware-Execution IR v0.3 (CPU SIMD + CUDA GPU SM)
│   │   ├── pre-ast.mjs     # Mechanical C/C++ (multi-loop, 3D nest, AoS) & CUDA parser
│   │   └── adapters/
│   │       ├── msvc.mjs    # Real MSVC cl.exe (/O2 /arch:AVX2 /Qvec-report:2 /FAs) + bottleneck
│   │       └── cuda.mjs    # Real CUDA nvcc (-cubin -Xptxas -v + -ptx -lineinfo) + bottleneck
│   ├── viz/
│   │   ├── micro-scope.js  # Shared 30fps Canvas renderer (CPU 1D/AoS/2D + GPU Warp/Bank + 3-axis baseline)
│   │   └── micro-svg.mjs   # Zero-JS SMIL Animated SVG generator for VS Code Hover
│   ├── cli/
│   │   └── mouselens.mjs   # `analyze` CLI & `serve` local live-compile server (.cpp & .cu)
│   └── vscode/             # VS Code Extension (Inline Badges + Hover SVG + Side Webview)
├── examples/
│   ├── kernels.cpp         # Base single-loop, multi-loop FMA+ReLU, and 2D row/col kernels
│   ├── kernels_complex.cpp # 3D MatMul (ijk/ikj/rowptr), AoS vs SoA gather trap, 1D stencil
│   └── kernels_cuda.cu     # Coalesced, strided, warp divergence, 32-way bank conflict vs padded, FMA peak
└── test/mouselens.test.mjs # End-to-end CPU + CUDA regression suite (`npm test`)
```

## Quick Start

```bash
# Run full test suite (PRE AST, real MSVC POST, complex CPU + CUDA nvcc, SVG, live API, VS Code syntax)
npm test

# Inspect CPU or CUDA kernels from the CLI
npm run analyze
npm run analyze:complex
npm run analyze:cuda

# Launch standalone browser micro-scope with live compilation (http://127.0.0.1:4173)
npm run serve
npm run serve:cuda
```

### Installing as a Standalone VS Code Extension (`.vsix`)
```bash
# Build self-contained .vsix (embeds runtime/core & runtime/viz, zero dependencies)
npm run package:vsix

# Install into your local VS Code
code --install-extension dist/mouselens-vscode-<version>.vsix
```

- Works even when VS Code is launched normally (outside a VS Developer Command Prompt): MSVC `cl.exe` is auto-discovered via `PATH` or `vswhere.exe` + `vcvars64.bat`, and CUDA `nvcc` via `PATH` / `CUDA_PATH`.
- Shortcut: `Ctrl+Alt+M` (`Cmd+Alt+M`) or the ⚡ button in the editor title bar compiles the active `.cpp`/`.cu` file.
- Settings: `mouselens.defaultCpuProfile`, `mouselens.cudaArch`, `mouselens.msvcPath`, `mouselens.nvccPath`, `mouselens.autoCompileOnSave`.

### Testing in VS Code Dev Mode (`F5`)
Open `packages/vscode` in VS Code and press `F5` (Run Extension Development Host), then open any file under `examples/`:
- Edit any C/C++ `for` loop or CUDA `__global__` kernel → inline badge updates in **0 ms** (`PRE · ... · compile`) with neutral `?` width until compiled.
- Hover any loop or kernel → animated SVG tooltip with 3-axis hardware peak baseline gauges (`Cache/SIMD/Clean-Roof` or `Mem-Bank/Warp/Roof`) + `[⚡ Compile]` link.
- Open the **mouselens** sidebar view → cursor-synced 30fps live Canvas micro-scope with `/fp:precise ↔ /fp:fast`, `alias`, and `ASM/PTX` toggles.

## Scope & Maintenance Status
- **Focused Scope**: Single-kernel / educational loop micro-visualization (1D/2D/3D CPU loops, AoS vs SoA, CUDA coalescing, warp divergence, and shared-memory bank conflicts).
- **Zero-Dependency Runtime**: Pure Node ESM (`>=18`) + zero-dependency Canvas/SVG visualizers and self-contained `.vsix` packaging.

## License
MIT — see [LICENSE](./LICENSE).
