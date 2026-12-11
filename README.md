# mouselens

**Mechanical Pre-Compile (AST) vs. Post-Compile (ASM) visual execution inspector for C/C++ — zero-prose hover micro-scope + VS Code extension.**

`mouselens` separates what your loop **mechanically says before compilation** (`PRE`: shape, stride, dimensions, dependency, `__restrict`) from what the compiler **actually emitted after compilation** (`POST`: SIMD width, byte step, unroll factor, alias guards, vectorizer codes) — with zero subjective guesses and zero prose essays.

## Architecture

```text
mouselens/
├── packages/
│   ├── core/               # Pure Node ESM engine (zero VS Code deps)
│   │   ├── ir.mjs          # Target-agnostic Hardware-Execution IR v0.2 (CPU + GPU-ready)
│   │   ├── pre-ast.mjs     # Mechanical multi-loop & 2D nested-loop C/C++ parser
│   │   └── adapters/
│   │       └── msvc.mjs    # Real MSVC cl.exe (/O2 /arch:AVX2 /Qvec-report:2 /FAs)
│   ├── viz/
│   │   ├── micro-scope.js  # Shared 30fps low-cost Canvas renderer (1D tape + 2D grid)
│   │   └── micro-svg.mjs   # Zero-JS SMIL Animated SVG generator for VS Code Hover
│   ├── cli/
│   │   └── mouselens.mjs   # `analyze` CLI & `serve` local live-compile server
│   └── vscode/             # VS Code Extension (Inline Badges + Hover SVG + Side Webview)
├── examples/kernels.cpp    # Single-loop, multi-loop FMA+ReLU, and 2D row/col kernels
└── test/mouselens.test.mjs # End-to-end regression suite (`npm test`)
```

## Quick Start

```bash
# Run full test suite (PRE AST, real MSVC POST, Animated SVG, live API, VS Code syntax)
npm test

# Inspect all loops in a C++ file from the CLI
npm run analyze

# Launch standalone browser micro-scope with live MSVC compilation (http://127.0.0.1:4173)
npm run serve
```

### Testing in VS Code
Open `packages/vscode` in VS Code and press `F5` (Run Extension Development Host), then open `examples/kernels.cpp`:
- Edit any `for` loop → inline badge updates in **0 ms** (`PRE · s4 · compile`) with neutral `?` width until compiled.
- Hover any `for` loop → animated SVG tooltip + `[⚡ Compile]` link.
- Open the **mouselens** sidebar view → cursor-synced 30fps live Canvas micro-scope.

## Roadmap
- Clang / GCC adapter (`-O3 -S -g -fsave-optimization-record` + optional `llvm-mca`)
- Tree-sitter C/C++ WASM grammar upgrade for full macro/template AST coverage
- GPU / CUDA adapter (`nvcc --ptxas-options=-v` PTX/SASS: coalescing, 32-bank conflicts, warp divergence)
