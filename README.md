# MouseLens

**See how your code maps to hardware.**

MouseLens brings compiler and performance insights directly into your editor (VS Code / Cursor) and CLI. Inspect how C/C++, CUDA, and Python code relates to CPU SIMD lanes, cache lines, GPU warps, shared-memory banks, and runtime hot paths—without leaving your source file.

Compare source-level expectations (`PRE`) against compiler output (`POST`: MSVC, Clang, GCC, CUDA `nvcc`), overlay real runtime profiling evidence (`.mouselens/overlay.json`), and track Before/After baseline deltas as you edit.

<p align="center">
  <img src="./assets/mouselens-demo.gif" alt="MouseLens inline SIMD badges, CUDA shared-memory padding Quick Fix, What-If stride and dynamic SMEM toggles, and Python Kineto runtime overlay in VS Code" width="100%">
</p>

> **What to look for in the demo:**
> 1. **C++17** — Inspecting prebuilt CMake artifacts, interchanging a column-strided 2D loop to unit-stride AVX2 (`1× → 8×` SIMD width, `13% → 100%` estimated cache-line utilization, `Git HEAD` baseline ghost markers) while respecting `// mouselens: intentional` annotations.
> 2. **CUDA FP16** — Padding a 2D shared-memory tile (`[32][32] → [32][33]`) via Quick Fix (`Ctrl+.`) and toggling What-If stride (`s=8`) and dynamic shared memory (`64KB`) to inspect occupancy shifts (`100% → 17%`).
> 3. **Python / PyTorch** — Surfacing hidden `.contiguous()` copies and `.item()` stream synchronizations from an imported Kineto trace.

---

## Why Compare Source Expectations with Compiler Output?

Two loops can look almost identical in source code and still compile very differently.

In [`examples/kernels.cpp`](./examples/kernels.cpp), `add_contiguous` and `add_aliased` run the exact same loop body (`out[i] = a[i] + b[i]`). The only difference is `__restrict` on the pointer parameters.

When compiled with Clang, both emit 8-wide SIMD instructions (`VEC 8x`). Without `__restrict`, however, the compiler also generates a runtime alias check and a scalar fallback path (`dualLoop`, `aliasGuarded: true`). Meanwhile, `sum_fp_reduction` looks unit-stride in source (`PRE`), yet under strict floating-point semantics (`precise`) the compiler leaves it scalar (`NOVEC:fp-reduction 1x`) until relaxed (`fast`: `VEC 8x`).

MouseLens surfaces those three evidence layers side by side so you know what is estimated, what the compiler actually emitted, and what requires runtime measurement:

| Layer | Source | What it tells you |
| :--- | :--- | :--- |
| **PRE** | Static source AST (`examples/kernels.cpp`) | Expected access shape (`unit`, `strided`, `parametric-stride`), loop role (`compute` / `data-copy`), shared-memory tile geometry |
| **POST** | Compiler output (MSVC, Clang, GCC, CUDA `nvcc`, or prebuilt `.o`/`.cu.o`) | Emitted SIMD width, vectorization remarks, `memcpy` idioms, versioned-loop guards, PTX registers and spills |
| **Runtime** | Imported profiler overlay (`.mouselens/overlay.json`) | Measured hot paths, hardware cache/sector misses, warp divergence, and launch geometry from `ncu`, `perf`, Kineto, `py-spy`, Scalene, or `mousetrap` |

---

## Quick Start

Requires **Node.js 18+** (zero external npm dependencies) and any supported compiler (`clang++`, `g++`, `cl.exe`, or `nvcc`) for live `POST` inspection.

### 1. Run on the bundled C++ or CUDA examples

```bash
git clone https://github.com/MouseCastle/mouselens.git
cd mouselens

# Inspect PRE vs POST (precise vs fast) on bundled C++ kernels
npm run analyze
```

Example output (Clang 18, x86_64):

```text
add_contiguous#L7            PRE(map/linear s1) | precise(VEC 8x AI=0.069 -> [mem-bw]) | fast(VEC 8x -> [mem-bw])
sum_strided#L14              PRE(reduce/linear s8) | precise(NOVEC:fp-reduction 1x AI=0.208 -> [cache-waste]) | fast(VEC 8x -> [gather-scatter])
sum_fp_reduction#L22         PRE(reduce/linear s1) | precise(NOVEC:fp-reduction 1x AI=0.225 -> [scalar-fallback]) | fast(VEC 8x -> [gather-scatter])
add_aliased#L32              PRE(map/linear s1) | precise(VEC 8x AI=0.043 -> [mem-bw]) | fast(VEC 8x -> [mem-bw])
matrix_col_major#L68         PRE(reduce/col s8) | precise(NOVEC:fp-reduction 1x AI=0.208 -> [cache-waste]) | fast(VEC 8x -> [gather-scatter])
```

You can also inspect 3D/AoS kernels, CUDA kernels, or launch the interactive browser Micro-Scope (`http://127.0.0.1:4173`):

```bash
npm run analyze:complex
npm run analyze:cuda
npm run serve        # or: npm run serve:cuda
```

### 2. Install the VS Code / Cursor extension (`.vsix`)

```bash
# Build a self-contained .vsix (zero external dependencies)
npm run package:vsix

# Install into VS Code or Cursor
code --install-extension dist/mouselens-vscode-0.8.4.vsix
```

- `Ctrl+Alt+M` (`Cmd+Alt+M`) or ⚡: **Compile & Observe Current File**
- 📌 / Git-compare buttons: **Pin Current Snapshot as Baseline** or **Pin Baseline from Git HEAD**
- `Ctrl+.` on highlighted lines: **MouseLens Quick Fix** (shared-memory padding, `__launch_bounds__`, `/fp:fast`)
- Command Palette: **Import Profiler Report**, **Cycle Phase Badges Mode**, **Toggle CPU Compiler Profile**

### 3. Overlay a real profiler report

```bash
# Auto-detects ncu CSV, perf, PyTorch Kineto, py-spy Speedscope, Scalene 1.x/2.x, or mousetrap JSON
node packages/cli/mouselens.mjs import --report trace.json
node packages/cli/mouselens.mjs import --ncu report.csv --source examples/kernels_cuda.cu
node packages/cli/mouselens.mjs import --perf perf_srcline.txt
```

### 4. Run the test suite (for contributors)

```bash
npm test
```

Runs 67 tests covering PRE AST parsing, affine stride, conditional `memcpy` and versioned SIMD scoping, compiler adapters, CUDA/PTX analysis, profiler importers, and VSIX packaging. Live MSVC and CUDA tests skip automatically when those toolchains are not installed.

---

## Scope & Intentional Limitations

- **Static estimates are not measured runtime performance**: Emitted SIMD width (`8x`) does not guarantee an `8x` wall-time speedup, and estimated cache-line utilization (`13%` / `100%`) is not a measured hardware cache hit rate. Seeing vector instructions in assembly does not prove how often the vector path executes at runtime.
- **Scoped estimates on unknown runtime strides**: When a loop has a runtime-determined stride (`parametric-stride`) and the compiler emits a conditional `memcpy` or versioned SIMD fast path with a scalar fallback, MouseLens leaves loop-wide `strideElems` and `cacheUtil` as `null` and scopes `1.0` strictly to `fastPathCacheUtil` alongside the extracted guard condition until promoted by an imported profiler overlay.
- **Lightweight lens, not a CFG emulator or profiler replacement**: MouseLens intentionally avoids full assembly CFG reconstruction, instruction-level simulation, or duplicating dedicated profiler workflows (`ncu`, `perf`, Kineto, or `mousetrap`).
- **Toolchain coverage**: GCC and Clang paths are verified on Linux; live MSVC (`cl.exe`) and CUDA (`nvcc`/`ptxas`) tests run automatically when installed and skip cleanly otherwise.

---

## Further Reading

- [**Analysis Details, Adapters & Architecture (`docs/analysis-details.md`)**](./docs/analysis-details.md) — Compiler adapters, DWARF loop-versioning detection, conditional `memcpy` and parametric-stride scoping, PTX provenance, `.cuh` `__device__` projection, CMake `.o`/`.cu.o` fast-path, profiler input formats, repository layout, and VS Code settings reference.
- [**VS Code Extension README (`packages/vscode/README.md`)**](./packages/vscode/README.md) — Marketplace-focused feature summary, shortcuts, and settings.
- [**Changelog (`CHANGELOG.md`)**](./CHANGELOG.md) — Version-by-version changes (`v0.8.4` and earlier).

---

## Companion Ecosystem

- [**MouseTrap**](https://github.com/MouseCastle/mousetrap) — Evidence-driven CPU/GPU bottleneck diagnosis and optimization validation (CLI + MCP)
- [**MousePeek**](https://github.com/MouseCastle/mousepeek) — Lightweight Tree-sitter AST code navigation and symbol-diff verification (CLI + MCP)
- [**MousePad**](https://github.com/MouseCastle/mousepad) — General-purpose knowledge authoring, connected learning materials, and offline SVG/Canvas visualization

## License

MIT — see [LICENSE](./LICENSE).
