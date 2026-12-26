# MouseLens

**See how your code maps to hardware.**

MouseLens shows compiler output and profiling data alongside C++, CUDA, and Python code in VS Code or Cursor. You can also inspect examples from the CLI.

<p align="center">
  <img src="./assets/mouselens-demo.gif" alt="MouseLens inline SIMD badges, CUDA shared-memory padding Quick Fix, What-If stride and dynamic SMEM toggles, and Python Kineto runtime overlay in VS Code" width="100%">
</p>

Watch how changing the loop order affects SIMD width and estimated cache-line utilization. The demo also shows a CUDA shared-memory layout change and a PyTorch profiling trace.

---

## Why Compare Source Expectations with Compiler Output?

Both loops in [this example](./examples/kernels.cpp) add two arrays. The difference is in the declarations of `add_contiguous` and `add_aliased`. Only the first gives the compiler a `__restrict` guarantee.

If both functions contain vector instructions, will both take the vectorized path?

Without that guarantee, the compiler may emit a runtime check for overlapping memory accesses and keep a scalar fallback. The generated instructions tell us which paths exist. To determine which path a particular run took, we need runtime evidence that distinguishes those paths.

| Layer | Source | What you can inspect |
| --- | --- | --- |
| PRE | Source code | Expected access patterns |
| POST | Compiler output | Emitted SIMD instructions and runtime checks |
| Runtime | Imported profiler data | Hot paths and counters captured by the profiler |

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

**Floating-point reductions.** In the bundled `sum_fp_reduction` example (`examples/kernels.cpp`), changing floating-point rules can change the compiler’s vectorization decision—for example, Clang 18 leaves it scalar under `precise` (`NOVEC:fp-reduction 1x`) and vectorizes it under `fast` (`VEC 8x`). Relaxing those rules can also change numerical results. Check the required precision before comparing performance.

---

## Companion Ecosystem

- [**MouseTrap**](https://github.com/MouseCastle/mousetrap) — Evidence-driven CPU/GPU bottleneck diagnosis and optimization validation (CLI + MCP)
- [**MousePeek**](https://github.com/MouseCastle/mousepeek) — Lightweight Tree-sitter AST code navigation and symbol-diff verification (CLI + MCP)
- [**MousePad**](https://github.com/MouseCastle/mousepad) — General-purpose knowledge authoring, connected learning materials, and offline SVG/Canvas visualization

## License

MIT — see [LICENSE](./LICENSE).
