# MouseLens — Analysis Details, Adapters & Architecture

This reference collects the compiler adapters, static/compiler/profiler analysis mechanics, supported input formats, and repository layout behind [`README.md`](../README.md).

## 1. PRE, POST & Runtime Layers

| Layer | Input | What It Establishes | What It Cannot Prove Alone |
| :--- | :--- | :--- | :--- |
| **PRE** (source-level static) | Source AST (`pre-ast.mjs`, `affine-stride.mjs`) | Loop structure, access shape (`unit`, `definite-strided`, `parametric-stride`, `indirect-gather`), `loopRole` (`compute` / `data-copy` / `observability-guarded`), CUDA shared-memory tile geometry | Whether the compiler actually vectorizes the loop, register spills, or actual runtime hotness |
| **POST** (compiler-emitted) | MSVC, Clang, GCC, CUDA `nvcc`/`ptxas`, or prebuilt `.o`/`.cu.o` (`objdump`/`cuobjdump`) | Emitted SIMD width, vectorization remarks, libc `memcpy`/`memset` lowering, dual-loop versioning guards, PTX register/spill counts and static occupancy | Runtime trip counts, branch frequencies, dynamic stride distributions, or actual cache hit rates |
| **Runtime** (profiler overlay) | `.mouselens/overlay.json` imported from `ncu`, `perf`, Kineto, `py-spy`, Scalene, or `mousetrap` | Measured execution time, critical-path share, hardware sector/cache misses, active threads per warp, and runtime launch geometry | Re-requires fresh profiling after code or input-size changes |

---

## 2. Compute-First Signal, Retention Copies & Scoped `memcpy`/SIMD Estimates

- **Mechanical `loopRole` separation**: `pre-ast.mjs` separates `compute` loops from pure `data-copy` loops (`isPureCopy`, 0 FLOPs → calm `ℹ [copy/stage]` with no layout-breaking warnings unless a runtime overlay shows `>= 15%` critical time) and `observability-guarded` debug/logging sinks (`#ifndef NDEBUG`, periodic counters → hidden outside cursor, `+250` compute-first `smart` density ranking).
- **Unconditional `memcpy`/`memset` lowering**: Recognizes compiler-lowered `call memcpy`/`memset` / `rep movs*` as `✓ libc memcpy · [mem-bw]` instead of flagging a false `⚠ 1× · NOVEC`.
- **Unified `fast-path-only` scoping for parametric strides (GCC & Clang)**: When a loop has a runtime-determined stride (`parametric-stride`) and the compiler emits either a conditional `memcpy` fast-path (`IDIOMS:memcpy (conditional)`) or a versioned SIMD loop (`VEC` + scalar strided fallback), MouseLens reports loop-wide `strideElems: null`, `cacheUtil: null`, `bottleneck.primary: "runtime-stride"`, `cacheUtilScope: "fast-path-only"`, `fastPathCacheUtil: 1.0`, and `versionedLoop.guardCondition`. Unconditional `memcpy`, contiguous, and fixed-stride controls remain unaffected.

---

## 3. Affine Stride, Loop Versioning & Interactive What-If

- **Affine subscript classifier (`affine-stride.mjs`, `<0.3ms` typical)**: Distinguishes `coalesced`, `definite-strided`, `parametric-stride`, `indirect-gather`, and `float4` pitch alignment without executing the target binary.
- **PTX `%tid.x × %param` provenance**: Tracks thread-index × parameter register flows into global memory instructions (`ld.global`/`st.global`) so runtime-strided CUDA kernels surface `? runtime-stride` rather than assuming unit-stride coalescing.
- **DWARF basic-block loop-versioning detection (`dwarf-asm.mjs`)**: Separates vector blocks from scalar fallback blocks and extracts pre-loop trip-count/alias/stride-1 guards (`[guarded: N≥32 · alias]`, `Hint [runtime-fallback]`).
- **Client-side What-If toggles (Micro-Scope)**: Recomputes estimated stride utilization (`s=1` / `s=8` / `Scatter`) and CUDA dynamic shared-memory occupancy (`0KB` / `32KB` / `64KB` / `96KB`, flagging `>48KB` opt-in thresholds) immediately in the browser/webview without recompiling.

---

## 4. C++/CUDA Parser, Template Matrix & `.cuh` Projection

- **Brace-balanced `#ifdef`-safe scanner (`pre-ast.mjs`)**: Handles arbitrary C++ return types (`at::Tensor`, `ggml_tensor*`, `absl::StatusOr<...>`), constructors, `operator()`, export macros, `while` loops, `__global__` and `__device__` CUDA functions, `extern __shared__` and padded symbolic tiles, data-dependent branches (excluding standard tail bounds guards), and global atomics (`Hint [atomic-contention]`). Measured at ~27 ms on a 12k LoC benchmark file.
- **Multi-template CUDA instantiations**: Ranks template specializations worst-first (`Specs:` table in Hover).
- **Multi-caller `.cuh` `__device__` projection**: Projects PTX `.loc` facts across callers to surface `fp64-trap`, `scalarized-load`, and exact `spillLines`.

---

## 5. Compiler Adapters, Prebuilt Artifact Fast-Path & Disk Cache

- **`compile_commands.json` discovery (`compile-db.mjs`)**: Auto-discovers CMake/Ninja/Bear compile databases, expands `@response.rsp` files, and borrows host translation-unit flags for `.h`/`.hpp`/`.cuh` headers.
- **Prebuilt artifact fast-path (`artifact-fastpath.mjs`)**: Inspects fresh prebuilt `.cu.o`/`.o` object files via `cuobjdump` / `objdump -d -l` (x86 and ARM64) in `<100ms` when available.
- **Disk IR cache**: Stores compiled IR in `.mouselens/cache` (32-entry `sha256` LRU with local `#include` invalidation).
- **Live compiler adapters**:
  - **MSVC** (`msvc.mjs`): `cl.exe` (`/O2 /arch:AVX2 /Qvec-report:2 /FAs`) + line-mapped ASM
  - **Clang** (`clang.mjs`): `-O2 -g1 -Rpass=loop-vectorize` (x86 AVX2/512 & ARM NEON)
  - **GCC** (`gcc.mjs`): `-O3 -g1 -fopt-info-vec-all`
  - **CUDA** (`cuda.mjs`): Single-pass `nvcc -ptx -lineinfo` + `ptxas -v` + `.loc`/mangling matching

---

## 6. Guardrails, Baselines & Profiler Overlays

- **Contract-aware recommendations (`fixes.mjs`)**: Separates `Fix [local-safe]`, `Blocked [unsafe]`, `Tradeoff [data|fp|alias-contract]`, `Fix [align-contract]`, and `Hint [runtime-dispatch|runtime-fallback|atomic-contention]`, and respects `// mouselens: intentional` pragmas.
- **Before/After Baseline Deltas (`delta.mjs`)**: Supports manual pinning and `Git HEAD` baseline comparison (`mouselens.pinBaselineFromGitHead`), contract-drift checks (`⚠ verify-contract` / `✓ contract-safe`), and vertical ghost markers (`|`) on all three hardware baseline gauges.
- **Supported profiler importers (`importers.mjs`, `overlay.mjs`)**:
  - **Nsight Compute**: `ncu --csv` and `--page source` (excessive sectors, active threads/warp divergence, atomics, dynamic SMEM)
  - **Linux `perf`**: `LLC-load-misses` with source-line mapping
  - **PyTorch Kineto**: Launch `grid`/`block`/`shared memory` cliffs, non-contiguous `Input Strides` on compute ops vs. calm `[retention copy]` `.clone()`, and `.item()` stream syncs
  - **Python profilers**: `py-spy` Speedscope, Scalene 1.x/2.x, and `mousetrap --json`
  - Watches `.mouselens/overlay.json` with `±20`-line drift re-anchoring and renders Runtime Hover SVGs on `.py` files.

---

## 7. Repository Architecture

```text
mouselens/
├── packages/
│   ├── core/                    # Pure Node ESM engine (zero VS Code deps)
│   │   ├── ir.mjs               # Hardware-Execution IR v0.3 (CPU SIMD + CUDA GPU SM)
│   │   ├── affine-stride.mjs    # Linear affine subscript & runtime alignment geometry classifier
│   │   ├── pre-ast.mjs          # C/C++ (#ifdef-safe, O(N), ctor/operator()) & CUDA parser + line phases
│   │   ├── compile-db.mjs       # compile_commands.json auto-discovery, @rsp & outputObjectPath extraction
│   │   ├── artifact-fastpath.mjs# Prebuilt CMake .cu.o/.o fast-path (cuobjdump / objdump -d -l)
│   │   ├── scope-filter.mjs     # Large-file badge density gating (smart / cursorFunctionOnly / all)
│   │   ├── delta.mjs            # Before/After Baseline Snapshot delta, regression & contract-drift detector
│   │   ├── fixes.mjs            # Contract-aware deterministic fix-hint & Quick Fix generator
│   │   ├── overlay.mjs          # .mouselens/overlay.json Critical-Path, ±20 drift re-anchoring & Python loader
│   │   ├── importers.mjs        # Multi-version ncu CSV, perf, Kineto, Speedscope, Scalene & mousetrap importers
│   │   ├── proc.mjs             # Locale-pinned sync & AbortSignal-cancellable async process runner
│   │   └── adapters/
│   │       ├── dwarf-asm.mjs    # DWARF v4/v5 .file/.loc target filter & per-loop x86/NEON ASM analyzer
│   │       ├── msvc.mjs         # MSVC cl.exe adapter
│   │       ├── clang.mjs        # Clang adapter (x86 AVX2/512 & ARM NEON)
│   │       ├── gcc.mjs          # GCC adapter
│   │       └── cuda.mjs         # CUDA nvcc + ptxas adapter
│   ├── viz/
│   │   ├── micro-scope.js       # Shared 30fps Canvas renderer (CPU 1D/AoS/2D + GPU Warp/Bank + 3-axis baseline)
│   │   └── micro-svg.mjs        # Zero-JS SMIL Animated SVG generator for VS Code Hover
│   ├── cli/
│   │   └── mouselens.mjs        # `analyze`, `serve`, and `import` CLI (.cpp, .cu, ncu/perf/mousetrap)
│   └── vscode/                  # VS Code Extension (Inline Badges + Hover SVG + Quick Fix + Side Webview)
├── examples/
│   ├── kernels.cpp              # Single-loop, multi-loop FMA+ReLU, and 2D row/col kernels
│   ├── kernels_complex.cpp      # 3D MatMul (ijk/ikj/rowptr), AoS vs SoA gather trap, 1D stencil
│   └── kernels_cuda.cu          # Coalesced, strided, warp divergence, 32-way bank conflict vs padded, FMA peak
└── test/mouselens.test.mjs      # End-to-end CPU + CUDA + compile_db + delta + importer + VSIX suite (`npm test`)
```

---

## 8. VS Code Extension Settings Reference

| Setting | Values / Default | Purpose |
| :--- | :--- | :--- |
| `mouselens.compiler` | `auto` \| `msvc` \| `clang` \| `gcc` | Select CPU compiler backend |
| `mouselens.compileCommandsPath` | string (optional) | Explicit path to `compile_commands.json` |
| `mouselens.defaultCpuProfile` | `precise` \| `fast` | Default floating-point profile for comparison |
| `mouselens.cudaArch` | string (default `sm_86`) | Target CUDA SM architecture |
| `mouselens.msvcPath` / `clangPath` / `gccPath` / `nvccPath` | string (optional) | Explicit toolchain binary paths |
| `mouselens.autoCompileOnSave` | boolean (`false`) | Re-compile automatically when saving a file |
| `mouselens.phaseBadgesMode` | `activeLoopOnly` (default) \| `all` \| `warningsOnly` \| `off` | Control line-level role badges inside loops |
| `mouselens.lensDensity` | `smart` (default) \| `all` \| `cursorFunctionOnly` | Control badge density in large files |
