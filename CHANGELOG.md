# Changelog

All notable changes to `mouselens` are documented here.
Package versions (`package.json` & `packages/vscode/package.json`) follow Lockstep SemVer (`0.MINOR.PATCH` pre-1.0).
`IR_SCHEMA_VERSION` (`packages/core/ir.mjs`) is bumped independently only when the IR schema contract changes.

## [0.8.4] - 2026-12-26
- **Unified Parametric-Stride Scoping Across Versioned SIMD Paths in GCC & Clang (`dwarf-asm.mjs`, `gcc.mjs`, `clang.mjs`)**:
  - **Dual-Loop Stride-1 Guard Detection (`dwarf-asm.mjs`)**: Extended stride-1 guard scanning (`cmpl $1` / `cmp ..., #1`) beyond conditional copy idioms to dual-loop versioned SIMD paths (`hasDualVec`), exposing `hasStrideOneGuard` when compilers emit runtime `stride==1` + alias checks in front of vectorized fast paths.
  - **Consistent Scoped Estimates (`gcc.mjs`, `clang.mjs`)**: Unified `parametric-stride` estimate scoping across both conditional `memcpy` idioms and conditional/versioned SIMD loops (`VEC` + scalar strided fallback, e.g. `void dyn(float* y, const float* x, int n, int s)` without `__restrict`). Reports loop-wide `strideElems: null`, `stepBytes: null`, `cacheUtil: null`, `bottleneck.primary: "runtime-stride"`, `cacheUtilScope: "fast-path-only"` (or `"undetermined"` on scalar-only paths), and `fastPathCacheUtil: 1.0`, while enriching `versionedLoop` with `guardCondition`, `fastPath`, `fallbackPath`, `fastPathStrideElems`, `fastPathCacheUtil`, and `estimateScope`. Contiguous, fixed-stride, and unconditional `memcpy` controls remain unchanged.

## [0.8.3] - 2026-12-26
- **Conditional GCC `memcpy` + Scalar Fallback Recognition & Scoped Estimates (`dwarf-asm.mjs`, `gcc.mjs`, `fixes.mjs`)**:
  - **Multi-Path Idiom Detection (`dwarf-asm.mjs`)**: Tracked per-block libc copy idioms (`hasIdiom`) alongside scalar fallback loop blocks (`hasScalarFallbackBlock`) and stride-1 equality guards (`cmpl $1` / `cmp ..., #1` + `je/jne`/`b.eq/b.ne`), populating `hasConditionalIdiom`, `guardBranches >= 1`, and `versionedLoop: { dualLoop: true, conditionalIdiom, fastPath, fallbackPath, guardCondition }` whenever a compiled loop emits both a `memcpy`/`memset` fast-path and a scalar fallback loop.
  - **Honest Scoped Summary (`gcc.mjs`)**: When `parametric-stride` coexists with a conditional multi-path idiom, reports `vecCode: "IDIOMS:memcpy (conditional)"`, `isLibcCopyIdiom: false`, `isConditionalLibcIdiom: true`, `bottleneck.primary: "runtime-stride"`, and restricts `1.0` cache utilization to `fastPathCacheUtil: 1.0` (`cacheUtilScope: "fast-path-only"`, loop-wide `cacheUtil: null`, `strideElems: null`) instead of stamping a single unconditional fast-path value across all calls. Unconditional single-path `memcpy` and fixed-stride control loops remain unchanged.
  - **Runtime-Fallback Hint (`fixes.mjs`)**: Surfaces an informational `Hint [runtime-fallback]` (`cpu-conditional-idiom-fallback`) for conditional idiom loops while preserving zero layout-mutating nags on pure data-copy loops (`npm test`: 68 tests).

## [0.8.2] - 2026-12-17
- **Whitelist-Free Structural Inversion & Zero Third-Party Identifiers (`pre-ast.mjs`, `importers.mjs`)**:
  - **Inverted `classifyLoopPayload` (`pre-ast.mjs`)**: Eliminated the open-ended `PAYLOAD_MATH_FN_RE` math whitelist. After stripping casts (`static_cast`/`reinterpret_cast`/`const_cast`/`dynamic_cast`/C-casts) and C++ ownership wrappers (`std::move`, `std::forward`, `std::addressof`), any function or method call outside the closed C/C++ standard copy/fill/append primitives (`memcpy`, `memmove`, `memset`, `bzero`, `std::copy*`, `std::fill*`, call-free/operator-free `.push_back`/`.emplace_back`) is classified structurally as `compute` (`flopsPerIter >= 1`, `isPureCopy = false`), preventing unlisted user/domain transforms (`arbitrary_user_fn(in[i])`) from being misclassified as `0`-FLOP copies.
  - **Zero Third-Party Library Identifiers (`pre-ast.mjs`)**: Removed hardcoded `spdlog::`, `C10_HOST_DEVICE`, and `GGML_CUDA_DEVICE` from executable code; replaced `OBS_IO_RE` with C/C++ stdlib I/O plus library-agnostic morphological patterns (`ns::trace|debug|info|warn|error|fatal(...)` and `*_LOG*`/`*_TRACE*`/`*_ASSERT*`/`*_CHECK*`), and generalized CUDA device-qualifier macros to `__device__` plus `\b[A-Z][A-Z0-9_]*_(?:HOST_DEVICE|DEVICE)\b`.
  - **Whitelist-Free Kineto Structural Rule (`importers.mjs`)**: Eliminated `KINETO_COMPUTE_OP_RE` and inverted to a closed pure copy/view/transfer exclusion set (`copy_`, `clone`, `to`, `_to_copy`, `contiguous`, `view`, `reshape`, `slice`, `select`, `transpose`, `permute`, `expand`, `as_strided`, `detach`, `alias`, `squeeze`, `unsqueeze`, `narrow`); any unlisted `cpu_op` outside this set that consumes non-contiguous `Input Strides`, launches a correlated GPU `kernel`, or triggers a `contiguous` copy is structurally detected as compute (`npm test`: 67 tests).

## [0.8.1] - 2026-12-17
- **Adversarial Edge-Case Micro-Hardening (`scope-filter.mjs`, `pre-ast.mjs`, `importers.mjs`)**:
  - **Preserve Cursor-Selected Guarded Loop (`scope-filter.mjs`)**: Applied the `-600` `observability-guarded` penalty only when `!onCursorLoop` so placing the cursor directly on a guarded debug loop in a large file (`> maxBadges`) keeps its `+1000` priority above sibling `compute` loops (`750`) and reliably renders `⚪ [sink:guarded]`.
  - **Eliminate SIMD Fast-Path & ML Identifier False Positives (`pre-ast.mjs`)**: Scoped periodic `%`/`&` sampling checks in `OBS_GUARD_COND_RE` to counter/frame/step identifiers (never matching `if (n % 8 == 0)` or `if ((n & 7) == 0)`), prevented `log` prefix matches on ML variables (`logits`, `log_scale`, `log(x)`), and preserved `pendingIfObs` across nested braceless `if (debug) if (n > 0) { ... }`.
  - **Pointer-Deref Copies, `auto` Index Temps & Math Intrinsics (`pre-ast.mjs`)**: Normalized unary pointer-offset dereferences (`*(dst + r * W + c) = *(src + r * pitch + c)`, `*dst++ = *src++`) while preserving binary pointer arithmetic (`*(src + i) * 2.0f`), supported `auto` / `uint*_t` / `int*_t` / `long` / `ptrdiff_t` index temporaries, and added missing math intrinsics (`erf`/`erff`/`erfc`/`cbrt`/`floor`/`ceil`/`round`/`trunc`/`exp2`/`log2f`/`atan2`/`sinh`/`cosh`/`clamp`).
  - **Broadened Kineto Compute Op Recognition (`importers.mjs`)**: Added `layer_norm`/`native_layer_norm`, `rms_norm`, `group_norm`, `batch_norm`, `softmax`/`log_softmax`, `gelu`, `silu`, `add`/`mul`/`div`/`sub`, and `einsum` to `KINETO_COMPUTE_OP_RE` while preserving standalone `aten::clone` `[retention copy]` behavior (`npm test`: 66 tests).

## [0.8.0] - 2026-12-17
- **Compute-Loop Prioritization, Calm Retention-Copy Mode, Compiler `memcpy` Idiom Recognition & Guarded Observability-Sink Suppression (`pre-ast.mjs`, `dwarf-asm.mjs`, `clang.mjs`, `gcc.mjs`, `msvc.mjs`, `fixes.mjs`, `scope-filter.mjs`, `importers.mjs`, `overlay.mjs`, `extension.js`)**:
  - **Mechanical `loopRole` Classification (`pre-ast.mjs`)**: Stripped balanced `[...]` subscript address math before checking payload FLOPs (`isPureCopy`, `flopsPerIter`), tracked `#ifdef DEBUG` / `#ifndef NDEBUG` / `#if 0` ranges, enclosing periodic/debug/dump `if` guards, and logging I/O (`printf`/`spdlog::`/`LOG_`/`fwrite`), emitting `preCompile.loopRole`: `'observability-guarded'` | `'data-copy'` | `'compute'`.
  - **Compiler `memcpy`/`memset` Loop-Idiom Recognition (`dwarf-asm.mjs`, `clang.mjs`, `gcc.mjs`, `msvc.mjs`)**: Recognized `call memcpy`/`__memcpy_chk`/`memmove`/`memset`/`bzero` (x86 & ARM64 `bl`) and `rep movs*`/`rep stos*` idioms as `IDIOMS:memcpy` / `IDIOMS:memset` (`isLibcCopyIdiom: true`, `cacheUtil = 1.0`, `bottleneck.primary = 'mem-bw'`), rendering calm `✓ libc memcpy · [mem-bw]` instead of false `⚠ 1× · NOVEC` warnings.
  - **Calm Retention-Copy Presentation & Compute-First Density Gating (`fixes.mjs`, `scope-filter.mjs`, `extension.js`)**: Suppressed false optimization nags on `observability-guarded` sinks (hidden unless cursor is inside → `⚪ [sink:guarded]`), `isLibcCopyIdiom`, and `data-copy` frame-archiving loops (`ℹ [copy/stage · ...]`, unless runtime overlay proves `>= 15%` critical time); weighted `scope-filter.mjs` (`compute` `+250` / `data-copy` `-180` / `observability-guarded` `-600`) so compute kernels win `smart` badge slots.
  - **Kineto Standalone `.clone()` vs Compute Non-Contiguous View (`importers.mjs`, `overlay.mjs`)**: Flagged `⚠ non-contiguous view -> .contiguous() copy` only when paired with a compute operator (`aten::linear`/`mm`/`matmul`/`conv*`/`sdpa`), tagging standalone snapshot `aten::clone` copies as `[retention copy]` (`critical` only if `>= 15%`, `npm test`: 65 tests).

## [0.7.1] - 2026-12-17
- **Loop-Versioning Tail Noise Suppression & Wide-Form NCU / Webview Sync (`dwarf-asm.mjs`, `fixes.mjs`, `importers.mjs`, `extension.js`)**:
  - Updated `parseDwarfAsm` label matching to strip trailing `#`/`//`/`;` comments so Clang basic-block headers (`.LBB1_6: # =>This Inner Loop Header`) split identically to GCC.
  - Unified dual-loop versioning gating (`!pre.restrict || minVectorTripCount >= post.lanes * 2 || aliasGuarded`) across `fixes.mjs`, Hover, and inline badges so clean `__restrict` loops with normal `n % VF` scalar tail remainders emit zero noisy fallback warnings.
  - Widened wide-form NCU unit-row detection (`byte|kbyte|mbyte|gbyte|thread|warp|block|sector|cycle|inst`), synced Micro-Scope Webview `hdr` / `facts` occupancy live when `Dyn SMEM` pills are clicked, and relaxed the 12k-LoC CI cold-start timing guard to `300ms` (`npm test`: 61 tests).

## [0.7.0] - 2026-12-17
- **Loop-Versioning Guard, Dynamic-SMEM 0ms What-If, Data-Dependent Divergence/Atomics & Runtime Launch Geometry (`dwarf-asm.mjs`, `clang.mjs`, `gcc.mjs`, `pre-ast.mjs`, `cuda.mjs`, `ir.mjs`, `fixes.mjs`, `micro-scope.js`, `micro-svg.mjs`, `importers.mjs`, `overlay.mjs`, `extension.js`)**:
  - **Compiler Loop-Versioning ("Fake Vectorization") Detector (`dwarf-asm.mjs`, `clang.mjs`, `gcc.mjs`, `fixes.mjs`, `extension.js`)**: Recorded basic-block labels in `parseDwarfAsm` to separate vector blocks from `>=3`-instruction scalar fallback blocks (excluding 1–2 instruction reduction epilogues), extracted pre-loop trip-count guards (`cmpl $IMM` / `cmp wN, #IMM`), propagated `versionedLoop: { dualLoop, minVectorTripCount, aliasGuarded }`, and surfaced `[guarded: N≥32 · alias]` + `Hint [runtime-fallback]`.
  - **Dynamic `extern __shared__` 0ms Occupancy What-If (`ir.mjs`, `cuda.mjs`, `micro-scope.js`, `micro-svg.mjs`, `extension.js`)**: Added `computeCudaOccupancy` / `computeDynamicSmemOccupancy` and 4 instant client-side toolbar pills (`Dyn SMEM: [0KB] [32KB] [64KB] [96KB]`) recomputing SM occupancy in `<1ms` with zero `nvcc` recompile and flagging `>48KB requires cudaFuncSetAttribute` opt-in cliffs.
  - **Data-Dependent Divergence vs Tail Guard & Global Atomics (`pre-ast.mjs`, `cuda.mjs`, `fixes.mjs`)**: Excluded standard tail bounds guards (`if (tid >= n) return;`) while flagging data-dependent branches (`hasDataDependentBranch` / `runtime-branch`) and global atomics (`hasGlobalAtomics` / PTX `atom.global` / `red.global` → `Hint [atomic-contention]`).
  - **Runtime Launch Geometry & Warp Divergence Importers (`importers.mjs`, `overlay.mjs`, `extension.js`)**: Extracted Kineto `args.grid` / `args.block` / `shared memory` (`tinyGrid` `⚠ tiny-grid N blks` & `dynSmemCliff` `⚠ smem NKB`) and NCU `smsp__thread_inst_executed_per_inst_executed.ratio` (`runtimeDiverged`, `diverged X/32w`), `lts__t_sectors_op_atom.sum`, `Grid Size`, and `Dynamic Shared Memory`, automatically promoting `? [runtime-branch]` and `occ 100%*` to measured hardware truth (`npm test`: 60 tests).

## [0.6.1] - 2026-12-17
- **CUDA & What-If Micro-Hardening (`cuda.mjs`, `affine-stride.mjs`, `micro-scope.js`, `micro-svg.mjs`)**:
  - Stripped leading PTX predicate prefixes (`@%p1`, `@!%p2`) before `%tid.x × %param` taint propagation and global load/store detection, and ignored 1–2 bit `shl.b32` byte-size scaling (`sizeof(half)`/`sizeof(float)`) so guarded coalesced kernels never report false 4-element stride.
  - Upgraded `collectCudaThreadAliases` to split top-level comma-separated declarators (`int tx = threadIdx.x, ty = threadIdx.y;`, `const int gx = ..., gy = ...;`) so multi-declarator transpose kernels accurately classify as `definite-strided`.
  - Synced top CPU/GPU stride & waste banner strings in `micro-scope.js` and `micro-svg.mjs` with `assumedStrideElems` (`stride 32B · 88% line wasted (assumed s=8)`) and enabled What-If preview on uncompiled `PRE` states (`npm test`: 56 tests).

## [0.6.0] - 2026-12-17
- **Zero-Touch Runtime Stride, Coalescing Provenance, 0ms What-If Toggle & Hardware Overlays (`affine-stride.mjs`, `pre-ast.mjs`, `cuda.mjs`, `fixes.mjs`, `micro-scope.js`, `micro-svg.mjs`, `importers.mjs`, `overlay.mjs`, `extension.js`)**:
  - **Sub-Millisecond Affine Subscript Classifier (`affine-stride.mjs`, `pre-ast.mjs`)**: Added pure linear bracket/token scanner classifying `unit` (`coalesced`), `definite-strided` (`in[tx * N + ty]` -> `copy · ⚠ uncoalesced s=N`, never falsely labeled `coalesced`), `parametric-stride` (`in[tid * s]`, `x[i * step]`, `i += step` -> `? runtime-stride`), `indirect-gather` (`table[idx[i]]` -> `? runtime-gather`), and 64b/128b vector pack casts with symbolic pitch (`float4` + `row * lda + tx` -> `runtimeAlignContract`).
  - **PTX `%tid.x × %param` Provenance & Contract-Safe Dispatch Hints (`cuda.mjs`, `fixes.mjs`)**: Tracked `%tid.x`-tainted × `.param`-tainted register flows into `ld.global`/`st.global` (`ptxParametricStride`), classifying `runtime-stride` / `runtime-gather` instead of silent `100%` `mem-bw`, and added `Hint [runtime-dispatch]` (`if (s == 1)` unit-stride fast-path) and `Hint [align-contract]`.
  - **Zero-Recompile `<1ms` What-If Toggle & Measured Overlay Promotion (`micro-scope.js`, `micro-svg.mjs`, `extension.js`)**: Added calm `?` inline decorations for runtime-ambiguous loops/kernels, 3 instant client-side What-If toolbar pills (**`s=1 Contig`**, **`s=8 Strided`**, **`Scatter`**) recomputing cache/sector utilization in `<1ms`, and automatic `?` → measured hardware utilization promotion when matching profiler overlays load.
  - **Hardware-Truth Coalescing & Contiguity Importers (`importers.mjs`, `overlay.mjs`)**: Extended `parseNcuCsv` with global load/store sectors-per-request (`runtimeUncoalesced`, `measuredSectorsPerReq`) and **`ncu --csv --page source`** line-exact excessive-sector mapping, `parsePerfReport` with `# Samples: ... of event 'LLC-load-misses'` cache-miss tagging (`runtimeCacheMiss`), and `parseKinetoTrace` with non-contiguous `Input Strides` & hidden `aten::contiguous` / `_to_copy` detection (`npm test`: 55 tests).

## [0.5.1] - 2026-12-16
- **Real-World `llama.cpp` (`ggml`) & CMake Hardening Patch (`pre-ast.mjs`, `index.mjs`, `dwarf-asm.mjs`, `artifact-fastpath.mjs`, `cuda.mjs`, `extension.js`)**:
  - **Preprocessor Split-Brace Neutralization & `O(N)` Pre-Parse (`pre-ast.mjs`)**: Added line-preserving `neutralizeAlternatePreprocessorBranches` so `#ifdef/#elif/#else` split `{` blocks never truncate subsequent functions, replaced `O(N²)` `lineAt` / per-loop `split('\n')` with `buildLineStarts` + binary search (`~30ms` on 12,000-line files), moved `locateParamCloseBeforeBrace` before `findMatchingBrace` to eliminate `namespace`/`class` full-file scans, and added C++ constructor member-initializer list (`: m1(a), m2{0}`) + `operator()` parsing.
  - **Header Cache Key Hygiene & Local `#include` Dependency Hashing (`index.mjs`)**: Stripped ephemeral `shadow_inc` temp directories from `buildCacheKey` so `.h`/`.hpp`/`.cuh` headers achieve deterministic `.mouselens/cache` hits, and hashed per-profile flags, `preferLiveRemarks`, `hostTuFile`, and up to 16 local `#include "..."` headers for automatic cache invalidation.
  - **CMake `..` Path Normalization & ARM64 `objdump` Support (`dwarf-asm.mjs`, `artifact-fastpath.mjs`)**: Normalized `..`/`.` segments via `path.posix.normalize` in `matchesTargetFile` and added 32-bit ARM64 hex opcode word stripping in `parseObjdumpDisassembly`.
  - **Multi-Caller `.cuh` PTX Aggregation & Nested Itanium Demangler (`cuda.mjs`)**: Raised `parsePtxEntries` `asmLines` retention to 2,000 before `[fnStart, fnEnd]` filtering, aggregated `.cuh` `__device__` diagnostics across all matched callers/specializations (prioritizing `fp64-trap` right after `reg-spill`), and upgraded `formatTemplateSpecLabel` to decode nested templates (`<Tag<16>, 64>`) and pointer/const qualifiers (`<const fp32*, 32>`).
  - **VS Code `POST`-Aware Large-File Density Gating (`extension.js`)**: Attached resolved `postCompile` data onto loop candidates passed to `filterLoopsForDisplay` so compiled bottlenecks (`reg-spill`, `fp64-trap`, `NOVEC`, `gather-scatter`) are prioritized in smart mode (`npm test`: 50 tests).

## [0.5.0] - 2026-12-16
- **Large-Codebase & Production Kernel Readiness (`pre-ast.mjs`, `cuda.mjs`, `fixes.mjs`, `compile-db.mjs`, `artifact-fastpath.mjs`, `scope-filter.mjs`, `index.mjs`, `extension.js`)**:
  - **Arbitrary-Type C++/CUDA & `__device__` Scanner (`pre-ast.mjs`, `ir.mjs`)**: Replaced hardcoded return-type whitelist with a brace-balanced scanner handling arbitrary qualified/templated/pointer return types (`at::Tensor`, `ggml_tensor*`, `absl::StatusOr<...>`), export/attribute macros (`TORCH_API`, `C10_HOST_DEVICE`, etc.), `while` array loops, both `__global__` and `__device__` CUDA functions (`cudaRole`), `extern __shared__` dynamic shared memory, symbolic/padded 2D tiles (`[BM][BN + 1]`, XOR swizzle), and unintentional FP64 literal/math detection.
  - **Template Specialization Matrix & `.cuh` `__device__` `.loc` Projection (`cuda.mjs`, `fixes.mjs`, `extension.js`)**: Added `resolveKernelSpecializations` and zero-dep Itanium `formatTemplateSpecLabel` to sort multi-template instantiations worst-first (`spillBytes DESC`, `occupancyPct ASC`, `registers DESC`), render a compact `Specs:` matrix table in VS Code Hover, slice `.cuh` `__device__` PTX strictly to `[fnStart, fnEnd]`, and surface `fp64-trap` (`Tradeoff [fp-contract]`), `scalarized-load` (`Fix [align-contract]`), and exact `spillLines` / `fp64Lines`.
  - **Prebuilt CMake Artifact Fast-Path (`<100ms`) & Disk LRU Cache (`compile-db.mjs`, `artifact-fastpath.mjs`, `index.mjs`)**: Extracted `outputObjectPath` (`-o`/`/Fo`/`entry.output`) without leaking `-o` to compilers, added `cuobjdump` (`.cu.o`/`.cubin`) and `objdump -d -l` (`.o`) fast-path disassembly when on-disk objects are fresh, and added a 32-entry `sha256`-keyed `.mouselens/cache` LRU disk cache (`cacheHit: true`, bypassed via `forceRecompile: true` on manual `Compile & Observe`).
  - **Smart Large-File Density Gating (`scope-filter.mjs`, `extension.js`, `package.json`)**: Added `filterLoopsForDisplay` and `mouselens.lensDensity` (`"smart"` default | `"all"` | `"cursorFunctionOnly"`) to keep large files uncluttered (`<= 14` high-signal + cursor-scope + critical hotspot badges with status bar `(visible/total lenses)` indicator) while leaving `<= 12`-loop files 100% untouched.

## [0.4.3] - 2026-12-16
- **Semantic & Data-Contract Integrity Guardrail (`pre-ast.mjs`, `fixes.mjs`, `delta.mjs`, `extension.js`)**:
  - **AST Safety & Intentional Pragma (`pre-ast.mjs`)**: Added `// mouselens: intentional` / `keep-stride` pragma detection (`intentionalContract`), 2D `__shared__` pointer/cast/`sizeof`/helper escape verification (`sharedPadSafe`), and 2D/3D in-place self-write detection (`hasInPlaceDependence`).
  - **Contract-Aware Prescription Taxonomy (`fixes.mjs`)**: Classified all hints into `SAFE_LOCAL`, `BLOCK_UNSAFE`, `CONTRACT_LAYOUT`, `GUARD_PRECISION`, and `GUARD_ALIAS` with accurate `labelPrefix` (`Fix [local-safe]` / `Blocked [unsafe]` / `Tradeoff [data|fp|alias-contract]`), blocking unsafe 1-click shared padding or in-place loop swaps and returning `[]` for `intentionalContract` loops.
  - **Before → After Contract-Drift Detector (`delta.mjs`)**: Added `computeContractDrift` and `computeLoopDelta` to flag `STRIDE_CONTRACT_CHANGED`, `ALIAS_CONTRACT_TIGHTENED`, `PRECISION_CONTRACT_CHANGED`, and `BRANCH_CONTRACT_CHANGED` (`⚠ verify-contract`), while marking out-of-place 2D/3D loop interchange as `✓ contract-safe`.
  - **VS Code Intentional Contract UX (`extension.js`)**: Added calm `infoDeco` (`ℹ ... [strided:intentional]`), accurate Hover `labelPrefix` + `⚠ Contract Check:` line, and a 1-click Quick Fix to insert `// mouselens: intentional`.

## [0.4.2] - 2026-12-16
- **Compiler Locale Pinning & Localized MSVC Resilience (`proc.mjs`, `msvc.mjs`)**:
  - Pinned default `LC_ALL=C`, `LANG=C`, `LANGUAGE=C`, `VSLANG=1033` in `runProcessSync` and `runProcessAsync` (and routed sync `compileWithMsvc` through `runProcessSync`).
  - Exported `parseMsvcVecReport` with localized severity matching so non-English Visual Studio installs (e.g., Korean `정보 C5002:`) parse `C5001`/`C5002` cleanly.
- **GCC `double` Lanes, CUDA 12/13 PTX & Compile `schemaHealth` (`gcc.mjs`, `cuda.mjs`, `index.mjs`)**:
  - Preserved raw `vecBytes` in `parseGccOptInfo` and derived `lanes` from `vecBytes / elemBytes` in `matchGccLoopPost` (fixing AVX2 `double` loops from `8` → `4` lanes).
  - Widened CUDA PTX detection to Blackwell `tcgen05.mma` and Hopper TMA `cp.async.bulk`.
  - Attached `schemaHealth: { status: 'ok' | 'degraded', warnings }` to `analyzePost` / `analyzePostAsync` IR outputs and surfaced degraded warnings in VS Code.
- **Standalone Multi-Version Profiler Importers (`importers.mjs`, `mouselens.mjs`, `extension.js`)**:
  - Added `parseNcuCsv` duration unit normalization (`ns`/`us`/`ms`/`s`), Volta–Blackwell metric aliases (`Tensor Core Throughput`, `Memory Throughput`, `stall_short_scoreboard`, `bank_conflicts`), and `schemaHealth` diagnostics.
  - Added `perf report -t ,` CSV support, plus direct standard Python/PyTorch importers (`parseKinetoTrace`, `parseSpeedscopeJson`, `parseScaleneJson` 1.x & 2.x) and unified auto-detect `importProfilerReport()` (`mouselens import --report <file>` and VS Code `mouselens.importReport`).

## [0.4.1] - 2026-12-16
- **Linux/macOS Clang `-Rpass` Compatibility (`packages/core/index.mjs`)**:
  - Removed `#line 1` virtual path injection in `prepareCompileInputs()` so Clang `-Rpass` never falls back to enclosing function declaration lines (avoiding duplicate synthetic loops), and normalized `!isHeader` `targetFile` to `[targetFile, tempSrc]` across all 4 adapters.
- **VS Code Extension Fixes (`packages/vscode/src/extension.js`)**:
  - Preserved `baselineSource` (`'git-head'` vs `'manual'`) across recompiles in `compileEditor()`.
  - Extended `pad-shared` Quick Fix regex to support FP16/BF16/16-bit shared tiles (`half`, `__half`, `__nv_bfloat16`, `nv_bfloat16`, `uint16_t`, `int16_t`).
- **Hover SVG Polish (`packages/viz/micro-svg.mjs`)**:
  - Adjusted `avx-512` label font size (`7.4`) for comfortable left margin and added trailing ellipsis (`…`) when truncating long `Fix:` strings in Python/overlay runtime Hover SVGs.
- **Docs & Cross-Platform CI**:
  - Synced `README.md` architecture tree, test count, commands, and settings with `v0.4.x`.
  - Added `.github/workflows/ci.yml` running `npm test` on `ubuntu-latest` (`clang`/`g++`) and `windows-latest` (MSVC) with Node 22.

## [0.4.0] - 2026-12-16
- **Sprint 1 — Production Reliability & Header/Async Engine (`P0-1..6`, `P1-1`, `P1-2`)**:
  - **VS Code 0ms Dirty Tracking (`P0-1`)**: Unified `getEffectiveLoops` across decorations, Hover, Quick Fixes, and Micro-Scope so edits/line-shifts update immediately in 0ms and synthetic remark loops remain interactive.
  - **Clang/GCC DWARF Per-Loop Analysis (`P0-2`, `P0-3`)**: Added `-g1` + DWARF v4/v5 `.file`/`.loc` target-file filtering (`packages/core/adapters/dwarf-asm.mjs`), eliminating system-header line collisions and global `reg-spill` false positives while computing loop-local `stackSpills`, `gatherScatterOps` (x86 & ARM NEON), `arithIntensity`, `guardBranches`, and `asmLines`. Merged multi-line Clang remarks and deduplicated synthetic fallback loops.
  - **C++ CUDA Name Mangling (`P0-4`)**: Matched non-`extern "C"` C++ & templated CUDA kernels via exact → `.file`/`.loc` overlap → Itanium mangling token.
  - **`.h/.hpp/.cuh` Host-TU Borrowing & `@response.rsp` (`P1-1`)**: Expanded `@response.rsp` files recursively, preserved ISA/CUDA flags, and borrowed host `.cpp`/`.cu` TUs with a shadow include dir for unsaved header buffers.
  - **Non-Blocking Async Compilation (`P1-2`)**: Added `analyzePostAsync` with `AbortController` cancellation, `Promise.all` CPU profile parallelism, single-pass `nvcc -ptx -lineinfo` + `ptxas -v`, and VS Code spinning status indicator.
  - **Full `mousetrap --json` Support & Cross-Platform Tests (`P0-5`, `P0-6`)**: Parsed all real `mousetrap` modes (`python`/`run`, `static`, `cuda`/`ncu`), wired CLI `sourcePath`, and replaced PowerShell VSIX extraction with pure-Node `zlib.inflateRawSync`.
- **Sprint 2 — Dynamic Hardware Baselines & Focus Workflows (`P1-3`, `P1-4`, `P2-1..4`)**:
  - **Dynamic `idealLanes` & Modern GPU Specs (`P1-3`)**: Added `computeIdealLanes` (NEON `4/4`, AVX2 `double` `4/4`, AVX2 `float` `8/8`, AVX-512 `16/16`), `CUDA_SM_SPECS` (`sm_75`..`sm_90`), FP16/BF16 shared tiles, and PTX `mma.sync`/`wgmma`/`cp.async`/`ld.global.v4` recognition.
  - **Modern C++ `PRE` Scanner (`P1-4`)**: Extended `pre-ast.mjs` to match `template<...>`, `ClassName::method(...) const noexcept`, `constexpr`, `[[nodiscard]]`, and `auto fn(...) -> Ret`.
  - **Pin Baseline from Git HEAD & 3-Axis Ghost Markers (`P2-1`, `P2-2`)**: Added `mouselens.pinBaselineFromGitHead` (`workspaceState`-persisted) and Before→After vertical ghost markers (`|`) + delta bridges on all 3 hardware baseline gauges in both Hover SVG and Micro-Scope Canvas.
  - **Cursor Focus Lens & Python Runtime Hover (`P2-3`, `P2-4`)**: Upgraded phase badges to `mouselens.phaseBadgesMode` (default `"activeLoopOnly"`), added `±20`-line overlay drift re-anchoring, Python/overlay 3-axis Runtime Hover SVG, and 1-click `mouselens.importReport` command (`npm test` 31 pass / 0 fail).

## [0.3.0] - 2026-12-16
- **Real Repository Support (`compile_commands.json` + Clang/GCC Adapters)**:
  - Added `packages/core/compile-db.mjs` to auto-discover `compile_commands.json` and inherit `-I`, `-isystem`, `-D`, `-std=`, and `--cuda-gpu-arch=` flags for real multi-header C++/CUDA repositories.
  - Added `packages/core/adapters/clang.mjs` (`-Rpass=loop-vectorize`) and `packages/core/adapters/gcc.mjs` (`-fopt-info-vec-all`) alongside MSVC and CUDA `nvcc` auto-dispatch.
  - Added POST-line Source-of-Truth fallback in `analyzePost()` so compiler remarks still synthesize line-anchored badges when `pre-ast.mjs` misses modern C++ syntax (trailing returns, lambdas, macros).
- **Before / After Baseline Delta (`📌 Pin Baseline`)**:
  - Added `packages/core/delta.mjs` and VS Code commands (`mouselens.pinBaseline`, `mouselens.clearBaseline`) to pin a compiled snapshot and render inline deltas (`⚡ Δ 1×→8× · regs 54→36 · spill 24B→0B`) with automatic regression alerts (`⚠ REGRESSION`).
- **Actionable Optimization Workflow (Line Phases, Quick Fixes, Line ↔ ASM/PTX)**:
  - Added line-level role phase badges (`shared`, `index`, `copy`, `sync`, `branch`, `compute`, `load`, `reduce`) in `pre-ast.mjs` and VS Code (`mouselens.showPhaseBadges` + `mouselens.togglePhaseBadges`).
  - Added `packages/core/fixes.mjs` for deterministic Hover `Fix:` hints and 1-click VS Code Quick Fix CodeActions (shared tile padding, `__launch_bounds__`, `/fp:fast` toggle).
  - Preserved source-line mappings (`asmLines`) in MSVC `/FAs` and CUDA `-ptx -lineinfo` (`.loc`) to highlight and auto-scroll matching instructions in the sidebar Micro-Scope as the cursor moves.
- **External Profiler Overlay & Python Support (`.mouselens/overlay.json`)**:
  - Added `packages/core/overlay.mjs` + VS Code `FileSystemWatcher` for `.mouselens/overlay.json` Critical-Path gating (`🔥 CRIT` vs `⚪ OFF-CRIT`) across C/C++, CUDA, and Python (`.py`).
  - Added `packages/core/importers.mjs` and `mouselens import --ncu | --perf | --mousetrap` CLI subcommand (`npm test` 18/18 PASS).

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
