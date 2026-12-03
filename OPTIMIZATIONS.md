# Syntheris Performance Engineering Ledger

> Correctness first. Measure everything. Optimize without unmeasured sacrifices in model capability.

**Last updated:** 2026-12-02  
**Model:** Syntheris-0.2 (context MLP)  
**Current milestone:** ZERO HEAP — certified for the tested steady-state training configurations.

## 1. Purpose and engineering policy

This document records performance decisions, measured outcomes, numerical verification, limitations, and future investigations. `ROADMAP.md` tracks functionality; this ledger tracks computational efficiency. Raw benchmark records belong in `research/performance/kernel_history/`, benchmark programs in `research/benchmarks/`, and corpus experiments in `research/experiments/`.

- Keep a correct reference implementation alongside optimized implementations.
- Measure before changing code; isolate changes whenever practical.
- Preserve validation, numerical stability, and model capability. Document any intentional trade-off.
- Verify optimized kernels against references, independent finite differences, and regression tests where applicable.
- Report allocation count, allocated bytes, latency, throughput, and numerical error separately.
- Distinguish recurring allocation volume from peak memory, persistent storage, and native-library memory.
- Prefer Julia compiler specialization and efficient memory layouts before introducing native code. Use Rust or GPU/PTX kernels where measured evidence justifies them. Keep D focused on the production data pipeline.
- Record regressions and inconclusive results, not only successful optimizations.

## 2. Current model and benchmark environment

| Property | Value |
|---|---:|
| Architecture | Character-level context MLP |
| Vocabulary | 65 |
| Context length | 8 |
| Embedding dimension | 32 |
| Hidden units | 128 |
| Trainable parameters | 43,361 |
| FP32 parameter payload | 173,444 B |
| FP64 parameter payload | 346,888 B |

Final certification environment: Julia 1.13.4, BenchmarkTools 1.8.0, x86_64 Linux, Intel Arrow Lake-S, OpenBLAS ILP64, one Julia thread and eight BLAS threads. Earlier historical measurements used Julia 1.12.6 and/or ten BLAS threads; cross-run timings must not be treated as controlled comparisons.

## 3. Optimization history

### 3.1 Vectorized statistical bigram

An early vectorization experiment reduced reported allocation counts from 1,050,953 to 16,763 (98.4% fewer, approximately 62.7x lower). Workload, allocated bytes, timing and numerical equivalence were not retained in the available record. Treat this as a historical milestone rather than a reproducible benchmark.

### 3.2 Fused softmax and cross-entropy — Lesson 27.1

Combine stable softmax, mean cross-entropy and unnormalized logit gradients in a caller-provided buffer. Subtract each column maximum, compute exponentials, accumulate their sum, normalize, and subtract one at the target row. Batch normalization remains the responsibility of downstream gradient operations.

Key techniques: column-major traversal, in-place buffers, SIMD loops, inlining, FP64 accumulation of exponential sums, and a specialized finite-value scan. Splitting exponential evaluation and accumulation into separate loops proved useful for SIMD generation. A mixed reduction optimization initially failed seven of 354 tests; higher-precision accumulation restored all tests. This is an important example of rejecting a speed improvement that compromises correctness.

**Experiment 021B:** same-process comparison, FP32, median microseconds; all optimized cases reported zero Julia heap allocations.

| Vocabulary | Batch | Allocating | Buffered | Fused | vs allocating | vs buffered |
|---:|---:|---:|---:|---:|---:|---:|
| 65 | 32 | 23.033 | 15.205 | 3.864 | 5.961x | 3.935x |
| 65 | 256 | 125.468 | 120.054 | 31.036 | 4.043x | 3.868x |
| 256 | 512 | 752.706 | 809.479 | 244.212 | 3.082x | 3.315x |
| 4096 | 256 | 5953.840 | 6462.062 | 1270.694 | 4.686x | 5.085x |
| 32768 | 128 | 30178.894 | 26113.046 | 5227.045 | 5.774x | 4.996x |
| 65536 | 128 | 86215.097 | 51959.370 | 11372.339 | 7.581x | 4.569x |

FP64 optimized speedups over the allocating reference ranged from 2.037x to 5.243x. All 12 precision/shape combinations were allocation-free; 96/96 comparison assertions passed. Reported worst optimized absolute gradient errors were 3.072e-8 (FP32) and 1.110e-16 (FP64).

**Experiment 022:** model-level integration, FP32, ten BLAS threads.

| Operation | Reference median (us) | Fused median (us) | Speedup | Allocations before / after |
|---|---:|---:|---:|---:|
| Backward B32 | 197.563 | 164.148 | 1.204x | 75 / 52 |
| Training B32 | 252.622 | 206.075 | 1.226x | 89 / 66 |
| Backward B256 | 958.920 | 728.859 | 1.316x | 75 / 52 |
| Training B256 | 995.140 | 787.290 | 1.264x | 89 / 66 |

24/24 parity assertions passed. This demonstrated that a kernel-level optimization can improve the model-level path, although its full-model speedup is smaller than its isolated speedup.

### 3.3 Persistent computational workspaces — Lesson 27.2

`ContextWorkspace{T}` holds eleven reusable buffers: context features, hidden representations, logits, logit gradients, hidden gradients, context gradients, embedding gradients, hidden weight/bias gradients, and output weight/bias gradients. Active batches use only the required columns. The caller owns the workspace; concurrent training operations must not share mutable buffers without synchronization.

| Capacity | FP32 buffer payload | FP64 buffer payload |
|---:|---:|---:|
| 32 | 288,388 B | 576,776 B |
| 256 | 1,092,996 B | 2,185,992 B |

The persistent payload is not part of recurring allocation measurements. At capacity 256, model plus workspace FP32 payload is 1,266,440 B, excluding metadata, datasets and library memory.

**Experiment 023:** initial workspace integration, Julia 1.13.4, ten BLAS threads.

| Precision / batch | Training median before (us) | After (us) | Bytes before | After |
|---|---:|---:|---:|---:|
| FP32 / 32 | 369.056 | 332.262 | 381872 | 6336 |
| FP32 / 256 | 1263.402 | 931.760 | 1588784 | 6336 |
| FP64 / 32 | 401.387 | 341.544 | 761296 | 6336 |
| FP64 / 256 | 1460.911 | 1272.728 | 3175120 | 6336 |

54/54 parity assertions passed. The initial workspace reduced allocation volume dramatically, but increased training-step allocation count from 66 to 97. This motivated allocation forensics rather than assuming that in-place operations alone guarantee zero allocations.

### 3.4 Allocation forensics — Experiment 024

`Profile.Allocs` identified heterogeneous tuple iteration and boxed views in validation paths. Recursive specialization using `first` and `Base.tail` eliminated these allocations without dropping checks. The utilities in `src/kernels/validation.jl` include specialized alias traversal, pairwise alias checks and callable tuple traversal (`kernel_foreach`).

| Site | Initial allocations per training step | Final |
|---|---:|---:|
| Backward orchestration | 54 | 0 |
| Hidden parameter gradients | 23 | 0 |
| Hidden gradients | 4 | 0 |
| Hidden activations | 3 | 0 |
| Output logits | 3 | 0 |
| Output parameter gradients | 1 | 0 |
| Parameter update | 9 | 0 |
| Embedding gather, scatter-add, fused softmax | 0 | 0 |
| **Total** | **97** | **0** |

| Revision | Backward allocations | Training allocations | Training bytes |
|---|---:|---:|---:|
| Initial workspace | 88 | 97 | 6336 |
| Specialized orchestration | 34 | 43 | 3264 |
| Specialized primitives | 0 | 9 | 544 |
| Specialized parameter update | 0 | 0 | 0 |

Final Experiment 024: both allocation profiles were empty over ten warmed invocations. All 72 BLAS parity assertions passed. Dense FP32 B32 and B256 were allocation-free at each of six tested BLAS thread counts (1, 2, 4, 8, 10, 20).

Historical FP32 B256 recurring training allocation volume: 1,794,536 B (unfused) → 1,588,784 B (fused) → 6,336 B (workspace) → 3,264 B → 544 B → **0 B**. These are historical measurements, not one controlled benchmark across all revisions.

### 3.5 BLAS tuning

Eight threads produced the best B256 median training throughput in four Experiment 024 revisions. The final revision recorded 701.615 us per update (364,872 examples/s) with eight threads. B32 performance was comparatively insensitive to thread count. One earlier 20-thread trial showed a severe transient latency regression; its cause was not established.

Keep BLAS thread configuration at the application level. Eight threads are a provisional preference for this CPU and workload, not a universal default or proof of P-core affinity.

## 4. ZERO HEAP — final certification (Experiment 025)

**Status: CERTIFIED, 2026-12-02.**

All 48 configurations reported zero allocated bytes and zero Julia heap allocations in both warmed backward and training-step benchmarks. The matrix comprises two precisions, two workspace capacities, four active batch sizes per capacity, and three input layouts.

| Precision | Capacity | Active batches | Dense | Contiguous views | Shuffled views |
|---|---:|---|---:|---:|---:|
| FP32 | 32 | 32, 31, 7, 1 | 4/4 | 4/4 | 4/4 |
| FP32 | 256 | 256, 255, 7, 1 | 4/4 | 4/4 | 4/4 |
| FP64 | 32 | 32, 31, 7, 1 | 4/4 | 4/4 | 4/4 |
| FP64 | 256 | 256, 255, 7, 1 | 4/4 | 4/4 | 4/4 |

View cases include context and target view construction, but shuffled index preparation occurs outside single-step measurements. Each of the 96 single-step trials contains 100 timing samples.

### Numerical certification

| Check | Result |
|---|---:|
| Full bounds-checked regression suite | 2800/2800 |
| Experiment 024 parity | 72/72 |
| Experiment 025 assertions | 744/744 |
| FP32 maximum absolute gradient error | 2.9802322387695312e-8 |
| FP64 maximum absolute gradient error | 5.551115123125783e-17 |
| Maximum absolute loss error | 0.0 |
| Multi-epoch histories matching exactly | 4/4 |

The allocating and workspace implementations passed parameter-update parity within the configured tolerances. This supports numerical equivalence for the tested workload; it is not a universal proof for all inputs or architectures.

### Complete multi-epoch training

Synthetic dataset: 4,103 examples, three epochs, B256, 51 updates, 12,309 example evaluations, final batch of seven. Ten timing samples per trial. Both paths used the same eight-thread BLAS configuration; parameter reset and RNG construction were excluded from timing.

| Precision / mode | Reference median ms | Workspace median ms | Ref P95 ms | WS P95 ms | Speedup |
|---|---:|---:|---:|---:|---:|
| FP32 sequential | 38.553 | 36.895 | 51.670 | 39.270 | 1.045x |
| FP32 shuffled | 34.791 | 36.777 | 56.326 | 38.377 | 0.946x |
| FP64 sequential | 55.213 | 46.821 | 57.812 | 47.617 | 1.179x |
| FP64 shuffled | 53.949 | 45.857 | 56.736 | 47.944 | 1.176x |

| Precision / mode | Ref bytes | WS bytes | Ref allocations | WS allocations | Reduction in bytes |
|---|---:|---:|---:|---:|---:|
| FP32 sequential | 77009936 | 5792 | 2903 | 104 | 99.9925% |
| FP32 shuffled | 77025144 | 56352 | 2905 | 109 | 99.9268% |
| FP64 sequential | 153886760 | 5792 | 2912 | 104 | 99.9962% |
| FP64 shuffled | 153901968 | 56352 | 2914 | 109 | 99.9634% |

Workspace throughput was 333,624 / 334,697 examples/s for FP32 sequential / shuffled, and 262,895 / 268,420 for FP64. FP32 shuffled median latency regressed by approximately 5.7%, while P95 improved. Short fixed-order trials are insufficient to establish universal speedups. Remaining driver allocations are unprofiled; the sequential count of 104 (2 x 51 + 2) suggests per-batch bookkeeping, but this is a hypothesis, not an established cause.

## 5. Evidence and reproducibility

Records below are relative to `research/performance/kernel_history/`:

| Experiment | Record |
|---|---|
| 021A | `20261202-113431-softmax-baseline-021a.toml` |
| 021B | `20261202-134600-softmax-comparison-021b.toml` |
| 022 | `20261202-140220-softmax-model-integration-022.toml` |
| 023 | `20261202-220815-context-workspace-023.toml` |
| 024 (final) | `20261202-223831-allocation-forensics-024.toml` |
| 025 | `20261202-224702-zero-heap-certification-025.toml` |

Earlier records are listed from the project development history; their presence in the current checkout has not been independently checked. Experiment 025 reports a dirty working tree based on revision `4125a4ae169a34898a250f190b12d3b09082490d`. Record the final milestone commit separately after committing; do not rewrite historical benchmark provenance.

From repository root:

```bash
OPENBLAS_NUM_THREADS=8 julia --threads=1 \
    --project=core/SyntherisML \
    research/benchmarks/context_zero_heap_025.jl

julia --check-bounds=yes --project=core/SyntherisML \
    core/SyntherisML/test/runtests.jl
```

## 6. Scope of the zero-allocation guarantee

ZERO HEAP means no recurring Julia-managed heap allocations observed for the tested warmed single-step operations. It does not mean no memory usage, no compilation allocations, no native BLAS allocations, no GPU allocations, or an allocation-free entire multi-epoch driver. The certificate applies to Syntheris-0.2, the recorded types, shapes, software environment and tested input layouts. Revalidate after compiler, dependency, model-layout or kernel changes.

## 7. Future optimization investigations

- [ ] Add allocation regression guards for representative FP32/FP64 configurations.
- [ ] Lesson 27.3: evaluate embedding layout, cache locality, gather and scatter-add.
- [ ] Lesson 27.4: profile driver allocations and optimize batch construction and shuffling.
- [ ] Lesson 27.5: profile activation functions, cache behavior and SIMD utilization.
- [ ] Lesson 27.6: compare native Rust and other low-level kernels against Julia baselines.
- [ ] Run longer, interleaved benchmarks with recorded CPU affinity and thermal conditions where practical.
- [ ] Repeat real-corpus training and compare quality, throughput and memory against previous runs.
- [ ] Integrate machine-readable benchmark history into the Performance Observatory.
- [ ] Extend the same certification methodology to recurrent networks, attention, transformers and GPU kernels.

## 8. Template for future entries

```markdown
### Optimization title — YYYY-MM-DD

- Model / component:
- Hypothesis and measured bottleneck:
- Reference implementation:
- Change and rationale:
- Benchmark command / record:
- Environment and Git revision:
- Workload, precision, shapes, seeds:
- Median / P95 / throughput before and after:
- Allocated bytes / allocation count before and after:
- Persistent memory impact:
- Numerical parity and regression tests:
- Regressions, limitations and trade-offs:
- Decision: accepted / rejected / experimental
- Follow-up:
```

**Engineering principle:** an optimization is only as valuable as the evidence that it preserves correctness and improves the intended resource or performance metric.

## Experiment 026: Cache-Aware Embedding Gathering

**Date:** 2026-12-02  
**Codename:** Operation Contiguous  
**Status:** Experimental kernel verified

### Optimization

Compared token-first embedding storage `[V,D]` against dimension-first storage `[D,V]`, using ordinary and SIMD-annotated loops.

Dimension-first storage enables contiguous source reads and destination writes in Julia's column-major memory representation.

### Compiler investigation

The initial implementation exhibited token-dependent heap allocations caused by a boxed vocabulary-size capture in a validation closure.

A controlled experiment confirmed an allocation discontinuity at token IDs 511 and 512:

- Token 511: 2 allocations.
- Token 512: 2,050 allocations.
- Context tokens per invocation: 2,048.

Replacing the closure with an explicit validation loop eliminated the observed boxing overhead while retaining validation.

### Final benchmark results

| Vocabulary | Dimensions | Batch | FP32 speedup | FP64 speedup |
|---:|---:|---:|---:|---:|
| 65 | 32 | 32 | 5.711x | 2.719x |
| 65 | 32 | 256 | 4.270x | 2.249x |
| 4096 | 32 | 256 | 8.351x | 4.866x |
| 32768 | 32 | 256 | 10.841x | 7.976x |
| 32768 | 128 | 256 | 23.621x | 7.122x |
| 65536 | 256 | 256 | 15.168x | 18.035x |

Speedups compare dimension-first optimized gathering against the existing production kernel.

- Allocation-free benchmark trials: 60/60.
- Exact numerical parity assertions: 48/48.
- All embedding regression tests passed.
- Maximum observed gathering speedup: 23.621x.

### Native assembly verification

FP32 native assembly confirms:

- Elimination of the boxed vocabulary-size capture.
- Automatic vectorization of ordinary loops.
- Four-way unrolled 256-bit vector copies.
- Optimized vector-loop eligibility at embedding dimension 32.
- A 128-bit vectorized remainder loop.
- Scalar fallback paths.
- Retained token, dimension, and alias validation.
- No heap allocation calls on the inspected successful execution paths.

### Benchmark evidence

- `20261202-232850-embedding-layout-026.toml`
- `20261202-233635-embedding-layout-026.toml`

### Architectural decision

Prefer dimension-first embedding storage for subsequent architectural development, subject to scatter-add and complete training benchmarks.

### Limitations

These are isolated gathering-kernel measurements, not whole-model speedups. Benchmarks use repeated deterministic contexts and exclude layout conversion costs. The compiler annotations were evaluated together, so their individual effects have not been isolated. Hardware cache-miss measurements and FP64 assembly inspection remain outstanding.

The production embedding layout has not yet been migrated.