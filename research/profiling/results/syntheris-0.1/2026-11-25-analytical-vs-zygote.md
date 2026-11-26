# Syntheris-0.1 — Analytical vs. Zygote Backpropagation

> Recorded: 2026-11-25  
> Status: **Measured CPU microbenchmark**, not an end-to-end production throughput claim.

## Objective

Compare a hand-derived, analytical-gradient implementation against the original Zygote automatic-differentiation implementation for Syntheris-0.1, using the same neural bigram parameters and training examples.

## Environment and configuration

| Field | Value |
| --- | --- |
| Model | Syntheris-0.1, character-level neural bigram |
| Julia version | 1.12.6 (reported environment) |
| Hardware | Intel Core Ultra 7 265KF workstation |
| Julia threads | 1 |
| Vocabulary size | 45 |
| Embedding dimension | 16 |
| Trainable parameters | 1,485 = 45×16 embeddings + 45×16 output weights + 45 biases |
| Parameter dtype | `Float32` |
| Optimizer | SGD |
| Learning rate | `0.01f0` |
| Benchmark RNG | `MersenneTwister(42)` |
| Single-example input / target IDs | 3 / 19 |
| Full-loop input | 30 sampled input/target pairs, 2 epochs = **60 updates** |
| Timing tool | `BenchmarkTools.@btime`, `samples=10 evals=1` for epoch benchmark |
| Benchmark source | `research/profiling/benchmark_analytical.jl` |

The source text corpus is **not** used in these synthetic benchmarks. The original model weights are shared between the two gradient/training engines; their gradients and training updates passed numerical parity tests before benchmarking.

## Raw results

| Workload | Zygote time | Analytical time | Approx. speedup |
| --- | ---: | ---: | ---: |
| Gradient computation | 14.471 ms | 1.029 μs | **14,063×** |
| Complete training step | 26.049 ms | 2.093 μs | **12,446×** |
| 60-example, two-epoch training | 2.040 s | 157.429 μs | **12,958×** |

| Workload | Zygote allocations | Analytical allocations | Zygote bytes allocated | Analytical bytes allocated |
| --- | ---: | ---: | ---: | ---: |
| Gradient computation | 877 | 22 | 44.50 KiB | 7.34 KiB |
| Complete training step | 899 | 40 | 51.70 KiB | 14.44 KiB |
| 60-example, two-epoch training | 54,125 | 2,402 | 3.03 MiB | 866.33 KiB |

The 60-update measurement corresponds to ~29.4 training examples/s for the Zygote implementation and ~381,125 training examples/s for the analytical implementation **under this small benchmark**. Counted training examples are single character pairs, not batches.

### Exact recorded console output

```text
=== GRADIENT COMPUTATION ===

Zygote:
  14.471 ms (877 allocations: 44.50 KiB)

Analytical:
  1.029 μs (22 allocations: 7.34 KiB)

=== COMPLETE TRAINING STEP ===

Zygote:
  26.049 ms (899 allocations: 51.70 KiB)

Analytical:
  2.093 μs (40 allocations: 14.44 KiB)

=== MULTI-EPOCH TRAINING ===

Zygote epochs:
  2.040 s (54125 allocations: 3.03 MiB)

Analytical epochs:
  157.429 μs (2402 allocations: 866.33 KiB)
```

## Interpretation and limitations

1. This is a **measured speedup for this implementation and workload**, not a general statement about Zygote or manual differentiation.
2. The analytical bigram has simple closed-form gradients: softmax-cross-entropy logit gradient, an outer product for output weights, a matrix–vector product for the active embedding row, and the logit gradient as the bias gradient.
3. The Zygote profile showed substantial compiler, reflection, and specialization work. Profiling alone does **not** prove why that work recurs; investigate this independently before attributing the entire difference to automatic differentiation in general.
4. The results use a small, 45-character vocabulary and 16-dimensional embeddings. Scaling to MLPs, GRUs, or Transformers requires new benchmarks and may favor optimized automatic-differentiation frameworks.
5. BenchmarkTools's per-call results are not directly interchangeable with a production training pipeline's sustained throughput. Preserve parity tests, repeat measurements, and report warmup/configuration.
6. The current analytical implementation still allocates a mostly-zero full embedding gradient matrix per input token. A future sparse-row update can reduce this further.

## Next experiments

- [ ] Run a full-essay analytical training experiment using `datasets/raw/physics/galactic_evolution.txt`.
- [ ] Record per-epoch online loss, initial/final fixed-parameter corpus loss, actual generated text, dataset SHA-256, initialization and sampling seeds.
- [ ] Benchmark sparse embedding-row updates against the current dense-gradient implementation.
- [ ] Compare analytical CPU training, CUDA GPU training, and OpenVINO NPU **inference** where supported; do not assume equivalent workloads are supported on the NPU.
- [ ] Rerun the benchmarks on other model sizes, after verifying numerical parity and keeping test corpora disjoint.
