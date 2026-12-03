# Syntheris GPU crossover, Experiment 002

> November 30, 2026. User-reported, first GPU forward-pass scaling experiment. **Not rerun by the Observatory packaging process.**

## Reproduction context

| Field | Recorded value |
| --- | --- |
| Script | `research/experiments/gpu_crossover_002.jl` |
| Computation | `Z = W * H .+ reshape(bias, :, 1)` |
| Precision | Float32 input arrays (GPU math mode not logged) |
| GPU | NVIDIA GeForce RTX 5070 |
| CPU | Intel Core Ultra 7 265KF |
| Julia | 1.12.6, 1 Julia thread |
| CPU BLAS threads | **10** |
| Benchmark samples | 20 per device and configuration; one evaluation per sample |
| GPU timing | Synchronized host-observed latency; kernel launch + bias + synchronization |
| GPU data | Already device-resident; host-to-device and device-to-host transfers excluded |
| Numerical correctness | **15 / 15 parity assertions passed** |
| Commit SHA | Unknown; record once available |
| CUDA runtime/driver/math mode | Not present in supplied run output |

## User-reported measurements

Each workload denotes vocabulary/output width **V**, input embedding dimension **D**, and batch size **B**. Timings are medians rounded as printed by the experiment.

| V × D × B | CPU time (μs) | GPU time (μs) | Reported GPU speedup | Estimated GPU GFLOP/s | Max absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 × 2 × 4 | 0.2 | 23.0 | 0.008× | 0.002 | 0.00000003 |
| 65 × 16 × 256 | 13.4 | 28.2 | 0.474× | 18.879 | 0.00000286 |
| 512 × 128 × 256 | 314.8 | 27.4 | **11.480×** | 1,223.565 | 0.00002289 |
| 2,048 × 256 × 512 | 3,054.5 | 60.4 | **50.550×** | 8,884.840 | 0.00004959 |
| 4,096 × 512 × 1,024 | 13,822.0 | 411.5 | **33.589×** | 10,437.256 | 0.00013733 |

*Reported ratios and throughput are preserved as printed. Recalculations from rounded displayed median times can differ slightly. Estimated GFLOP/s includes a `2×V×D×B` multiply-add count and the host-observed timing denominator; these figures are not hardware performance counters.*

## Conclusions and limitations

- **First tested GPU win:** V=512, D=128, B=256 at a reported 11.48× GPU speedup. The exact crossover occurs somewhere between tested workloads and was not measured precisely; two dimensions increased at once.
- **Largest reported GPU advantage:** 50.55× at V=2,048, D=256, B=512.
- **Highest estimated GPU arithmetic throughput:** 10.437 TFLOP/s at V=4,096, D=512, B=1,024. This does not establish FP32 CUDA-core throughput or rule out Tensor Core / TF32 operation.
- The tiny model is CPU-faster due to the fixed cost of launching and synchronizing GPU work.
- The comparisons are **GPU-resident forward passes**, not complete training, full inference latency, or batches that include host/device transfers.
- Tests establish numerical agreement within the experiment's thresholds, not bit-identical outputs.

## Next experiments

1. Build GPU-resident column-wise softmax and logit gradients without scalar CPU indexing, and verify against `SyntherisML.batch_logit_gradients`.
2. Compute batched output-weight, bias, and embedding gradients on the GPU; handle duplicate input IDs without corrupting embedding gradients.
3. Benchmark host/device transfer time separately, along with synchronized end-to-end GPU-training throughput.
4. Inspect PTX and SASS only after profiling identifies kernels where custom code can plausibly beat library implementations.

## Observatory links

- Machine-readable record: `research/performance/gpu_history/20261130-gpu-crossover-002.toml`
- Generated dashboard: `research/performance/dashboard/index.html`
- Exported GPU CSV: `research/performance/dashboard/gpu_forward.csv`
