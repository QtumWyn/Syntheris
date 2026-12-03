# Syntheris Performance Observatory 🦇

An offline, **Julia-first performance observatory** for Syntheris CPU training engines **and separately recorded GPU forward-pass experiments**. It stores experiment results as immutable TOML records, generates a standalone interactive dashboard and CSV, compares matched workloads, and includes a conservative regression gate. Historical records from the Syntheris development sessions are seeded as `origin = "user_reported"`. They are **not presented as newly rerun benchmarks**.

## Install

Copy `research/performance/` from this bundle into the corresponding directory of your Syntheris repository. No existing Syntheris source files or local measurements are modified. Keep history entries in Git; generated dashboard files can be ignored or committed as you prefer.

From the repository root:

```bash
# Generate offline dashboard and CSV from recorded historical sessions
julia research/performance/observatory.jl dashboard
xdg-open research/performance/dashboard/index.html

# Print all recorded sessions
julia research/performance/observatory.jl report

# Summarize the separate GPU forward-pass experiment track
julia research/performance/observatory.jl gpu

# Run a live same-session experiment against your *local* code,
# recording fresh BenchmarTools measurements as a new history TOML file
julia --project=core/SyntherisML research/performance/benchmark_training.jl --batches=1,8,32,128,256 --epochs=5 --samples=12

# Generate a refreshed dashboard incorporating the new session
julia research/performance/observatory.jl dashboard
```

The benchmark runner calls `SyntherisML.vectorized_batch_train_epochs!`, `SyntherisML.TrainingWorkspace`, and `SyntherisML.workspace_train_epochs!`. Your local Julia source must already implement these functions, as in Lesson 24; the public GitHub main branch may lag your local uncommitted code.

## Comparison and regression controls

```bash
julia research/performance/observatory.jl compare 20261130-workspace-vs-fused fused_vectorized 20261130-workspace-vs-fused workspace 256

# Compare future measured runs (must share workload, engine, batch size, CPU, OS,
# Julia version, and thread count). Unknown hardware => INCOMPARABLE, never PASS.
julia research/performance/observatory.jl gate RUN_BASELINE RUN_CANDIDATE workspace 256
```

The `compare` command shows an indicative ratio and warns on cross-session or unverified environment. `gate` is deliberately stricter: exit code `0` for PASS, `1` for regression, `2` for incomparable/missing data. Thresholds live in `thresholds.toml`. Do not set a baseline solely because one batch size has higher throughput: larger batches perform fewer optimizer steps and can exhibit worse final training-corpus loss.

## History schema (v1)

Each `history/*.toml` records a unique `run_id`, origin/provenance, date, fixed workload (model, dataset SHA-256, token pairs, vocabulary, dimensions, epochs, LR), environment (CPU, OS, Julia version, threads, Git commit), and per-engine/per-batch median elapsed milliseconds, allocated MiB, allocation count, final training-corpus loss, and parity status.

**Interpretation rules**: Benchmarks report example **presentations**, not learning convergence. Memory is total allocated bytes over the timed run, not peak resident memory. Historical CPU measurements are user-reported and should be confirmed on a pinned environment before building hard performance gates. No historical run includes a held-out validation set.

## Tests

```bash
julia research/performance/tests/runtests.jl
```

Designed to work with the Julia standard library (`TOML`, `Dates`, `Printf`) plus `BenchmarkTools` and the SyntherisML project for the live benchmark runner. No web server, npm, or CDN is needed to open the dashboard.

## Optional GPU/PTX measurements (schema extension)

The history loader preserves additional TOML keys in a `[[measurements]]` entry, and the dashboard exposes these as plot choices if any are present: `kernel_median_us`, `gpu_allocated_mib`, `registers_per_thread`, `shared_memory_bytes`, `achieved_occupancy_pct`, `dram_bandwidth_gbps`. Metadata such as `gpu_name`, `kernel_name`, `ptx_sha256`, and `sass_sha256` can also be recorded. These values are **not** populated or invented for CPU-only historical runs. A dedicated CUDA/PTX measurement runner remains a future Syntheris milestone.

## GPU forward-pass track (Experiment 002)

`gpu_history/20261130-gpu-crossover-002.toml` is a **separate** validated
schema for actual CPU/GPU forward-pass measurements. The five matrix workloads,
reported CPU/GPU timings, speedups, maximum absolute errors, and all 15 passed
numerical-parity assertions come from the user's November 30, 2026 terminal
output. These values have **not been rerun here**.

The Performance Observatory dashboard now has a dedicated **GPU crossover**
section, with paired logarithmic latency curves, speedup bars, full precision
readout and the first *tested* GPU win. The CPU-training charts are unchanged
and CPU example-throughput is never mixed with GPU forward-pass latency.

Environment: Julia 1.12.6, 1 Julia thread, **10 CPU BLAS threads**, RTX 5070,
Float32 arrays, 20 benchmark samples per processor/configuration. The matrices
were **already on device** when timed, and the GPU measurements include host
synchronization and launch overhead. No transfer timings, tensor-core math
mode, actual GPU kernel time, CUDA runtime version or commit hash were supplied;
these remain marked as unknown, not invented.

Regenerate the offline output and both CSV exports:

```bash
julia research/performance/observatory.jl dashboard
xdg-open research/performance/dashboard/index.html
```

The GPU record is exported to `research/performance/dashboard/gpu_forward.csv`.
`gpu_forward_crossover` data does **not** participate in CPU training
regression gates; a future GPU benchmark runner should have its own gates and
thresholds (including GPU power and numeric precision mode).

## New fused-workspace CPU baseline

`history/20261130-fused-workspace-final.toml` captures the user-reported
five-batch comparison following fusion: **24.256 ms** for 35,875 training-example
presentations at batch size 256, **0.33 MiB** allocated, **1,163** allocations,
and **1,479,021** example presentations/s. This is the currently measured
CPU-training throughput record at that batch size, but does not prove faster
convergence or better generalization.
