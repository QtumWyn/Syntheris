# Syntheris | Kernel Performance Observatory

Lesson 27.5C–D companion to the earlier Performance Observatory. This bundle does **not** replace `baseline_comparison.jl`, model code, original TOML records, the previous `PerformanceObservatory.jl`, or its dashboard. It expects the developer's tested 27.5B `baseline_comparison.jl` in the same directory.

## Installation

Extract the bundle into the Syntheris repository root. It contains only the new research tooling, one baseline registry, this README, and a separate regression test file. Check `git diff` before accepting changes to any previously populated research files. Keep the original `kernel_history/` records unchanged. The bundle was prepared using the shared historical archive and TOML records, not the current local checkout.

## Tests and dashboard

From the repository root:

```bash
julia --project=core/SyntherisML research/performance/tests/baseline_comparison.jl
julia --project=core/SyntherisML research/performance/tests/kernel_infrastructure.jl
julia --project=core/SyntherisML research/performance/compare_benchmarks.jl export
xdg-open research/performance/dashboard/kernels.html
```

The companion dashboard and `kernel_trials.csv` are separate from `dashboard/index.html` and its earlier CPU/GPU CSVs. Filter on `029 dimension_first Float32`, `026`, `embedding_scatter`, etc. To link from the existing dashboard, add a link to `kernels.html` in the *current* dashboard template, if desired. The previous template is not replaced because only an older snapshot was available.

## Compare historical records

```bash
P=research/performance
julia --project=core/SyntherisML "$P/compare_benchmarks.jl" compare \
  "$P/kernel_history/20261202-232850-embedding-layout-026.toml" \
  "$P/kernel_history/20261202-233635-embedding-layout-026.toml"
```

Only same-experiment, same-operation, same-implementation, matching recorded workload identities are compared. It is not meaningful to automatically compare unrelated experiments solely because they have the same batch size. Missing or additional trials produce an inconclusive coverage result. Duplicate identities and unknown schemas are rejected; add a deliberate schema adapter for a new experiment instead of silently guessing. All historic metric field aliases are normalized in memory; no source file is rewritten. Older records with insufficient metadata are marked inconclusive. For non-BLAS gather/scatter/softmax kernels, BLAS configuration is not required. The comparison is based on recorded metadata; identical CPU microarchitecture strings do not prove the same physical host or core placement. The protocol's implicit parameters must remain fixed when re-running an experiment. New protocols should record learning rate, input seeds, warmup, hardware, and evaluation count explicitly and use distinct IDs when the workload changes.

## Registered ZERO HEAP baseline

Experiment 029 is registered by relative path and SHA-256 of the actual uploaded file. Eight `preallocated` configurations are selected. Original three-sample timings are advisory. The gate does not declare timing pass at the default minimum of ten samples. Re-run the original Experiment 029 script to produce a same-protocol candidate, then use:

```bash
julia --project=core/SyntherisML research/performance/compare_benchmarks.jl \
  gate zero_heap_ascension_029 research/performance/kernel_history/CANDIDATE-029.toml --allocation-only
```

Replace `CANDIDATE-029.toml` with the actual new filename. `--allocation-only` makes timing advisory, not passed. Exit codes: 0 pass, 1 regression, 2 inconclusive or invalid input. Known regressions take priority over incompleteness; incomparable rows are not silently passed. Full timing comparisons require sufficient samples and compatible metadata. This is threshold screening, not a statistical significance test. The original 029 tree was dirty; its exact working-tree state is not reconstructed by the Git revision alone.

For a smoke test, compare the registered file to itself with `--allocation-only`. A full gate with the same file must be inconclusive because it only contains three samples per trial. A SHA mismatch indicates the file differs from the uploaded baseline; verify before deliberately updating the registry. Never edit original data just to satisfy a gate.

## Investigate the FP64 timing anomaly

```bash
OPENBLAS_NUM_THREADS=8 julia --threads=1 --project=core/SyntherisML \
  research/performance/timing_forensics.jl 10 100 8
```

Arguments: paired rounds, epochs per session, BLAS threads. Use `2 3 8` first for a quick smoke test. Eight precision/layout/shuffle cases, two drivers each, repeated per round. Driver pairs are adjacent with alternating first driver; case ordering is randomized across rounds. Parameter copies, RNG warmup and workspace allocation are outside timing. Each sample is checked against its expected history and final parameters. Both precisions start from identical FP32 values cast to the respective precision. This differs from the original 029 initialization protocol, and measurement uses `Base.@timed`, not BenchmarkTools. Results are therefore written separately under `timing_forensics/`, with raw timings, Julia-managed allocated bytes, GC times, ordering, seeds, metadata and paired speedup summaries. No automatic full gate treats these as 029 measurements. `@timed` statistics are diagnostic; strict allocation tests remain the authoritative ZERO HEAP guard.

If timings vary, repeat on a quiet system and examine placement, power/thermal state, frequency and BLAS thread scaling. No CPU affinity is enforced by this harness. An interleaved comparison is better evidence than a fixed-order three-sample trial, but does not by itself identify the underlying cause.

## Validation status

The research bundle was constructed from the shared records and reviewed against their schemas. Julia is not installed in the artifact-building environment. The Julia regression suite and timing harness therefore require local execution; no new benchmark timings or passing runtime assertions are claimed. The current local repository was not modified.
