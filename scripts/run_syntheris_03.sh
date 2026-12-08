#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
JULIA="${JULIA:-julia}"
project=core/SyntherisML
smoke=false
for arg in "$@"; do
    if [[ "$arg" == --smoke ]]; then smoke=true; fi
done
# Full release gate includes all existing regression groups (including CUDA).
# Smoke runs the focused groups and never opens the held-out test split.
if $smoke; then
    JULIA_TEST_FAILFAST=true "$JULIA" --threads=1 --check-bounds=yes --project="$project" "$project/test/runtests.jl" rnn workspace training kernels evaluation
else
    JULIA_TEST_FAILFAST=true "$JULIA" --threads=1 --check-bounds=yes --project="$project" "$project/test/runtests.jl" all
fi
# Keep forced bounds-checking out of the benchmark and training executions.
"$JULIA" --threads=1 --project="$project" research/benchmarks/rnn_generation_038.jl
"$JULIA" --threads=1 --project="$project" research/experiments/rnn_wikitext_037.jl "$@"
