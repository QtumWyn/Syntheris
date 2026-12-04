# SyntherisML test suite

The original 2,286-line `runtests.jl` has been split into independently selectable test groups. All 75 active `@testset` blocks were copied verbatim (only their file locations and execution order by group changed). The one disabled `#=@testset "Split manifest integrity verification" ... end=#` block remains **disabled** in `test/data/splits.jl`. No tests or assertions were intentionally changed.

## Install

Unzip this archive into **`~/Syntheris/core/SyntherisML/`**, so the archive's `test/` directory replaces the old `test/` entrypoint and adds its subdirectories. Back up or commit your old `test/runtests.jl` first. The archive also contains `test/runtests.original.jl.bak` for reference; it is never executed by the dispatcher.

## Run tests

From the package root (`~/Syntheris/core/SyntherisML`):

```bash
# Fast iterative work on sparse operations only
julia --project=. test/runtests.jl sparse

# Two related groups
julia --project=. test/runtests.jl analytical sparse

# Dataset-related tests only
julia --project=. test/runtests.jl data

# All groups without Pkg test-environment setup
julia --project=. test/runtests.jl

# Standard package test run (all groups)
julia --project=. -e 'using Pkg; Pkg.test()'

# Pkg.test with selected groups
julia --project=. -e 'using Pkg; Pkg.test(; test_args=["sparse"])'
```

The direct `julia --project=. test/runtests.jl ...` route assumes `Test`, `TOML`, and `Random` are available in the active project. If the package declares test-only dependencies in `test/Project.toml`, use `Pkg.test(; test_args=...)` to ensure the test environment is prepared.

**RustRover / Flexible Julia:** Set the script path to the absolute path of `core/SyntherisML/test/runtests.jl`, working directory to the package root, and Project.toml to `core/SyntherisML/Project.toml`. Put `sparse` (or `analytical sparse`) under **program arguments**, not Julia arguments. Choose no arguments for all tests.

## Available groups

| Group | Test files |
| --- | --- |
| `smoke` | `smoke.jl` |
| `tokenizers` | `tokenizers/character.jl` |
| `bigram` | `models/bigram/bigram.jl`, `generation/bigram.jl` |
| `evaluation` | `evaluation/statistical.jl`, `evaluation/neural.jl` |
| `neural` | `models/bigram/neural_bigram.jl`, `models/automatic_gradients.jl` |
| `training` | `training/pairs.jl`, `training/experiments.jl`, `training/neural.jl` |
| `generation` | `generation/neural.jl` |
| `data` | `data/discovery.jl`, `data/manifests.jl`, `data/paths.jl`, `data/splits.jl` |
| `analytical` | `models/analytical.jl`, `training/analytical.jl` |
| `sparse` | `models/sparse.jl`, `training/sparse.jl` |

## Notes

- The dispatcher owns `using Test`, `using SyntherisML`, `using Random` and `using TOML`. Include the individual subfiles through `runtests.jl`, not as standalone scripts.
- Groups execute in the order listed in `TEST_GROUPS`; the testsets themselves remain unchanged within each file.
- Running `sparse` does not run `analytical` or `neural` tests. Run the full suite before a release or after cross-module changes.
- File splitting alone does not accelerate the complete suite. Selective groups avoid unrelated tests; cold-start compilation and package loading still take time.
- The previously commented split-manifest integrity test remains commented out. Enable it only when its implementation is ready and tests have been reviewed.
- A testset using `for` with `@test` may execute more assertions than the number of `@test` source occurrences. Reported totals may also vary as new tests are added.

## Verification of this refactor

- Source: uploaded `runtests.jl`, SHA-256 `2c7d128445747dfa7dbb78bc25b7fb2c6a146e54d417d049032d894ae7957b26`.
- 75 active named testsets; 1 preserved, intentionally disabled block.
- Every source testset was copied into exactly one subfile, byte-for-byte within each block.
- All 20 generated test files plus dispatcher are referenced; no orphan files.
- Julia is not installed in the packaging container, so these tests could not be executed here. Run the full suite on your workstation before deleting the backup.
