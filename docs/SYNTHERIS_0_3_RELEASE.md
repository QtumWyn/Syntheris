# Syntheris-0.3 | Release candidate

**Maximum intelligence. Minimum matter.**

This addition completes the proposed release workflow for the existing certified Julia vanilla RNN. It does not replace the trained kernels, corpus training driver, or evaluation engine.

## Existing evidence (reported by Wyn, before this kit)

- Experiment 035: 624/624 assertions; 24/24 allocation-free configurations and median wins; 2,880 samples. FP32 default training step median 926.409 µs. Maximum measured speedup 2.969×.
- Experiment 036A: 312/312 epoch assertions. 64-step epoch median 63.641 ms without clipping, 60.393 ms with strong clipping. Both paths independently measured at zero Julia allocated bytes. Strong clipping occurred on 64/64 steps; inactive on 0/64. Timing difference is not a causal clipping speedup.
- Experiment 036B: on separate 8,193-byte training and validation prefixes, ten epochs reduced validation loss from 5.567698 to 2.7201483800122617 (51.1441%); final validation BPB 3.9243445783258375, perplexity 15.182574868472758, accuracy 27.89%. Fixed training loss 2.440890; generalization gap about 0.279259. Validation still improved at the final measured epoch. This is prefix-level evidence, not full-corpus or held-out performance.
- Experiment 036C: evaluation processed all 8,192 or 8,189 prediction pairs, including the partial tail. Median 39.741 ms and 41.286 ms respectively. Both configurations independently measured zero allocated bytes. Partial-tail timings include a large outlier and are not a controlled comparison of tail overhead.

These measurements refer to the user's existing code, not the new release components. Zero heap means measured warmed Julia heap allocations; not zero memory usage or zero native-library allocations.

## New components

- `rnn_generate.jl`: recurrent stateful byte continuation, reusable inference buffers, deterministic greedy decoding at temperature 0, stable temperature sampling with an explicit RNG. Raw byte output is authoritative. Display conversion replaces malformed UTF-8; it does not constrain sampling to valid UTF-8. Prompt is consumed once, each continuation byte is fed back into the recurrent cell, and model/initial state are read-only. Empty prompts are rejected because there is no BOS token in the current vocabulary.
- `rnn_checkpoint.jl`: versioned `.s03` single-file checkpoints, TOML metadata, little-endian FP32/FP64 parameters, SHA-256 corruption detection. No arbitrary object deserialization, and no replacement of an existing checkpoint. The checksum is not an authenticity signature. A temporary file is published only after it has been written and closed; this is not a power-loss durability guarantee.
- `rnn_release_03.jl`: regression coverage for greedy continuation versus full-prefix recurrence, seeded sampling, tie behavior, alias validation, raw byte rendering, exact checkpoint round trips, and corruption rejection.
- Experiment 038: generation timing and independent allocation measurements. No allocation guarantee is asserted before local measurements.
- Experiment 037: default FP32 byte vocabulary 256, D32/H128/L128, seed 320, SGD 0.1, clipping 5.0, one Julia thread and one BLAS thread, fixed zero initial state per independent chunk. Ten epochs by default; optional early stopping via `--patience=3`. Separate complete validation evaluation, fixed-model training evaluation, online training statistics, checkpoint selection by lowest validation loss, best checkpoint reload and validation verification, one final held-out test evaluation, and deterministic generation samples. The test split never participates in training or model selection. Smoke mode uses only 8,193-byte train and validation prefixes for two epochs, with no test evaluation.

## Reproducibility

Run from the actual checkout. Preserve all prior work with a local commit before the full run; the driver records Git revision and dirty status but does not commit or tag anything. Dataset paths match the existing `datasets/raw/general/wikitext-2-raw-v1/` directory. The full run checks recorded byte counts (train 10,927,796; validation 1,145,547; test 1,289,123) and records SHA-256 of each loaded split. These checks do not independently establish source provenance or license compliance. Record upstream dataset revision and licensing before distributing a checkpoint.

Training uses 85,373 complete chunks per full epoch, omitting 51 next-byte pairs. Evaluation processes every pair. The sequence policy intentionally matches the prior baseline; no shuffling, cross-chunk state, batching, Adam, or architectural changes. A best-validation checkpoint is saved at epoch 0 and on every strictly improving epoch. Metrics are persisted after each epoch. Interrupted runs retain existing checkpoints and the latest complete record but automatic resume is not implemented.

```bash
# Optional short verification, separate output directory; never touches test split.
./scripts/run_syntheris_03.sh --smoke

# Full release gate, tests + generation benchmark + full training.
./scripts/run_syntheris_03.sh --epochs=10

# Optional early stopping, for a separately documented experiment.
./scripts/run_syntheris_03.sh --epochs=10 --patience=3
```

The full regression runner includes the existing CUDA group. GPU/runtime availability problems may block this gate; do not silently mark a skipped group as passed. Inspect the terminal and results file before tagging.

## Checkpoint inference

Start Julia from repository root: `julia --threads=1 --project=core/SyntherisML`.

```julia
using SyntherisML, Random, LinearAlgebra
BLAS.set_num_threads(1)
checkpoint = SyntherisML.rnn_load_checkpoint("path/to/epoch-010.s03")
p = checkpoint.parameters
T = eltype(p.embeddings)
h0 = zeros(T, size(p.recurrent_weights, 1))
prompt = collect(codeunits("The history of"))
bytes = SyntherisML.rnn_generate_bytes(p, prompt, h0, 256;
    rng=MersenneTwister(1), temperature=0.7)
println(repr(SyntherisML.rnn_display_bytes(vcat(prompt, bytes))))
```

Use the actual `best_checkpoint` in `results.toml`, not necessarily epoch 10. The inference output is raw continuation bytes; the prompt is not included in `bytes`.

## Release gates (pending local execution)

- [ ] Install against the current local checkout and inspect changes.
- [ ] All original and new regression tests pass.
- [ ] Record generation benchmark and independent allocation measurement; investigate unexpected allocations as a separate experiment rather than rewriting the certified engine prematurely.
- [ ] Complete smoke training and checkpoint roundtrip.
- [ ] Record immutable source revision, data provenance, and corpus fingerprints.
- [ ] Complete full WikiText-2 training, fixed train/validation metrics, validation-selected checkpoint, and one held-out test evaluation.
- [ ] Inspect `results.toml` (`status = "full-run-complete"`, `learning_gate = true`) and generation samples. Confirm loss and coverage; don't equate byte-level predictions with semantic intelligence.
- [ ] Archive results and best checkpoint. Update model catalog and roadmap with actual measured results, not predictions. Review then commit and tag `syntheris-0.3` locally if appropriate; publish only after provenance/licensing review.

The package version, existing project metadata, model catalog, tags and remote branches have intentionally been left unchanged. No Julia runtime was available in the release-kit authoring environment; the source and tests require local execution before they can be certified.
