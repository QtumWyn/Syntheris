# Syntheris-0.2: First Context-Aware Neural Language Model

> December 1, 2026. Historical record of user-reported experiments 016–019. Measurements and samples are from the supplied terminal output; experiments were not rerun while preparing this record.

## Architecture

Syntheris-0.2 is a character-level autoregressive feedforward language model (context MLP), not a Transformer or an instruction-following assistant. It uses zero-based token IDs, learned embeddings, a fixed sliding context, a tanh hidden layer, and categorical sampling from temperature-scaled logits.

| Parameter group | Shape | Parameters |
| --- | --- | ---: |
| Embeddings | 65 × 32 | 2,080 |
| Hidden weights | 128 × 256 | 32,768 |
| Hidden bias | 128 | 128 |
| Output weights | 65 × 128 | 8,320 |
| Output bias | 65 | 65 |
| Total | | **43,361** |

For vocabulary V, embedding width D, context C and hidden width F, parameter count is VD + FCD + F + VF + V. At FP32 the parameters occupy 169.379 KiB.

Forward pass: gather the C embeddings into H, compute Q = tanh(W1 H + b1), then Z = W2 Q + b2. Training minimizes mean next-character cross-entropy using manually derived gradients and in-place mini-batch SGD. Generation repeatedly samples a token and feeds it back into the last C positions. Context length is eight characters, not eight words.

## Experiment 016: Numerical backward verification

Script: `research/experiments/context_backward_016.jl`. Corpus: `physics/galactic_evolution.txt`. Initialization: MersenneTwister(42), FP32 normal weights scaled by 0.05, zero biases; batch size 4. Numerical derivatives: FP64, central differences, h=1e-5, sample seed 2026.

Initial loss: 4.17317474.

| Group | Gradient norm (FP32) | Samples | Max absolute error (FP64) | Max relative error |
| --- | ---: | ---: | ---: | ---: |
| Embeddings | 0.25234926 | 33 | 6.7393e-11 | 8.0715e-09 |
| Hidden weights | 0.23904721 | 33 | 6.1208e-11 | 1.3347e-07 |
| Hidden bias | 0.29644543 | 33 | 7.6151e-11 | 4.9823e-07 |
| Output weights | 0.22148301 | 33 | 6.6614e-11 | 1.0447e-06 |
| Output bias | 0.48429057 | 33 | 7.0230e-11 | 2.2608e-09 |

The initial numerical run exposed a missing division by batch size in both output parameter gradients (66 failures, factor of four). Correcting that normalization without changing the already-correct hidden and embedding paths yielded **26/26 integration and 171/171 numerical assertions**, including 165 derivative comparisons. This is sampled verification, not exhaustive proof.

## Experiment 017: First context-model learning

Script: `research/experiments/context_training_step_017.jl`. Same essay and initialization as 016; repeatedly train on the first four windows, 100 steps, learning rate 0.1, FP32.

| Metric | Initial | Final |
| --- | ---: | ---: |
| Fixed-batch loss | 4.17317474 | 0.01589847 |
| Perplexity | 64.921233 | 1.016026 |

Loss reduction: 99.6190%. All five parameter groups changed; embeddings absent from the batch remained unchanged. **28/28 assertions passed.** This demonstrates small-batch memorization, not held-out generalization.

## Experiment 018: First full corpus and held-out evaluation

Script: `research/experiments/context_corpus_training_018.jl`.

| Field | Value |
| --- | --- |
| Corpus | `physics/galactic_evolution.txt` |
| Characters | 7,176 |
| Train / validation tokens | 5,740 / 1,436 |
| Train / validation windows | 5,732 / 1,428 |
| Split | Contiguous 80/20 before window construction |
| Batch size / epochs / learning rate | 32 / 100 / 0.1 |
| Initialization / shuffle seeds | 42 / 2026 (MersenneTwister) |
| Updates / examples processed | 18,000 / 573,200 |
| Measured loop duration | 12.4524 s (includes evaluation) |
| Effective examples/s | 46,031.19 |

| Epoch | Training loss | Validation loss | Validation accuracy |
| ---: | ---: | ---: | ---: |
| 0 | 4.17279551 | 4.17293038 | 1.19% |
| 1 | 3.107037 | 3.104900 | 17.58% |
| 10 | 2.124499 | 2.342661 | 34.38% |
| 20 | 1.600582 | 2.266872 | 38.80% |
| 30 | 1.014270 | 2.379747 | 42.65% |
| 40 | 0.512325 | 2.717875 | 41.25% |
| 50 | 0.250921 | 3.029400 | 41.67% |
| 60 | 0.168932 | 3.296678 | 40.62% |
| 70 | 0.136693 | 3.483689 | 39.71% |
| 80 | 0.122799 | 3.640169 | 40.62% |
| 90 | 0.110785 | 3.753876 | 40.48% |
| 100 | 0.104011 | 3.835247 | 40.62% |

Best validation loss: **2.25777327 at epoch 21**. Final training accuracy 95.67%, validation accuracy 40.62%; final perplexities 1.109612 and 46.304867. Final generalization gap 3.73123624 nats/character. The run demonstrates strong overfitting after the validation optimum. No best-epoch checkpoint was saved. **34/34 assertions passed.**

## Experiment 019: First Shakespeare generation and checkpoint

| Field | Recorded value |
| --- | --- |
| Script | `research/experiments/context_shakespeare_019.jl` |
| Dataset | `general/tiny_shakespeare.txt` |
| SHA-256 | `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed` |
| Characters / bytes | 1,115,394 / 1,115,394 |
| Train / validation windows | 892,307 / 223,071 |
| Batch / evaluation batch | 256 / 2,048 |
| Epochs / learning rate | 30 / 0.1 |
| Initialization / training RNG | MersenneTwister(42) / MersenneTwister(2026) |
| Early stopping | Patience 5; did not trigger |
| Best epoch | 30 (minimum observed validation loss) |
| Sampling | 500 new characters; seeds 42 (temperature comparison), 2026 (prompt comparison) |
| Julia / threads / BLAS / Git revision | Not recorded in supplied run |
| Checkpoint | `artifacts/models/syntheris_0_2_shakespeare.jls` |
| Checkpoint size | 171.121 KiB |

### Measured results

| Metric | Initial | Best model |
| --- | ---: | ---: |
| Training loss | 4.173475 | 1.524746 |
| Validation loss | 4.173736 | 1.785655 |
| Training perplexity | 64.9407 | 4.5940 |
| Validation perplexity | 64.9577 | 5.9635 |
| Training accuracy | 1.63% | 54.46% |
| Validation accuracy | 1.67% | 48.60% |

Final generalization gap: 0.260909 nats/character.

| Epoch | Train loss | Validation loss | Validation accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 2.317857 | 2.344506 | 33.14% |
| 2 | 2.120911 | 2.163305 | 37.19% |
| 3 | 1.993145 | 2.063068 | 39.80% |
| 4 | 1.904761 | 2.000920 | 41.37% |
| 5 | 1.833715 | 1.952403 | 42.96% |
| 6 | 1.783103 | 1.925501 | 43.50% |
| 7 | 1.741532 | 1.900601 | 44.48% |
| 8 | 1.707638 | 1.877145 | 45.10% |
| 9 | 1.687316 | 1.872828 | 45.30% |
| 10 | 1.664397 | 1.859964 | 45.96% |
| 11 | 1.647204 | 1.847896 | 46.34% |
| 12 | 1.629293 | 1.838684 | 46.65% |
| 13 | 1.617215 | 1.831913 | 46.83% |
| 14 | 1.605458 | 1.825779 | 47.11% |
| 15 | 1.598822 | 1.822303 | 47.17% |
| 16 | 1.586060 | 1.815055 | 47.61% |
| 17 | 1.577969 | 1.810809 | 47.63% |
| 18 | 1.571986 | 1.806229 | 48.02% |
| 19 | 1.566922 | 1.806357 | 47.83% |
| 20 | 1.560311 | 1.803332 | 48.11% |
| 21 | 1.555415 | 1.799547 | 48.19% |
| 22 | 1.551221 | 1.799049 | 48.32% |
| 23 | 1.546147 | 1.793743 | 48.34% |
| 24 | 1.542762 | 1.794435 | 48.45% |
| 25 | 1.538620 | 1.792326 | 48.47% |
| 26 | 1.534646 | 1.790520 | 48.44% |
| 27 | 1.533030 | 1.789896 | 48.57% |
| 28 | 1.531174 | 1.792148 | 48.51% |
| 29 | 1.526182 | 1.787309 | 48.69% |
| 30 | 1.524746 | 1.785655 | 48.60% |

### Performance

| Metric | Measured |
| --- | ---: |
| Parameter updates | 104,580 |
| Examples processed | 26,769,210 |
| Training time | 171.4664 s |
| Evaluation time | 123.4279 s |
| Training-only examples/s | 156,119.24 |
| Training-only updates/s | 609.92 |
| End-to-end examples/s | 90,775.59 |

Timing excludes setup, checkpointing, and generation; compilation effects may remain despite warmup. Each example predicts one character.

### First Shakespeare generation (unedited, temperature 0.5)

```text
First Citizen:
The be call the strenger.

LEONTES:
And unto the commend die as the exturn to the earth, to the storbed to the one be here is the could me not.

ROMEO:
O shall shall be so be yourself and should be oldering and the both the world the crown,
Or storn'd that my heart it one to be thee.

GLOUCESTER:
That shall stands are the with the death,
Richard rest make me the here strass to the earlanged thee, the boys and for and the die armid in and me the charge thee he incour's dead.

KING RICHARD II:
The
```

The output demonstrates learned local spelling, speaker labels, punctuation and dialogue conventions. It does not demonstrate semantic comprehension or long-range narrative consistency. Lower temperatures produced repetitive phrases; higher temperatures produced more malformed words. Identical suffixes from different prompts are consistent with the finite context and matched sampling RNG.

### Verification and limitations

- **24/24 assertions passed**, including exact checkpoint parameter restoration and matched-seed generation parity.
- The full-corpus vocabulary exposes held-out character inventory, but windows do not cross the train/validation boundary.
- Validation was used for model selection; no independent test set was evaluated.
- The larger corpus run differs in domain, batch size and training schedule from 018, so the comparison is not a controlled data-scaling ablation.
- Julia Serialization is a trusted-local research format, not a portable or safe untrusted-input format.
- Context suite: 332 assertions confirmed before generation; generation tests subsequently reported green (25 additional assertions expected, exact total not printed).
- Release candidate operational; reusable checkpoint API, full package regression run and Git release tag are not confirmed.

## Historical lineage

See `syntheris-0.1-first-neural-generation.md` and `syntheris-0.1-full-essay-analytical.md`. The first statistical and neural generations used an abstract only; the later analytical bigram used the full essay. Experiment 020 is designed to record actual 0.2 essay continuations for qualitative comparison. Different corpus sizes, context lengths, optimization schedules and sampling settings prevent causal architecture-only comparisons.
