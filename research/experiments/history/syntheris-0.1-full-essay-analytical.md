# Syntheris-0.1 — Full Essay Analytical Training, Experiment 001

> Generated automatically from **actual experiment output** on 2026-11-25T14:40:27.275.

## Reproducibility

| Field | Value |
| --- | --- |
| Model | Syntheris-0.1 (character-level neural bigram) |
| Corpus ID | `physics/galactic_evolution.txt` |
| Corpus SHA-256 | `0344a821fe7307bbe95fd67d34da861d37426530b24ba2d6cc319ee2986a494e` |
| Corpus characters / bytes | 7176 / 7199 |
| Training pairs | 7175 |
| Vocabulary size | 65 |
| Embedding width | 16 |
| Parameters | 2145 |
| Julia version | 1.12.6 |
| Julia threads | 1 |
| Git revision | `191a5462f1f6061e0494de6a27aaa907790eb3fc` |
| Optimizer | Online SGD, analytical gradients |
| Epochs | 5 |
| Learning rate | 0.01 |
| Initialization seed | 42 (Julia global RNG) |
| Sampling seed | 43 (`MersenneTwister`) |
| Prompt/starting character | `'W'` |
| Generated *new* characters | 200 |
| Dataset split | **Training corpus only; no held-out validation/test** |

## Measured training results

- Initial fixed-parameter corpus cross-entropy: **9.50353158153308** nats/character
- Final fixed-parameter corpus cross-entropy: **2.5123997273926952** nats/character
- Analytical training duration: **0.148335867** seconds (excludes warmup, evaluation and generation)
- Measured training examples per second: **241849.80157226571**

| Epoch | Mean online pre-update loss (nats/character) |
| ---: | ---: |
| 1 | 3.8905935669609892 |
| 2 | 2.789433481635117 |
| 3 | 2.6584583462239975 |
| 4 | 2.5882970446078204 |
| 5 | 2.5419180762393965 |

## First generation on the full essay (unedited)

````text
Whe theo the Thasthennuticthe owe The nder s tenreng pemto aland octh trje or muntiveanodingyo indy ave then laticr. sur2nbly s. inginsblod&;e  (;ers the tourted thenin. t sind the the Co aly & eathend
````

## Historical comparison: First statistical bigram (abstract)

````text
Whinje
torm el-f thest nifof stheve.
ond
thes f tifitheve Eve a trest g be l paroe. o gaieconde sel. conaram?
ct, okeve obed iese pr att f gexples ts ing ccucow an mofont geracthed
gers owirion, er tho
````

## Historical comparison: First neural bigram (abstract)

````text
WE cther thif e, terervuqhogaWhy a, ienbot)E tans, m olgjr E bhe laun uthecor iy upy fir.rThwmThecΛ
-ul rcor hesiMs erup)benxipereCns.tens iroD, anpucteo putowDs theron at onde?y o
the .m Tgng aldineom
````

## Interpretation and limitations

- This experiment uses a **larger training corpus and analytical training**, but **the same neural bigram architecture family** as the first neural generation.
- Initial/final corpus loss evaluates a fixed set of parameters over the **training data**. Online epoch losses are averages over parameter states that change during each epoch.
- No held-out data was used, so these numbers do not establish generalization.
- The three generation samples used different corpora and potentially different random states; do not interpret visual coherence alone as a controlled model-quality comparison.
- The original statistical generation was not seeded in the historical record; the samples above are preserved verbatim for historical context.
- Raw dataset files and previous history reports were not modified by this script.
