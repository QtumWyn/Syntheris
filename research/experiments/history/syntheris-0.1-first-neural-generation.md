# Syntheris-0.1: First Neural Generation

- Date: 2026-11-20T17:07:32.412
- Julia version: 1.12.6
- Architecture: Neural character-level bigram
- Corpus: `/home/qtummechanic/Syntheris/research/experiments/first_bigram.jl`
- Vocabulary size: 45
- Embedding dimension: 16
- Parameter count: 1485
- Training examples: 1087
- Epochs: 5
- Learning rate: 0.01
- Optimizer: Online SGD
- Initialization seed: 42
- Sampling seed: 43
- Start character: `'W'`
- New tokens: 200

## Training Results

- Initial corpus loss: 9.629697307491917
- Final corpus loss: 2.7264271493120376
- Evaluation set: Training corpus (no held-out validation)

| Epoch | Mean online training loss |
|---|---:|
| 1 | 6.2395745426992155 |
| 2 | 3.8763946523991 |
| 3 | 3.286030054750416 |
| 4 | 3.0155338326395382 |
| 5 | 2.856427576307211 |

## First Neural Generation

````text
WE cther thif e, terervuqhogaWhy a, ienbot)E tans, m olgjr E bhe laun uthecor iy upy fir.rThwmThecΛ
-ul rcor hesiMs erup)benxipereCns.tens iroD, anpucteo putowDs theron at onde?y o
the .m Tgng aldineom
````

## Original Statistical Bigram Generation

````text
Whinje
torm el-f thest nifof stheve.
ond
thes f tifitheve Eve a trest g be l paroe. o gaieconde sel. conaram?
ct, okeve obed iese pr att f gexples ts ing ccucow an mofont geracthed
gers owirion, er tho
````

## Comparison Notes

- Both models use one-character context.
- Neural model learns embeddings, weights, and biases with SGD.
- Epoch losses are online pre-update averages; corpus losses use fixed parameters.
- Compare spelling patterns, word-like fragments, and next-character prediction loss.
- Validation loss and matched-seed sampling comparisons remain future work.
