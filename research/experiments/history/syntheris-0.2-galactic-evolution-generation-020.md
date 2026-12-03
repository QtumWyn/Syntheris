# Syntheris-0.2: Galactic Evolution Generation, Experiment 020

> Generated from actual local experiment output on 2026-12-01T18:42:37.941.

## Reproducibility

| Field | Value |
| --- | --- |
| Corpus | `physics/galactic_evolution.txt` |
| SHA-256 | 0344a821fe7307bbe95fd67d34da861d37426530b24ba2d6cc319ee2986a494e |
| Characters / bytes | 7176 / 7199 |
| Julia / threads / BLAS threads | 1.12.6 / 1 / 10 |
| Git revision | 4125a4ae169a34898a250f190b12d3b09082490d |
| Working tree | Not recorded; revision alone does not prove clean source |
| Architecture | Context MLP, tanh, FP32 |
| Vocabulary / C / D / F | 65 / 8 / 32 / 128 |
| Parameters | 43361 |
| Train / validation examples | 5732 / 1428 |
| Split | Contiguous 80/20 before window construction; full-corpus vocabulary |
| Batch / learning rate | 32 / 0.1 |
| Epoch limit / patience | 100 / 5 |
| Completed / best epoch | 26 / 21 |
| Initialization / training / sampling seeds | 42 / 2026 / 43 |
| Prompt | "When peo" |
| New characters per sample | 200 |

## Measured results

| Metric | Initial | Best model |
| --- | ---: | ---: |
| Train loss | 4.172795507596742 | 1.5497569990424285 |
| Validation loss | 4.172930381879085 | 2.2577732709609495 |
| Train perplexity | 64.89661775238226 | 4.710325429918433 |
| Validation perplexity | 64.90537122742414 | 9.561773964230463 |
| Train accuracy | 0.011688764829030007 | 0.547278436845778 |
| Validation accuracy | 0.011904761904761904 | 0.39775910364145656 |

Training time: 2.671175907 s; evaluation time: 0.500758167 s.
Training examples/s: 55792.65656351999.

| Epoch | Online loss | Fixed train loss | Validation loss | Validation accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.5214555 | 3.1070367172308426 | 3.1049001176818076 | 0.17577030812324929 |
| 2 | 3.0379364 | 2.9561837799301203 | 2.942550683889736 | 0.19957983193277312 |
| 3 | 2.8777492 | 2.7890313132110376 | 2.7859516018578985 | 0.25840336134453784 |
| 4 | 2.7220757 | 2.6293539597034785 | 2.661139985092548 | 0.31022408963585435 |
| 5 | 2.572552 | 2.4988621794836385 | 2.5448408419010686 | 0.3242296918767507 |
| 6 | 2.4660144 | 2.4019982776522055 | 2.506279729327568 | 0.3242296918767507 |
| 7 | 2.3805041 | 2.3199976545817687 | 2.45338223027248 | 0.3333333333333333 |
| 8 | 2.3094761 | 2.2820327856785254 | 2.4276616316215667 | 0.3235294117647059 |
| 9 | 2.2443087 | 2.2063842265654174 | 2.3891903993462313 | 0.36134453781512604 |
| 10 | 2.1884859 | 2.124499091341707 | 2.342660687717737 | 0.3438375350140056 |
| 11 | 2.1349437 | 2.0705317420220757 | 2.328314026697677 | 0.3599439775910364 |
| 12 | 2.0848086 | 2.0192634584349682 | 2.315284910489197 | 0.36064425770308123 |
| 13 | 2.0356607 | 1.9796689216356884 | 2.310759971956579 | 0.37254901960784315 |
| 14 | 1.9884461 | 1.9231016464526223 | 2.289691795488032 | 0.37815126050420167 |
| 15 | 1.9419364 | 1.864517362360678 | 2.27865528091997 | 0.3802521008403361 |
| 16 | 1.889441 | 1.8324652523821414 | 2.3047264316836658 | 0.36834733893557425 |
| 17 | 1.842787 | 1.8160601512835064 | 2.302659415731243 | 0.37324929971988796 |
| 18 | 1.7937876 | 1.7237085697955379 | 2.2856481153757966 | 0.38375350140056025 |
| 19 | 1.7397717 | 1.6773013495017994 | 2.288665033021227 | 0.38235294117647056 |
| 20 | 1.6858497 | 1.6005815347007997 | 2.266871942024605 | 0.38795518207282914 |
| 21 | 1.6308641 | 1.5497569990424285 | 2.2577732709609495 | 0.39775910364145656 |
| 22 | 1.5781797 | 1.507568685141628 | 2.294794293845735 | 0.3900560224089636 |
| 23 | 1.5195018 | 1.4167072304627817 | 2.2691380613658274 | 0.41246498599439774 |
| 24 | 1.4640315 | 1.354036873566547 | 2.2761494904673065 | 0.4019607843137255 |
| 25 | 1.4028064 | 1.312101591864584 | 2.3042303031566096 | 0.4096638655462185 |
| 26 | 1.3482053 | 1.2687868713833448 | 2.338147575447873 | 0.4103641456582633 |

## Syntheris-0.2 generation (unedited)

### Temperature 0.5

````text
When peopens andend andere. This mhate a allictis deveras fhate a and in the tore gh ar erserre they bhe vente the commege as the romede chis cheseden a dever o morst ing of the conse of arge as deve anding o
````

### Temperature 0.8

````text
When peone, shdar gain the estre the girac formesiner month sedre, a galanticts af of thiould sfjenting molaul of the starcenshat ey mesimes theolder & anes. Thathis, chese of dily cogeda tha Otabesich so gel
````

### Temperature 1.0

````text
When peomeas doder. (hetr asivhe the gulac ergats mate of o reltic ferderctigith is arserrte denthey EhecumHthat hhar that chrsedNey fhin thete of roc 2bint, de qorstardend oncas hede rel tin as ansian. mhat 
````

## Historical generations (unedited)

### Syntheris-0.1 analytical bigram (full essay)

````text
Whe theo the Thasthennuticthe owe The nder s tenreng pemto aland octh trje or muntiveanodingyo indy ave then laticr. sur2nbly s. inginsblod&;e  (;ers the tourted thenin. t sind the the Co aly & eathend
````

### Statistical bigram (abstract)

````text
Whinje
torm el-f thest nifof stheve.
ond
thes f tifitheve Eve a trest g be l paroe. o gaieconde sel. conaram?
ct, okeve obed iese pr att f gexples ts ing ccucow an mofont geracthed
gers owirion, er tho
````

### First neural bigram (abstract)

````text
WE cther thif e, terervuqhogaWhy a, ienbot)E tans, m olgjr E bhe laun uthecor iy upy fir.rThwmThecΛ
-ul rcor hesiMs erup)benxipereCns.tens iroD, anpucteo putowDs theron at onde?y o
the .m Tgng aldineom
````

## Interpretation and limitations

- New samples contain an eight-character prompt and 200 generated characters; historical samples start with one character and generate 200 more.
- Temperature 1.0 is the closest sampling-setting comparison; lower temperatures are exploratory.
- The old abstract-only models and full-essay bigram used different data and training schedules. This is a historical qualitative comparison, not a controlled architecture benchmark.
- The new model was trained from scratch on the essay training partition, not fine-tuned from the Shakespeare checkpoint.
- Validation selects the best epoch; no independent test set was used. Generated continuations do not establish factual or semantic understanding.
