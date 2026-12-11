# Results: SymDDAMFN + EAC v3

Kaggle runs from 2026-12-07 and 2026-12-08, answering findings I-1, I-2 and I-3 of the [review](review-sym-ddamfn-eac.md).

## Summary

- **EAC helps.** It adds 0.9 to 1.4 points of single-model validation accuracy.
- **BSD shows no measurable benefit.** It changes accuracy by +0.06 points without EAC and -0.44 with it.
- **A single model scores 70.95% on test**, so the "about 71%" claim holds. The 3-seed ensemble scores 72.61%.
- **Duplicates inflate test accuracy by about 1.7 points.** Without the 493 test images copied from train, a single model scores 69.26% and the ensemble 70.89%.

## Does each part help? (I-1)

Validation set, 2,738 images. Single-model columns are the mean ± std over seeds 42, 43 and 44.

| Preset | BSD | EAC | Single-model accuracy | Single-model macro-F1 | Ensemble accuracy |
|---|---|---|---|---|---|
| `effb0_ddamfn_base` | off | off | 68.82% ± 0.42 | 64.16% ± 0.96 | 71.04% |
| `effb0_ddamfn_bsd` | on | off | 68.88% ± 0.29 | 64.31% ± 0.88 | 70.23% |
| `effb0_ddamfn_eac` | off | on | **70.25% ± 0.56** | 65.68% ± 0.60 | **71.62%** |
| `effb0_sym_ddamfn_eac` (full) | on | on | 69.81% ± 0.27 | **65.71% ± 0.64** | 70.82% |

Accuracy change for each seed, in points:

| Change | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| Add EAC, without BSD | +1.68 | +1.02 | +1.57 | **+1.42** |
| Add EAC, with BSD | +1.06 | +0.47 | +1.24 | **+0.93** |
| Add BSD, without EAC | -0.18 | +0.18 | +0.18 | **+0.06** |
| Add BSD, with EAC | -0.80 | -0.37 | -0.15 | **-0.44** |

- EAC improved all six seed pairs.
- BSD fails the test set in the review before these runs: `bsd` had to beat `base`, and the full model had to beat `eac`, by more than about 2 std.
- Ensembling narrows the gaps: EAC adds about 0.6 points, and the full ensemble (70.82%) is slightly below the base ensemble (71.04%). Each preset has only one ensemble, so these differences are less certain.
- Three seeds and 2,738 images are a small sample. The results support "no measurable benefit from BSD", not "BSD hurts".

## Test scores (I-2, I-3)

Full model only, retrained because the original checkpoints are not in the repo. No test-time augmentation and no logit adjustment, as in the first test.

| Model | Accuracy, all 7,178 | Macro-F1, all | Accuracy, 6,685 without copies | Macro-F1, without copies |
|---|---|---|---|---|
| Seed 42 | 71.13% | 70.02% | 69.47% | 67.14% |
| Seed 43 | 71.13% | 70.48% | 69.36% | 67.39% |
| Seed 44 | 70.59% | 68.87% | 68.96% | 65.97% |
| **Single-model mean** | **70.95%** | **69.79%** | **69.26%** | **66.83%** |
| **3-seed ensemble** | **72.61%** | **71.64%** | **70.89%** | **68.47%** |

- The original ensemble scored 72.21% accuracy and 70.80% macro-F1, so the retrained one is close.
- Also dropping the 45 images that only match train by dHash changes the single-model mean and the ensemble by less than 0.01 points of accuracy.

## What to say in the report

- Credit the accuracy gain to EAC. Present BSD as an idea the team tested that gave no measurable improvement.
- Use the all-images score to compare with published FER2013 results, and show the score without copies next to it.
- Compare single models with the single-model mean, not the ensemble.
- Use either the original or the retrained test numbers throughout. Don't mix them in one table.

## How these were run

- Kaggle Tesla T4, seeds 42, 43 and 44, split fingerprint `b29031b0e5...` for all four presets, 7.75 GPU hours in total.
- One change from the repo's presets: MixUp probability was 0.30 in all four. The repo uses 0.35 for `base` and `bsd`, which would mix the effect of EAC with a MixUp change.
- Test was scored only for the full model. The presets were compared on validation only.
- Raw results: [`notebooks/sym-ddamfn-eac/results/ablation-v3-2026-12-07/`](../notebooks/sym-ddamfn-eac/results/ablation-v3-2026-12-07/), one folder per preset (`base`, `bsd`, `eac`, `full`). The test scores are in `full/test_ens3_breakdown.csv`.

## Subsequent Official FER2013 Split Run (2026-12-08)

To enable apples-to-apples comparison with published FER2013 benchmarks (which train on all 28,709 `Training` images, validate on 3,589 `PublicTest`, and evaluate on 3,589 `PrivateTest` with 10-crop TTA), a 3-seed `effb0_sym_ddamfn_eac` run was executed under `OFFICIAL_FER2013_SPLIT = True` (`split_fingerprint = e6928d99ca...`, 288 / 3,589 exact MD5 train–test duplicates):

| Protocol (`PrivateTest`) | Single-model mean ± std (`3.70M`) | 3-seed ensemble (`11.09M`) | Duplicate-free (`3,301` imgs, single / ens) |
|---|---:|---:|---:|
| Single-View (`1×`) | 72.93% ± 0.48% | 73.64% | 71.16% ± 0.56% / 71.86% |
| **10-Crop TTA (`10×`)** | **73.44% ± 0.11%** | **74.17%** (Macro-F1 73.38%, ECE 0.0352) | **71.65% ± 0.17%** / **72.37%** |

- Raw notebook output: [`notebooks/sym-ddamfn-eac/results/fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb`](../notebooks/sym-ddamfn-eac/results/fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb)
- Full Springer LNCS report integrating both Protocol A (leakage-controlled ablation) and Protocol B (Official FER2013 PrivateTest): [`report/main.tex`](../report/main.tex)
