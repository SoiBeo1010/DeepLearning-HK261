# Review: SymDDAMFN + EAC v3

Reviewed on 2026-12-03, against `0c07641` (the v3 3-seed test result). This document lists what the current results do and do not show yet, what this branch changes, and the runs still needed before the report.

## Where the model stands

| Result | Source | Value |
|---|---|---|
| Validation, each seed on its own (42 / 43 / 44) | `multi_seed_per_run.csv` in the 3-seed run | 70.01% / 69.98% / 69.61% |
| Validation, single-seed mean | same | 69.87% ± 0.22 |
| Validation, 3-seed ensemble | same | 70.89% |
| Test, 3-seed ensemble (7,178 images) | `FINAL TEST` line in the 3-seed run | 72.21% accuracy, 70.80% macro-F1, 0.041 ECE |
| Test, any single model | not run | unknown |

The model is EfficientNet-B0 (ImageNet-pretrained, 160 px) + BSD (the team's symmetry module) + DDAN attention (from DDAMFN) + the EAC loss (ECCV 2022). It has about 3.70M parameters per seed and 11.09M for the ensemble.

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| I-1 | Critical | Of the 4 comparison presets, only the full model has been trained, so nothing yet shows that BSD or EAC improves the score | Needs 9 Kaggle runs, see below |
| I-2 | High | 493 of 7,178 test images (6.87%) are exact pixel copies of training images, so the test score is inflated by an unknown amount | Code on this branch, needs one Kaggle rerun |
| I-3 | High | The only test score is from the 3-seed ensemble, while other model families report single models, so the comparison is unequal | Code on this branch, needs the same rerun |
| I-4 | Medium | BSD's novelty has not been checked against earlier work on facial symmetry | Not started |
| I-5 | Low | The top-level README still described CCT + ResNet18 as the project model | Done on this branch |

### I-2: train/test duplicates

These duplicates come with FER2013 itself; the pipeline didn't introduce them. Train/validation are already clean: duplicates are removed inside train and the split groups images by dHash. Test was never checked the same way.

The current numbers already set a floor. The ensemble got 5,183 of 7,178 test images right. Even if every one of the 493 duplicates was correct, the other 6,685 images score (5,183 - 493) / 6,685 = **70.16%**. So the duplicate-free accuracy is between 70.16% and about 72.2%.

The full-test score is still the right number to compare with published FER2013 results, because those also include the duplicates. The report should show both scores.

### I-3: is a single model about 71% on test?

The repo doesn't contain this number, so it can't be verified yet. No single checkpoint was ever scored on test: every saved test output in `notebooks/*/results/` is the 3-seed ensemble, or a different model family.

As an estimate, it is plausible. The ensemble scored 1.32 points higher on test than on validation (72.21% vs 70.89%). The same gap on the single seeds (69.61% to 70.01% validation) would put them at about 70.9% to 71.3% on test. That is an extrapolation, not a measurement, and the duplicates in test count toward it. The rerun below gives the real figure for each seed.

## What this branch changes

- `evaluate_final_test` in `fer2013-sym-ddamfn-eac-kaggle.ipynb` scores every checkpoint on its own as well as the ensemble, on three test subsets:
  - `all`: 7,178 images.
  - `no_exact_duplicates`: drops images whose pixel MD5 is in train.
  - `no_near_duplicates`: also drops images whose dHash equals a train image's, the rule the train/validation split already uses.

  The results go to `test_ens3_breakdown.csv` and are printed as a table. The headline metrics and the existing report files don't change.
- `verify_notebook.py` adds a near-copy test image to the smoke data and checks the breakdown's image counts: 23 in all, 22 without exact copies, 21 without near copies.
- The top-level README and `pyproject.toml` describe SymDDAMFN + EAC as the main model and list all six notebook groups with their status.

Checks run for this branch, on CPU with synthetic data:
- `notebooks/sym-ddamfn-eac/verify_notebook.py` passes.
- `python -m unittest discover -s tests` with `PYTHONPATH=src`: 13 tests, 1 skipped because it needs a real checkpoint.

## Runs still needed on Kaggle

### Test breakdown (I-2, I-3)

Rerun the test cell (`RUN_FINAL_TEST = True`, same `POSTHOC_TAU = 0.0` and `TEST_USE_TTA = False`) with the three v3 checkpoints `seed_42/43/44/best_checkpoint.pth`.
- If the checkpoints are still saved, this takes minutes.
- If not, retraining the 3 seeds takes about 2 to 2.5 GPU hours.

This uses the same checkpoints and settings as the reported 72.21%, so nothing gets tuned on test.

### Comparison runs (I-1)

Set `EXPERIMENT` to each remaining preset. Keep `TRAIN_SEEDS = (42, 43, 44)` and `RUN_FINAL_TEST = False`.

| Preset | BSD | EAC | Shows |
|---|---|---|---|
| `effb0_ddamfn_base` | off | off | The starting point |
| `effb0_ddamfn_bsd` | on | off | What BSD adds on its own |
| `effb0_ddamfn_eac` | off | on | What EAC adds on its own |
| `effb0_sym_ddamfn_eac` | on | on | Done: 69.87% ± 0.22 validation |

That is 9 runs. At the logged ~94 s per epoch and ~25 to 29 epochs, each takes up to 40 to 45 minutes, about 6 to 7 GPU hours in total. Presets without EAC should be faster because EAC runs two views per image. All presets share the same split fingerprint, so their `multi_seed_summary.csv` mean ± std values compare directly on validation.
