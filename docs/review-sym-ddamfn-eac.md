# Review: SymDDAMFN + EAC v3

Reviewed on 2026-12-03, against `0c07641` (the v3 3-seed test result). This document lists what the current results do and do not show yet, what this branch changes, and the runs needed before the report.

**Update, 2026-12-08:** the runs are done and I-1, I-2 and I-3 are answered in the [results](results-sym-ddamfn-eac.md). The rest of this document is the review as written before them; only the status column below is updated.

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
| I-1 | Critical | Of the 4 comparison presets, only the full model has been trained, so nothing yet shows that BSD or EAC improves the score | Done: EAC helps, BSD shows no measurable benefit |
| I-2 | High | 493 of 7,178 test images (6.87%) are exact pixel copies of training images, so the test score is inflated by an unknown amount | Done: about 1.7 points of inflation |
| I-3 | High | The only test score is from the 3-seed ensemble, while other model families report single models, so the comparison is unequal | Done: a single model scores 70.95% on test |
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

### Kaggle setup (all runs)

1. Import `notebooks/sym-ddamfn-eac/fer2013-sym-ddamfn-eac-kaggle.ipynb` from this branch into Kaggle (File > Import Notebook).
2. Add the dataset `msambare/fer2013`. The notebook finds it at `/kaggle/input/datasets/msambare/fer2013` or any single `*/train/angry` under `/kaggle/input`.
3. Set the accelerator to GPU and turn Internet on, because training downloads the ImageNet EfficientNet-B0 weights.
4. Use Save Version > Save & Run All. Everything in `/kaggle/working` is kept as the version's output.

### Test breakdown (I-2, I-3)

This uses the same checkpoints and settings as the reported 72.21% (`POSTHOC_TAU = 0.0`, `TEST_USE_TTA = False`), so nothing gets tuned on test. Pick the path that fits:

**A. The v3 3-seed run's output is still saved** (folder `fer2013_effb0_sym_ddamfn_eac_v3_s3_20261201_141224`). This takes minutes.

1. Add that notebook version's output as an input (Add Input > Notebooks).
2. Run these cells in order:
   - Every cell from the top through section 4.
   - The first code cell of section 6, which defines `export_split_report`.
   - The section 7 cell, leaving `RUN_FINAL_TEST = False`. It only defines `evaluate_final_test`.

   Skip section 5 (training) and the second code cell of section 6 (validation plots, which needs a training run).
3. Add and run one cell. It copies the old run to `/kaggle/working`, because `/kaggle/input` is read-only and the function writes its reports next to the checkpoints:

```python
import shutil
OLD_RUN = next(Path('/kaggle/input').glob('**/fer2013_effb0_sym_ddamfn_eac_v3_s3_20261201_141224'))
RERUN_DIR = Path('/kaggle/working/v3_s3_test_breakdown')
shutil.copytree(OLD_RUN, RERUN_DIR, dirs_exist_ok=True)
test_metrics = evaluate_final_test(
    RERUN_DIR, DATA_ROOT, DEVICE, posthoc_tau=0.0, use_tta=False,
    checkpoints=sorted(RERUN_DIR.glob('seed_*/best_checkpoint.pth')),
)
```

The headline line should print the same 72.21% as before. That confirms the same models were scored.

**B. The output is gone.** This takes about 2 to 2.5 GPU hours.

Keep `EXPERIMENT = 'effb0_sym_ddamfn_eac'`, set `RUN_FINAL_TEST = True` in the last cell, and Save & Run All. GPU training is not bit-for-bit repeatable, so the new ensemble may land a little away from 72.21%. Report the new run's numbers together.

Either way, read the printed per-model table or `test_ens3_breakdown.csv`. Rows `seed_42/43/44` give the single-model test scores (I-3). Subsets `no_exact_duplicates` and `no_near_duplicates` give the duplicate-free scores (I-2).

### Comparison runs (I-1)

Set `EXPERIMENT` to each remaining preset. Keep `TRAIN_SEEDS = (42, 43, 44)` and `RUN_FINAL_TEST = False`.

| Preset | BSD | EAC | Shows |
|---|---|---|---|
| `effb0_ddamfn_base` | off | off | The starting point |
| `effb0_ddamfn_bsd` | on | off | What BSD adds on its own |
| `effb0_ddamfn_eac` | off | on | What EAC adds on its own |
| `effb0_sym_ddamfn_eac` | on | on | Done: 69.87% ± 0.22 validation |

Each preset is one Save & Run All. Read `multi_seed_summary.csv` in its output folder, mainly `single_acc` and `single_macro_f1` (mean and std over the 3 seeds), and put the 4 presets side by side. BSD earns its place if `bsd` beats `base` and the full model beats `eac` by more than about 2 std.

That is 9 runs. At the logged ~94 s per epoch and ~25 to 29 epochs, each takes up to 40 to 45 minutes, about 6 to 7 GPU hours in total. Presets without EAC should be faster because EAC runs two views per image. All presets share the same split fingerprint, so their `multi_seed_summary.csv` mean ± std values compare directly on validation.
