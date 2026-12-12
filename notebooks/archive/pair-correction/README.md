# FER2013: Expression Pair-Correction Branch

This [standalone Kaggle notebook](fer2013-pair-correction-kaggle.ipynb) runs independently without uploading any repository Python files to Kaggle.

The architecture pairs an ImageNet-pretrained MobileNetV3-Small backbone and global classifier with intermediate feature maps, pair-specific attention, and gated logit correction. Three confused class pairs are mined from a global-only pilot validation run and frozen before main training. The `global_ce_224` baseline achieved **67.40% accuracy and 63.94% Macro-F1** on validation, and **67.05% accuracy and 64.36% Macro-F1** on test. The 112×112 baseline achieved 63.71% validation accuracy and 60.17% Macro-F1.

## Experiments at 224×224

- **`global_ce_224_mixup50` (default)** increases main-stage MixUp probability from 0.30 to 0.50 while keeping alpha 0.10 and a Linear 576→7 classifier.
- **`global_balanced_224`** enables class-balanced CE while keeping MixUp at 0.30. Inspect `fear` and `disgust` precision and recall in the validation report.
- **`pair_ce_224`** enables the pair-correction branch while keeping standard main CE and MixUp 0.30. Compare against `global_ce_224` on the exact same split, pilot, and seed. The validation report logs how many predictions were corrected accurately vs. flipped incorrectly.

Pretrained classifier presets remain available to test the hidden Linear 576→1024 layer with Hardswish. The hidden layer retains weights/biases from the original torchvision classifier. Transferring from pilot to main strictly copies features, projection, and classifier weights. The pretrained projection uses backbone LR `1e-4`, while the 7-class classifier and new branches use LR `3e-4`. When `pretrained=False`, the same `pretrained_mlp` structure is randomly initialized; metadata explicitly records this to prevent misreporting it as pretrained.

112×112 inputs produce 4×4 deep feature maps, while 224×224 inputs produce 7×7 maps. Resizing does not synthesize new detail from native 48×48 images; higher resolution increases compute and does not guarantee higher accuracy. Larger classifiers may also overfit. These presets are experimental candidates to be measured on Kaggle rather than already-evaluated improvements. The image cache stores original images, so it is reused when switching presets.

## Training Schedule & Pair Mining

- Default backbone LR is **`1e-4`** instead of `3e-5`; `global_ce_lr3e5` is included to isolate LR impact.
- Pilot runs for **15 epochs**, main for **up to 35 epochs**. By default, main stops early after 7 consecutive epochs without validation accuracy improvement, using Macro-F1 as the tie-breaker. The cosine schedule still spans the full 35-epoch budget. Set `CFG.update(main_early_stop_patience=0)` to train all 35 epochs like the measured baseline.
- Pairs are ranked by the **mean confusion matrix over the final 3 pilot epochs**, rather than a single weak best pilot checkpoint after 5 epochs. Logs score std/min/max, top-k frequency, and rank Jaccard overlap. The notebook specifically prints ranks and stability for `fear ↔ sad` and `neutral ↔ sad`.
- Emits a warning if the final pilot falls below `pair_mining_min_accuracy=0.60` or if mined pairs are unstable.
- Outputs per-true-class gate/delta diagnostics, single-pair-only evaluations, and leave-one-pair-out ablations.
- Final test evaluation is **disabled by default**. Checkpoints store the exact runtime input resolution.

New presets still need to be evaluated on FER2013 on Kaggle.

## Running on Kaggle

1. Import the `.ipynb` file and attach the `msambare/fer2013` dataset containing `train/` and `test/`.
2. Enable GPU and Internet to download ImageNet weights on first run. When offline, attach a torchvision MobileNetV3-Small state dict file and set `backbone_weights_path`.
3. Keep **`EXPERIMENT = 'global_ce_224_mixup50'`** to test MixUp 0.50.
4. Run sequentially: 15-epoch pilot → pair ranking report → main training up to 35 epochs. Global-only presets do not instantiate pair branches; the ranking table is still saved for reference.
5. Use validation results for model selection. `RUN_FINAL_TEST=False` is the default; enable it only once after locking the final configuration to generate test results.
6. Download `pair_correction_best_checkpoint.pth` from the directory printed on the `Output:` line.

The notebook defaults to a single GPU for this small model. Set `multi_gpu=True` to use two GPUs when available; batch size 64 is total across GPUs. Because `DataParallel` adds overhead and BatchNorm statistics can differ from single-GPU runs, always record the hardware setup when comparing runs.

## Comparison Presets

| Preset | Image | Post-Pooling Head | MixUp p | Main Loss |
|---|---:|---|---:|---|
| `global_ce` | 112 | Linear 576→7 | 0.3 | CE |
| `global_ce_224` | 224 | Linear 576→7 | 0.3 | CE |
| **`global_ce_224_mixup50` (default)** | 224 | Linear 576→7 | 0.5 | CE |
| `global_balanced_224` | 224 | Linear 576→7 | 0.3 | Class-balanced CE |
| `pair_ce_224` | 224 | Linear + pairs, gated | 0.3 | CE |
| `global_ce_pretrained_head` | 112 | Keep pretrained Linear 576→1024 + new 7-class head | 0.3 | CE |
| `global_ce_224_pretrained_head` | 224 | Keep pretrained hidden layer | 0.3 | CE |
| `global_ce_mixup50` | 112 | Linear 576→7 | 0.5 | CE |
| `global_ce_224_pretrained_head_mixup50` | 224 | Keep pretrained hidden layer | 0.5 | CE |
| `global_ce_lr3e5` | 112 | Linear, backbone LR `3e-5` | 0.3 | CE |
| `pair_ce` | 112 | Linear + pairs, gated | 0.3 | CE |
| `global_balanced` | 112 | Linear | 0.3 | Class-balanced CE |
| `pair_balanced` | 112 | Linear + pairs, gated | 0.3 | Class-balanced CE |
| `pair_no_gate` | 112 | Linear + pairs, `gate=1` | 0.3 | Class-balanced CE |
| `pair_random` | 112 | Linear + random pairs | 0.3 | Class-balanced CE |

Keep split, pilot seed, train seed, LR schedule, and patience fixed when comparing presets. Compare each new 224 preset against `global_ce_224`. At 112×112, compare `pair_ce` vs. `global_ce` and `pair_balanced` vs. `global_balanced` to measure branch impact. Comparing `pair_no_gate` against `pair_balanced` tests the gate, while `pair_random` tests pair selection.

Every run includes pilot training; do not omit pilot cost from total runtime comparisons.

| Head | Global-Only | With 3 Pairs |
|---|---:|---:|
| Linear | 931,047 | 933,805 |
| Pretrained hidden layer | 1,525,031 | 1,527,789 |

Parameter counts do not change when switching between 112 and 224. Class-balanced loss uses the effective number of samples, and binary pair heads use two-sided auxiliary loss balanced by training class counts.

`pairs_file` can point to a previous run's `pairs.json` to keep pairs fixed across seeds; the notebook validates split fingerprint and class ordering. This option does not resume model weights or optimizer state. `mining_seed` keeps pilot training and mined pairs fixed while varying `seed`.

`pair_mining_window=3` takes the last three epochs in order, normalizes each confusion matrix by per-class support, averages pair scores, and ranks pairs. The best pilot checkpoint used to initialize main training may come from a different epoch; both selections are recorded separately. Stable rankings do not guarantee that the hardest post-main pairs were identified.

Presets explicitly set resolution, head type, and MixUp. For custom overrides, place `CFG.update(...)` after `CFG.update(EXPERIMENT_PRESETS[EXPERIMENT])` — for example, `CFG.update(mixup_probability=0.5)` after choosing head/resolution via validation. Keep split, seed, schedule, and GPU mode identical across comparisons; if batch size is reduced due to VRAM limits at 224, document that change explicitly when reporting results.

## Image I/O, Decoding & Cache Reuse

First-time runs still must open and decode source images. By default, `cache_workers=8` uses a streaming queue with up to 16 pending jobs rather than waiting for fixed batches. Worker threads only read raw RGB images without running augmentations or spawning subprocesses. You can try 4/8/16 threads depending on mount I/O throughput; more threads do not guarantee proportional speedup. The progress bar measures combined file I/O and decoding time on CPU, not GPU compute.

- **Rerunning cells in the same kernel:** `cache_reuse=True` keeps the cache in RAM; logs print `Reusing RAM cache` without re-decoding source files.
- **RAM cleared but disk intact:** `cache_disk=True` stores an uncompressed `.npz` pack under `/kaggle/working/.fer_image_cache`, printing `Cache loaded from disk` when reusable. A single pack avoids reopening tens of thousands of tiny files.
- **Kaggle resets session/working storage:** Both RAM and disk caches may be lost and must be rebuilt. The cache pack is not a weight or checkpoint file.

The cache stores original-size RGB `uint8` pixels untouched. The loader returns a fresh PIL image per transform call, so augmentations are never frozen and cannot mutate the cache. `cache_max_mib=256` caps stored pixel bytes; remaining images fall back to source reads. Temporary packing/loading buffers and Python object overhead are outside this pixel budget.

The cache key includes the full path list, budget, format, and `cache_revision`. Individual image contents are not stat'd or hashed on reuse to avoid mount latency. If you modify image contents in place without renaming files, bump `cache_revision` or set `cache_reuse=False` to force a rebuild. Set `cache_disk=False` for RAM-only caching, or `cache_images=False` to disable caching completely.

NPZ packs are loaded with `allow_pickle=False`, validated for index/shape/pixel budget, and written atomically via temporary files. Corrupted packs are automatically rebuilt from source images. These optimizations do not change splits, models, or post-transform inputs; actual Kaggle speedup has not yet been benchmarked.

## Output Artifacts

- `run_config.json`, `training.json`, `model_config.json`: exact runtime configuration. `training.json` records executed main epochs, epoch budget, and early-stopping status.
- `split_manifest.csv`: train/validation image manifest; `class_weights.csv`: per-class weights.
- `pairs.json`, `pilot_pair_ranking.csv`: selected pairs and mining provenance.
- `pilot_validation_snapshots.json`: per-epoch pilot confusion matrices and metrics.
- `pilot_mining_confusion_mean.csv`: window-averaged confusion matrix (may contain fractional values).
- `pilot_pair_stability.csv`: per-epoch overlap/Jaccard against the aggregated top-k pairs.
- `pilot_history.csv`, `main_history.csv`: separate training histories for both stages.
- `pilot_global_best_checkpoint.pth`: best checkpoint from the pilot stage.
- **`pair_correction_best_checkpoint.pth`**: weights bundled with architecture, pairs, and preprocessing metadata.
- `pair_correction_best.pth`: raw `state_dict` only.
- Validation/test reports, per-image predictions with gate/delta values, confusion matrices, `*_pair_diagnostics.csv`, and `*_pair_by_class.csv`.

Diagnostics report how many predictions were corrected from wrong to right vs. flipped from right to wrong. They include mean gate/delta across the full split, across pair-member samples only, and broken down by true class. `only_pair_*` adds only that single pair to global logits; `marginal_*` compares the final model against dropping that single pair. Both checks hold feature/model weights fixed without retraining, so individual pair contributions are not strictly additive. Comparing global vs. final logits within the same model is an internal diagnostic and does not replace a matched-budget global-only control run. Pair branches still execute for every image; gates scale their contribution rather than skipping computation. Global-only runs set `final = global` and emit empty pair diagnostic tables with headers.

Rerunning the data setup cell creates a new run directory. Completed phases are not overwritten on rerun; start a new run to retrain. Checkpoints save best weights only, not optimizer/scheduler states for resuming. Load a saved model in the model definition cell via:

```python
restored = load_trained_model(RUN_DIR / 'pair_correction_best_checkpoint.pth', DEVICE)
with torch.inference_mode():
    logits = restored(tensor)['logits']
```

Inputs must be 3-channel repeated grayscale images resized to match the checkpoint resolution (new default 224×224) with ImageNet normalization. Checkpoints store `head_type` and `image_size` to restore the exact classifier and resolution without downloading ImageNet weights at inference time. The loader remains compatible with older checkpoints missing `image_size`/`head_type` (defaulting to 112/linear). These weights are not directly wired into the legacy CCT app in `src/fer`.

## Local Verification

Local checks verify gate/correction formulas, gradients, MixUp-compatible binary losses, class weights, pair mining/fingerprints, checkpoints, and both 112/224 resolutions. They also cover multi-epoch windowed ranking, validation snapshot consistency, gate/delta fixtures with known helpful/harmful cases, and end-to-end CPU execution of `pair_ce_224` on synthetic data. The default MixUp preset passes all cells even when the test directory is absent. Early stopping is explicitly verified on `global_balanced_224`, including Macro-F1 tie-breaking, patience counters, and full-budget cosine decay. Cache tests cover non-blocking queues with slow files, pixel/augmentation parity with source reads, independent PIL copies, disk/RAM reuse without re-decoding, corrupted pack recovery, memory budgets/fallbacks, and thread cleanup on errors or early exit. These are engineering sanity checks rather than FER2013 accuracy measurements; real CUDA/AMP runs require Kaggle. Additional checks verify pretrained hidden weights are preserved, pilot→main projection copying, low-LR optimizer grouping for projections, metadata round-trips, and backward passes at both 112 and 224. Full notebook runs were executed for the default 224/linear preset and the 224/pretrained-head/MixUp 0.5 configuration, including MixUp 0.5 thresholds and dual-label accuracy. Local runs use random fixture weights without downloading ImageNet weights or claiming empirical accuracy.

To rerun local verification from the project environment:

```powershell
.\.venv\Scripts\python.exe notebooks/archive/pair-correction/verify_notebook.py
```

The script uses temporary synthetic data, downloads no weights, and does not touch any other notebooks.

## Research Limitations

Validation data participates in both pair selection and checkpoint selection. The Kaggle `test/` folder contains 7,178 images, which differs from the 3,589-image PrivateTest split reported in some papers. Lightweight backbones, attention modules, class specialists, and class-balanced losses all have established literature precedent; this notebook neither claims academic novelty nor guarantees accuracy gains.

Component references: [MobileNetV3](https://arxiv.org/abs/1905.02244), [Class-Balanced Loss](https://arxiv.org/abs/1901.05555).
