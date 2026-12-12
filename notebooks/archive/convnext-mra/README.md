# FER2013 — ConvNeXt-Tiny Multi-Region Attention (MRA) & Logit Adjustment

This [standalone Kaggle notebook](fer2013-convnext-mra-kaggle.ipynb) was designed to replace the earlier MobileNetV3-Small + PairCorrection architecture and directly address bottlenecks in overfitting, data leakage, class imbalance, and data pipeline throughput.

## Key Improvements over PairCorrection

1. **`FERMultiRegionNet` Architecture:**
   - Default ImageNet-pretrained **ConvNeXt-Tiny** backbone (LayerNorm, 7×7 depthwise kernels, Stochastic Depth `0.20`), requiring no `timm` or external libraries.
   - **Multi-Region Spatial Attention (MRA)** extracts features at **Stage 3** (384 channels, 1/16 resolution — 14×14 at 224 input or 8×8 at 128 input) using 4 attention heads with a **Diversity Loss** to reduce spatial overlap, fused with the global representation from **Stage 4** (768 channels).
   - Removes the validation-based pair-selection pilot phase and eliminates the conflict between residual logits and independent BCE losses.
2. **Regularization & Training Stability:**
   - Face-oriented augmentations (`RandomHorizontalFlip`, `RandomAffine`, `ColorJitter`, `RandomErasing 0.25`).
   - **MixUp (`alpha=0.4`) + CutMix (`alpha=1.0`)** at probability `0.50` (replacing `Beta(0.1, 0.1)`).
   - **Layer-wise LR Decay (LLRD `0.80`)**, **Model EMA (`0.998`)**, and a single continuous Cosine schedule (35 epochs).
3. **Leakage Prevention & Standardized Evaluation:**
   - Exact pixel `MD5` deduplication (removing same-label duplicates and label-conflicting duplicate groups in `train/`) paired with **64-bit perceptual dHash `StratifiedGroupKFold`** splitting.
   - Jointly tracks **Accuracy, Macro-F1, Balanced Accuracy, unsmoothed Val NLL, and ECE (15 bins)**; selects checkpoints by `composite = 0.5 * Acc + 0.5 * Macro F1` (configurable to `macro_f1` or `accuracy`).
   - Supports **Train-time Logit Adjustment**, **Post-hoc Logit Adjustment Pareto sweep**, **Temperature Scaling**, and **Horizontal-Flip TTA** strictly on validation; **`RUN_FINAL_TEST = False` by default**.
4. **Data Pipeline Optimization:**
   - Caches **single-channel `uint8` grayscale images** (~63 MiB for 28,709 images instead of 189 MiB for RGB).
   - Applies `RandomAffine` and `ColorJitter` directly on native 48×48 images **before `Resize`**.
   - `num_workers='auto'` automatically selects 2 workers on Linux/Kaggle and 0 on Windows.

## Controlled Presets

| Preset | Backbone | Image | MRA | Train Logit Adj ($\tau$) | Purpose |
|---|---|---:|---|---:|---|
| **`convnext_tiny_224_mra` (default)** | ConvNeXt-Tiny | 224 | On | 0.0 | Primary proposed configuration |
| `convnext_tiny_224_global` | ConvNeXt-Tiny | 224 | Off | 0.0 | Ablation measuring actual MRA gain |
| `convnext_tiny_224_mra_la` | ConvNeXt-Tiny | 224 | On | 0.4 | Train-time rebalancing for minority classes |
| `convnext_tiny_128_mra` | ConvNeXt-Tiny | 128 | On | 0.0 | Speed vs. resolution comparison |
| `resnet34_128_mra` | ResNet-34 | 128 | On | 0.0 | Standard CNN backbone comparison |
| `resnet18_112_mra` | ResNet-18 | 112 | On | 0.0 | Lightweight/fast comparison |

## Running on Kaggle

1. Import `fer2013-convnext-mra-kaggle.ipynb` and attach the `msambare/fer2013` dataset.
2. Enable **GPU T4** and **Internet** (so `torchvision` can download ImageNet weights on first run).
3. Compare `convnext_tiny_224_global` and `convnext_tiny_224_mra` with `RUN_FINAL_TEST = False`.
4. Inspect validation metrics (`Val Acc`, `Val Macro F1`, `Val NLL/ECE`, `val_posthoc_logit_adj.csv`) across 3 seeds before enabling `RUN_FINAL_TEST = True` once for the final winning configuration.

## Local Verification (No Real Dataset / No Weight Downloads)

```powershell
.\.venv\Scripts\python.exe notebooks/archive/convnext-mra/verify_notebook.py
```

The verification script checks notebook structure, `MD5`/`dHash` deduplication, 1-channel caching, ConvNeXt-Tiny / ResNet-34 / ResNet-18 architectures, Diversity Loss, LLRD, EMA, Logit Adjustment, Temperature Scaling, checkpoint round-trip loading, and executes the entire notebook end-to-end on synthetic CPU data while confirming that no other notebooks in the project are modified.

> **Note:** No empirical FER2013 results have been recorded for the presets in this notebook; they must be run on Kaggle GPU and compared on the same split against baselines before drawing conclusions about real-world gains.
