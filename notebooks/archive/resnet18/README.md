# Optimized ResNet-18 for Facial Expression Recognition (FER2013)

This model takes a facial image and predicts one of seven expressions: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`.

The latest archived configuration (**v4 — Direction A**) is **`resnet18_224_gated_avg_gem_s1d1_resca_msd5`** (multi-seed `TRAIN_SEEDS = (42, 43, 44)` with automatic **3-Seed Ensembling**), building upon the cleanest, best-calibrated foundation from **Run v2** (`ECE = 0.0286`, `TTA Acc = 70.56%`) with four core architectural components:
1. **High-Resolution `14 × 14` Stage 4 without Dilation (`stride=1, dilation=1`)**: preserves a fine-grained `512 × 14 × 14` feature map (`196` spatial positions) while removing `dilation=2` to avoid *gridding artifacts* on subtle wrinkles (e.g., nose wrinkling in `disgust`).
2. **Residual Zero-Init Coordinate Attention (`ca3`, `ca4`)**: soft horizontal–vertical spatial attention focusing on eye, eyebrow, and mouth regions, initialized with $\gamma = 0$.
3. **Gated Dual-LN Pooling (`gated_avg_gem`)**: combines `AvgPool` ($p=1$) and `GeM` ($p_0 = 3.0$) through two separate `LayerNorm(512)` layers and per-channel learned gating, keeping the representation compact at `512` dimensions.
4. **Multi-Sample Dropout (`5 × 0.3`) + `Linear(512, 7)` + 3-Seed Ensemble**: mitigates late-stage overfitting, maintains clean probability calibration (`shuffle=True` without replacement), and reduces variance on minority classes via 3-seed averaging.

The class name `FaceBandResNet18` is kept for backward compatibility with older checkpoints (`use_bands=False` by default). See the [Kaggle training notebook](fer2013-resnet18-kaggle.ipynb).

---

## 1. Overall Architecture Diagram

```mermaid
flowchart TD
    A["FER2013 48×48 Grayscale<br/>Resize 224×224 · 3-Channel Grayscale · ImageNet Norm<br/>(3 × 224 × 224)"]
    B["Stem: Conv 7×7 s2 → BN → ReLU → MaxPool 3×3 s2<br/>(64 × 56 × 56)"]
    C["Stage 1 (layer1) → Stage 2 (layer2) → Stage 3 (layer3)<br/>(256 × 14 × 14)"]
    D["Residual Coordinate Attention (ca3, gamma=0)<br/>(256 × 14 × 14)"]
    E["High-Res Stage 4 (layer4: stride=1, dilation=1)<br/>(512 × 14 × 14)"]
    F["Residual Coordinate Attention (ca4, gamma=0)<br/>(512 × 14 × 14)"]
    G1["AvgPool (FP32) → LayerNorm(512)"]
    G2["GeM Pool (FP32, p₀=3.0) → LayerNorm(512)"]
    H["Per-channel Gate: (1 − g) ⊙ Avg + g ⊙ GeM<br/>(512)"]
    I["Multi-Sample Dropout (5 × p=0.3 train; Identity eval)"]
    J["Linear(512, 7) → 7 logits<br/>(3-Seed Ensemble + 2-View Flip TTA at evaluation)"]

    A --> B --> C --> D --> E --> F
    F --> G1 --> H
    F --> G2 --> H
    H --> I --> J
```

---

## 2. Processing Flow & Parameter Breakdown

Native FER2013 grayscale images (`48 × 48`) are augmented at original resolution, bilinearly resized to `224 × 224`, repeated to 3 channels, and normalized with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`. The table below omits the batch dimension and uses `channels × height × width` order:

| Component | Key Configuration | Output Shape | Parameters |
|---|---|---|---:|
| Input | Normalized 3-channel grayscale image | `3 × 224 × 224` | — |
| `stem` | `Conv 7×7 (s=2)` → `BN` → `ReLU` → `MaxPool 3×3 (s=2)` | `64 × 56 × 56` | 9,536 |
| `layer1` (Stage 1) | 2 BasicBlocks (`s=1`) | `64 × 56 × 56` | 147,968 |
| `layer2` (Stage 2) | 2 BasicBlocks (`s=2` in first block) | `128 × 28 × 28` | 525,568 |
| `layer3` (Stage 3) | 2 BasicBlocks (`s=2` in first block) | `256 × 14 × 14` | 2,099,712 |
| `ca3` | Residual Coordinate Attention (`reduction=32`, `mid=8`) | `256 × 14 × 14` | 6,928 |
| `layer4` (Stage 4) | 2 BasicBlocks (`s=1`, `dilation=1`, `padding=1`) | `512 × 14 × 14` | 8,393,728 |
| `ca4` | Residual Coordinate Attention (`reduction=32`, `mid=16`) | `512 × 14 × 14` | 26,144 |
| `gated_avg_gem` | `avg_norm` + `gem_norm` + `gem_log_p` (1) + `pool_gate` (512) | `512` | 2,561 |
| `dropout` | Multi-Sample Dropout (5 branches, `p=0.3` at train time) | `512` | 0 |
| `classifier` | `Linear(512, 7)` (`'cosine'` option retained in code) | `7 logits` | 3,591 |
| **Total** | **Full `FaceBandResNet18` (v4)** | **`7 logits`** | **11,215,736** |

All added modules introduce only **34,609 extra parameters** (`+0.31%`) over standard AvgPool ResNet-18 (`11,181,127` parameters).

---

## 3. Architectural Component Details

### 3.1. High-Resolution `14 × 14` Stage 4 (`stride=1, dilation=1`)
* Sets `stride = (1, 1)` on `layer4[0].conv1` and `layer4[0].downsample[0]` to retain a `512 × 14 × 14` grid (`196` positions instead of `49`).
* While v1–v3 with `dilation=2` set our best ResNet-18 scores across the 6 major classes (`68.45%` F1), dilated convolutions dampened sensitivity to fine wrinkles distinguishing `disgust` from `angry`; **v4** sets `stage4_dilation = 1` to eliminate dilated *gridding artifacts* while preserving the `14 × 14` grid.

### 3.2. Residual Zero-Init Coordinate Attention (`ca3`, `ca4`)
Replacing the hard horizontal two-band split from early prototypes, `CoordinateAttention` aggregates features independently along the vertical `H × 1` and horizontal `1 × W` axes, compresses via `Conv 1×1 → BN → SiLU`, and generates spatial weight maps $A_h, A_w \in (0, 1)$:

$$
\operatorname{CA}(X) = X \odot \bigl(1 + \gamma \odot (A_h \odot A_w)\bigr)
$$

The vector $\gamma \in \mathbb{R}^{C}$ is initialized to **0** (1D parameter, automatically exempt from `weight_decay`), preserving 100% of the pretrained feature distribution at step 0 while maintaining non-zero gradients from the very first update.

### 3.3. Gated Dual-LN Pooling (`gated_avg_gem`)
Computes two branches in parallel in `FP32` and normalizes each independently with its own `LayerNorm(512)`:
* **Global average branch:** $a = \operatorname{LN}_{\text{avg}}\bigl(\operatorname{AvgPool}(X)\bigr)$ (preserves subtle facial cues for `sad` and `neutral`).
* **Local peak branch (GeM):** computed stably via `logsumexp` with $p = \exp(\operatorname{clamp}(\text{gem\_log\_p}, -1, 2)) \in [0.37,\, 7.39]$, initialized at $p_0 = 3.0$:

$$
g_c = \left(\frac{1}{196}\sum_{i=1}^{196}\max(x_{c,i}, 10^{-6})^p\right)^{1/p}, \qquad m = \operatorname{LN}_{\text{gem}}(g)
$$

The two branches are fused channel-wise via a learned gate $\sigma(\text{pool\_gate}) \in (0, 1)^{512}$:

$$
f = \bigl(1 - \sigma(\text{pool\_gate})\bigr) \odot a + \sigma(\text{pool\_gate}) \odot m \in \mathbb{R}^{512}
$$

### 3.4. Multi-Sample Dropout & 3-Seed Ensemble
* **Multi-Sample Dropout (`ms_dropout_samples=5`, `p=0.3`):** Passes 5 independent dropout masks through the shared `Linear(512, 7)` layer during training and averages logits; during `eval()`, executes a single pass (zero extra parameters, zero inference latency).
* **3-Seed Aggregation & Ensemble:** Runs `TRAIN_SEEDS = (42, 43, 44)` with standard `shuffle=True`, aggregates `mean ± std` across all metrics (`multi_seed_summary.csv`), and averages logits across all 3 seeds (single-view & 2-view Flip TTA) on both validation and `RUN_FINAL_TEST`.

---

## 4. Data, Training & Inference Pipeline

| Component | Default Setting (v4 — Direction A) |
|---|---|
| **Deduplication & Split** | Exact pixel `MD5` deduplication (also removing label-conflicting duplicates); `10%` validation split via 64-bit `dHash` `StratifiedGroupKFold` (`24,696` train / `2,738` val) with `SPLIT_FINGERPRINT` |
| **Sampler** | Standard `shuffle=True` without replacement (`sampler_power=0.0`) so every epoch visits 100% of training images while keeping `ECE` calibration clean |
| **Augmentation** | At native `48×48`: `RandomHorizontalFlip(0.5)`, `RandomAffine(±12°, ±8%, 0.9–1.1)`, `ColorJitter(0.25)`; post-normalization: `RandomErasing(p=0.25, value='random')`. Batch-level (`p=0.5`): `50%` MixUp ($\alpha=0.4$) + `50%` CutMix ($\alpha=1.0$) |
| **Optimizer & Schedule** | `AdamW`, `backbone_lr=2e-4`, `head_lr=8e-4`, `llrd=0.8`, `weight_decay=0.03` (automatically `0.0` for all $\le 1$D parameters). Batch `64`, `35` epochs, `3`-epoch warmup then cosine decay (`min_lr_ratio=0.02`), AMP `FP16`, `clip_grad_norm_(1.0)` |
| **Loss & EMA** | `CrossEntropyLoss(label_smoothing=0.05)`, `ModelEMA(decay=0.998)`, early stopping after `10` epochs without Macro-F1 improvement |
| **Evaluation & Test** | Saves per-seed `best_accuracy.pt`, `best_macro_f1.pt`, `val_logits.pt`, `val_tta_logits.pt`; automatically exports **Mean ± Std** and **3-Seed Ensemble** (supports a list of checkpoints in `FINAL_CHECKPOINT` when `RUN_FINAL_TEST = True`) |

---

## 5. Experimental Progression

All runs below share `split_fingerprint = b29031b0e5...` (`2,738` validation images) and `seed = 42` (v4 extends to `42, 43, 44`):

| Version | Key Configuration | Val Acc (Single) | Val Macro-F1 (Single) | Val Acc / F1 (2-view TTA) | Val NLL / ECE | Result Notebook |
|---|---|---:|---:|---:|---:|---|
| Pilot 128 | `128×128`, 2 horizontal bands (Stage 3) | `68.37%` | `63.87%` | — | `0.935` / `0.055` | [128-bands-pilot](results/fer2013-resnet18-128-bands-pilot-2026-11-28.ipynb) |
| Run 1 | `128×128`, Global AvgPool | `68.66%` | `63.88%` | — | `0.900` / `0.036` | [128-global-vs-bands](results/fer2013-resnet18-128-global-vs-bands-2026-11-28.ipynb) |
| Run 2 | `128×128`, Global AvgPool (no CutMix) | `68.04%` | `63.68%` | — | `0.955` / `0.085` | [128-no-cutmix](results/fer2013-resnet18-128-no-cutmix-2026-11-28.ipynb) |
| Run 3 | `224×224`, Global AvgPool (`s2`) | `69.58%` | `65.67%` | — | `0.891` / `0.045` | [224-global-avg](results/fer2013-resnet18-224-global-avg-2026-11-28.ipynb) |
| Run 4 | `224×224`, Global AvgPool (`lr=1e-4`) | `68.12%` | `63.62%` | — | `0.910` / `0.046` | [224-lr1e4](results/fer2013-resnet18-224-lr1e4-2026-11-28.ipynb) |
| Run 5 (Baseline) | `224×224`, Global GeM (`s2`, $p\approx 2.14$) | `69.58%` (Ep 21: `69.91%`) | **`66.40%`** | — | `0.956` / `0.056` | [224-global-gem](results/fer2013-resnet18-224-global-gem-2026-11-28.ipynb) |
| Run v1 | `s1d2` + `CA` + `avg_gem` (`1024`) + train LA `0.45` | `69.94%` | `65.48%` | `70.45%` / **`66.52%`** | `0.905` / `0.043` | [v1-avg-gem-ca-la0p45](results/fer2013-resnet18-224-v1-avg-gem-ca-la0p45-2026-11-28.ipynb) |
| Run v2 | `s1d2` + `ResCA` + `gated_avg_gem` + `MSD 5` | `70.16%` (Ep 25) / `69.98%` (Ep 20) | `65.20%` (6 major classes: `68.17%`) | **`70.56%`** / `65.41%` | `0.894` / **`0.029`** (min `0.870`) | [v2-gated-avg-gem-resca-msd5](results/fer2013-resnet18-224-v2-gated-avg-gem-resca-msd5-2026-11-29.ipynb) |
| Run v3 | v2 + `CosineClassifier` + `Power Sampler 0.20` | **`70.23%`** (Ep 16) / `69.98%` (Ep 27) | `65.16%` (6 major classes: **`68.45%`**) | **`70.56%`** / `65.65%` (+LA) | **`0.882`** (TTA **`0.864`**) / `0.049` | [v3-gated-avg-gem-cos-sp0p2](results/fer2013-resnet18-224-v3-gated-avg-gem-cos-sp0p2-2026-11-29.ipynb) |
| **Run v4 (Direction A)** | **Clean v2 base + `s1d1` (no dilation) + 3-Seed Ensemble** | *Pending* | *Pending* | *Pending* | *Pending* | [fer2013-resnet18-kaggle.ipynb](fer2013-resnet18-kaggle.ipynb) |

---

## 6. Running & Inspecting Results on Kaggle

1. Open [fer2013-resnet18-kaggle.ipynb](fer2013-resnet18-kaggle.ipynb) on Kaggle, attach the `msambare/fer2013` dataset, and enable **GPU (Tesla T4)** and **Internet**.
2. Click **Run All** (default `TRAIN_SEEDS = (42, 43, 44)` takes ~75–85 minutes; set `TRAIN_SEEDS = (42,)` for a quick single-seed comparison). Outputs are saved under `/kaggle/working/resnet18/resnet18_v4_<timestamp>/`.
3. To evaluate on `test/` (`7,178` images, `111` `disgust` samples), set `RUN_FINAL_TEST = True` and assign either a single checkpoint or the 3-checkpoint list (printed at the end of cell 18) to `FINAL_CHECKPOINT`.

Generated files:
* **`best_accuracy.pt`, `best_macro_f1.pt`, `val_logits.pt`, `val_tta_logits.pt`**: EMA weights and validation logits for each seed.
* **`multi_seed_per_run.csv` & `multi_seed_summary.csv`**: per-seed metrics and aggregated **Mean ± Std** statistics.
* **`ensemble_best_<metric>/` & `ensemble_comparison.csv`**: full **3-Seed Ensemble** report (single-view & 2-view Flip TTA) with `delta_pp` comparisons against Run 5.
