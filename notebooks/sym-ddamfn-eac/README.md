# FER2013 — SymDDAMFN + EAC (v3)

This [standalone Kaggle notebook](fer2013-sym-ddamfn-eac-kaggle.ipynb) implements **`SymDDAMFN + EAC` (v3)** (`3,696,309` parameters for `effb0`, `1,725,697` parameters for `mfn`) — restoring the clean single-view record-setting training recipe from **Run v1** (`70.64%` Val Acc / `66.45%` Macro-F1) combined with three upgrades motivated by v1 & v2 diagnostics:

1. **Bilateral Symmetry Decomposition (`BSD`):** Horizontally flips intermediate and deep feature maps to explicitly decompose them into a **Symmetric** component $F_{\text{sym}} = \frac{1}{2}(F + \operatorname{Flip}_W(F))$ (compensating for partial occlusion or head yaw) and an **Asymmetric** magnitude $F_{\text{asym}} = \frac{1}{2}\sqrt{(F - \operatorname{Flip}_W(F))^2 + \epsilon}$ (capturing asymmetric expressions such as `disgust`), fused via zero-initialized residuals $\gamma_{\text{sym}} = \gamma_{\text{asym}} = 0$.
2. **Bounded Coordinate Attention `DDAN` + Zero-Mean Decorrelation (v3 Upgrade):** Removes the `softmax(H×W) * (H×W)` spatial scaling that pushed `Head 2` toward the bottom border in v1/v2; restores smooth **$(0, 1)$-bounded Coordinate Attention** following DDAMFN ($M_k = A_h \odot A_w$) + residual fusion $0.5\,F + 0.5\,F_{\text{att}}$ + zero-mean Pearson decorrelation penalty $\operatorname{ReLU}(\rho_{ij}^2 - 0.05)$ (`att_loss_weight = 0.02`), preserving the Exact CAM identity 100%.
3. **Clean v1 Training Recipe (No `CutMix`) + 3-Seed Ensemble:** Disables `CutMix` (`cutmix_share = 0.0`) after v2 demonstrated its conflict with `BSD` symmetry and `EAC`; restores `LR 3e-4 / 1.2e-3`, `LS 0.05`, `MixUp 0.30`, `EAC 0.15`, with a mild increase to `weight_decay = 0.03`. Defaults to **`TRAIN_SEEDS = (42, 43, 44)`** for a **3-seed ensemble at just `3 × 3.70M = 11.09M` parameters — still smaller than a single ResNet-18 (`11.22M`)!** (Set `(42,)` for fast single-seed ablation runs.)
4. **Leakage-Controlled Evaluation Pipeline:** Applies pixel `MD5` deduplication + 64-bit `dHash` `StratifiedGroupKFold` splitting (`SPLIT_FINGERPRINT = b29031b0e5...`), saves `val_logits_single.pt` / `val_logits_tta.pt`, exports `multi_seed_summary.csv`, runs **Temperature Scaling** & **Post-hoc Logit Adjustment** on both `single` and `tta` views, and generates **`bsd_symmetry_maps.png`** & **`ddan_eac_attention_maps.png`** visualizations.

---

## 1. Overall Architecture Diagram

```mermaid
flowchart TD
    A["FER2013 48×48 Grayscale<br/>Augment at 48×48 → Resize 160×160 (EffB0) or 112×112 (MFN)"]
    B["Early Backbone Stages<br/>EffB0 features[:6] (112 ch) or MFN conv1..conv_4 (128 ch)"]
    C["BSD-Mid (optional use_bsd)<br/>F_sym = (F + Flip)/2 · F_asym = |F − Flip|/2 (Zero-Init Residual)"]
    D["Deep Backbone Stages<br/>EffB0 stage 6–7 stride=1 (320 ch, 10×10) or MFN conv_45..6 (512 ch, 7×7)"]
    E["BSD-Deep (optional use_bsd)<br/>Zero-Init Residual Symmetry + Asymmetry Fusion"]
    F["Dual-Direction Attention Network (DDAN)<br/>M = 2 CoordAttHead branches + Attention Diversity Loss"]
    G1["GAP → Multi-Sample Dropout (5×0.3 train) → Linear(C, 7)"]
    G2["Exact CAM = Conv1×1(F_att, W_cls) → (B × 7 × H × W)"]
    H["Training EAC Loss: MSE(CAM(Erase(X)), Flip(CAM(Erase(Flip(X)))))"]

    A --> B --> C --> D --> E --> F
    F --> G1
    F --> G2 --> H
```

---

## 2. Two Preset Families & 4-Row Ablation Matrix

The notebook supports **two compact backbone families**, each providing all **4 controlled presets** needed to build the report's 2×2 ablation table directly:

| Preset | Backbone | Size | Pretrained | `BSD` | `EAC` | Parameters | `CAM` Grid |
|---|---|---:|---|---|---|---:|---|
| `effb0_ddamfn_base` | `EfficientNet-B0` (HiRes `s6=1`) | `160×160` | ImageNet (`torchvision`) | Off | Off | `3,629,701` | `10×10` |
| `effb0_ddamfn_bsd` | `EfficientNet-B0` (HiRes `s6=1`) | `160×160` | ImageNet (`torchvision`) | On | Off | `3,696,309` | `10×10` |
| `effb0_ddamfn_eac` | `EfficientNet-B0` (HiRes `s6=1`) | `160×160` | ImageNet (`torchvision`) | Off | On | `3,629,701` | `10×10` |
| **`effb0_sym_ddamfn_eac` (default)** | `EfficientNet-B0` (HiRes `s6=1`) | `160×160` | ImageNet (`torchvision`) | **On** | **On** | **`3,696,309`** | `10×10` |
| `mfn_ddamfn_base` | `MixedFeatureNet` (original DDAMFN) | `112×112` | From-scratch / `MFN_msceleb` | Off | Off | `1,574,017` | `7×7` |
| `mfn_ddamfn_bsd` | `MixedFeatureNet` (original DDAMFN) | `112×112` | From-scratch / `MFN_msceleb` | On | Off | `1,725,697` | `7×7` |
| `mfn_ddamfn_eac` | `MixedFeatureNet` (original DDAMFN) | `112×112` | From-scratch / `MFN_msceleb` | Off | On | `1,574,017` | `7×7` |
| **`mfn_sym_ddamfn_eac`** | `MixedFeatureNet` (original DDAMFN) | `112×112` | From-scratch / `MFN_msceleb` | **On** | **On** | **`1,725,697`** | `7×7` |

- `effb0_sym_ddamfn_eac` (`~3.70M` params) is **>3× smaller than ResNet-18 (`11.22M`)**, **6.4× smaller than CCT_ResNet (`23.82M`)**, and **7.6× smaller than ConvNeXt-Tiny (`~28M`)**, with automatic 1-click ImageNet weight download on Kaggle.
- `mfn_sym_ddamfn_eac` (`~1.73M` params) implements the original DDAMFN **MixedFeatureNet (`MDConv 3×3/5×5/7×7/9×9`)** architecture at `112×112` (supports 90-epoch from-scratch training or loading face-pretrained `MFN_msceleb.pth` weights via `CFG['backbone_weights_path']`).

---

## 3. Running on Kaggle

1. Import [fer2013-sym-ddamfn-eac-kaggle.ipynb](fer2013-sym-ddamfn-eac-kaggle.ipynb) into Kaggle and attach the `msambare/fer2013` dataset.
2. Enable **GPU (T4 / P100)** and **Internet** (so `torchvision` can download ImageNet-pretrained `EfficientNet-B0` weights for `effb0` presets; from-scratch `mfn` presets run fully offline).
3. In cell 3, choose the desired `EXPERIMENT` (default `effb0_sym_ddamfn_eac`) and keep `RUN_FINAL_TEST = False` during validation comparisons.
4. Click **Run All**. During training, the notebook displays a live per-batch `tqdm` progress bar (`loss`, `eac`, `acc`) and logs per-epoch summaries (`Val Acc`, `Macro-F1`, `NLL`, `ECE`, `LR`, elapsed time, `★ Saved best`). Artifacts are saved under `/kaggle/working/fer2013_<preset>_<timestamp>/`:
   - `best_checkpoint.pth`, `history.csv`, `training.json`, `split_manifest.csv`
   - `val_single_*`, `val_tta_*`, `val_posthoc_logit_adj.csv`, `latency_benchmark.json`
   - **`bsd_symmetry_maps.png`** & **`ddan_eac_attention_maps.png`**: qualitative figures ready for reports and slides.
5. After locking the winning configuration and optimal `POSTHOC_TAU` from `val_posthoc_logit_adj.csv`, set `RUN_FINAL_TEST = True` once to evaluate on `test/`.
6. **Running under the official FER2013 literature protocol (`Training 28,709 / Val PublicTest 3,589 / Test PrivateTest 3,589` + `10-Crop TTA`) on `msambare/fer2013`:**
   - In cell 3, set `OFFICIAL_FER2013_SPLIT = True` (recommended: `EXPERIMENT = 'effb0_ddamfn_eac'` — the ablation winner without BSD, `3.63M` params/model).
   - In the final cell, set `RUN_FINAL_TEST = True` (`TEST_USE_TEN_CROP` automatically defaults to `True` when `OFFICIAL_FER2013_SPLIT = True`).
   - The notebook automatically separates `PublicTest_*.jpg` as Validation and `PrivateTest_*.jpg` as Final Test, exporting both **`privatetest_ens3_breakdown.csv`** (Single-View) and **`privatetest_ens3_10crop_breakdown.csv`** (10-Crop TTA, covering `all`, `no_exact_duplicates`, and `no_near_duplicates` for every individual seed and the ensemble).

---

## 4. Experimental Results on FER2013

All runs below share `split_fingerprint = b29031b0e5...` (`24,696` train / `2,738` clean `MD5`/`dHash`-deduplicated val, `seed = 42`):

| Version | Preset & Configuration | Params | Val Acc (Single) | Val Macro-F1 (Single) | Val Acc / F1 (2-view TTA) | Val NLL / ECE | Speed (T4) | Result Notebook |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Run v1** | `effb0_sym_ddamfn_eac` (`160×160`, `BSD` + `DDAN` + `EAC 0.15`, Ep 15) | `3,696,377` | **`70.64%`** | **`66.45%`** *(6 major classes: `68.64%`)* | `70.31%` / `65.69%` *(+LA `τ=0.3`: `70.45%` / `66.07%`)* | `0.899 / 0.069` *(T-scaled: `0.893 / 0.058`)* | `0.87 ms/img` (b64) | [effb0-160-v1](results/fer2013-sym-ddamfn-eac-effb0-160-v1-2026-11-30.ipynb) |
| **Run v2** | `effb0_sym_ddamfn_eac` v2 (Sync `CutMix` + `EAC 0.25` + `LS 0.08` + `LR 2e-4`, Ep 29 — *over-regularized & `CutMix × BSD/EAC` conflict*) | `3,696,377` | `69.69%` | `65.32%` *(angry `66.67%`)* | `69.91%` / `65.30%` *(+LA `τ=0.4`: `69.76%` / `66.10%`)* | `0.920 / 0.055` *(Ep 40 ECE: `0.049`)* | `0.89 ms/img` (b64) | [effb0-160-v2](results/fer2013-sym-ddamfn-eac-effb0-160-v2-2026-12-01.ipynb) |
| **Run v3 (1 seed)** | `effb0_sym_ddamfn_eac` v3 (Bounded `DDAN` + v1 recipe w/o `CutMix`, `WD 0.03`, Ep 17 — *best Val `Macro-F1` & `disgust`*) | `3,696,309` | `70.12%` *(+LA `τ=0.1`: `70.16%`)* | **`66.71%`** *(`disgust` **`59.02%`**, Balanced **`64.54%`**)* | `69.94%` / `65.66%` *(+LA `τ=0.1`: `69.94%` / `66.30%`)* | `0.913 / 0.074` *(min `0.878`, T-scaled `0.905 / 0.055`)* | `0.92 ms/img` (b64) | [effb0-160-v3](results/fer2013-sym-ddamfn-eac-effb0-160-v3-2026-12-01.ipynb) |
| **Run v3 (3-Seed Mean ± Std)** | `effb0_sym_ddamfn_eac` v3 (`TRAIN_SEEDS = (42, 43, 44)`, per-seed average) | `3,696,309` | `69.87% ± 0.22%` | `65.72% ± 0.56%` | `70.03% ± 0.26%` / `65.49% ± 0.18%` | `0.900 ± 0.011` / `0.062 ± 0.011` | `0.90 ms/img` (b64) | [effb0-160-v3-3seed-test](results/fer2013-sym-ddamfn-eac-effb0-160-v3-3seed-test-2026-12-01.ipynb) |
| **Run v3 (3-Seed Ensemble)** | **3-seed ensemble (`42, 43, 44`) — `11.09M` total (< 1× ResNet-18 `11.22M`)** | **`11,088,927`** *(3 × 3.70M)* | **`70.89%`** *(+LA `τ=0.5`: **`70.89%`**)* | `65.89%` *(+LA `τ=0.5`: **`66.58%`**, Balanced **`65.75%`**)* | `70.85%` / `66.14%` *(+LA `τ=0.4`: `70.67%` / `66.46%`)* | **`0.854 / 0.044`** *(T=`1.027`: `0.854 / 0.042`)* | `2.69 ms/img` (3× b64) | [effb0-160-v3-3seed-test](results/fer2013-sym-ddamfn-eac-effb0-160-v3-3seed-test-2026-12-01.ipynb) |

### Official Final Test Results (`test/` — `7,178` images, `models = 3`, `tta = False`, `tau = 0.0`)

One-shot final evaluation on FER2013 `test/` with the **v3 3-Seed Ensemble** (single-view, no TTA, no prior adjustment `tau = 0.0`), transparently auditing `493 / 7,178 (6.87%)` inherent exact `MD5` pixel duplicates between the original FER2013 `train/` and `test/` splits:

- **Test Accuracy:** **`72.21%`** (`5,183 / 7,178`) · **Test Macro-F1:** **`70.80%`** · **Balanced Accuracy:** **`69.21%`** · **Composite:** **`71.50%`**
- **Test NLL:** **`0.8234`** · **Test ECE (15 bins):** **`0.0410`**

**Train/test leakage note:** Because `493` test images share exact pixels with `train/`, the model saw them (with labels) during training, which can inflate raw test accuracy. Even under the worst-case assumption that all `493` duplicates were predicted correctly, accuracy on the remaining `6,685` unseen images is still at least `(5,183 − 493) / 6,685 = 70.16%`. `evaluate_final_test` now also exports `test_ens3_breakdown.csv`: test metrics for **each individual seed** and the ensemble across three subsets — `all`, `no_exact_duplicates` (excluding `MD5` copies), and `no_near_duplicates` (also excluding train-matching `dHash` images). In the controlled 3-seed rerun, the ensemble reaches `72.61%` on all test images and `70.89%` excluding the `493` exact duplicates; single-model averages are `70.95%` and `69.26%`. See the [results summary](../../docs/results-sym-ddamfn-eac.md), including the full BSD/EAC ablation matrix.

| Emotion Class | Support | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| `angry` | `958` | `67.58%` | `64.61%` | `66.06%` |
| `disgust` | `111` | **`88.16%`** | `60.36%` | **`71.66%`** |
| `fear` | `1,024` | `65.75%` | `51.56%` | `57.80%` |
| `happy` | `1,774` | `89.12%` | **`90.02%`** | **`89.57%`** |
| `neutral` | `1,233` | `60.21%` | `77.70%` | `67.85%` |
| `sad` | `1,247` | `62.69%` | `59.82%` | `61.22%` |
| `surprise` | `831` | `82.47%` | `80.39%` | **`81.41%`** |
| **Total / Macro avg** | **`7,178`** | **`73.71%`** | **`69.21%`** | **`70.80%`** |

### Official FER2013 Benchmark Results (`OFFICIAL_FER2013_SPLIT = True`, `Training 28,709 / PublicTest 3,589 / PrivateTest 3,589`)

Evaluated on `msambare/fer2013` with `effb0_sym_ddamfn_eac` (`3.70M`/seed, seeds `42, 43, 44`, `split_fingerprint = e6928d99ca...`, result notebook: [effb0-160-v3-official-3seed-privatetest](results/fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb)):
- **Validation (`PublicTest`, `3,589` images):** single-model mean `71.36% ± 0.40%` (`69.95%` Macro-F1); 3-seed ensemble `72.11%` (`70.94%` Macro-F1, ECE `0.0513`).
- **`Training` vs. `PrivateTest` duplicate audit:** `288 / 3,589` (`8.02%`) exact `MD5` pixel copies (`314 / 3,589 = 8.75%` including `dHash` near-duplicates).

| Evaluation Mode (`PrivateTest`) | Model | All (`3,589` images) | Excl. `288` MD5 Duplicates (`3,301`) | Macro-F1 (All / Clean) | NLL / ECE (All) |
|---|---|---:|---:|---:|---:|
| **Single-View (`1×`)** | 1 model (mean ± std) | `72.93% ± 0.48%` | `71.16% ± 0.56%` | `72.68%` / `69.71%` | `0.8231` / `0.0563` |
| **Single-View (`1×`)** | **3-Seed Ensemble (`11.09M`)** | **`73.64%`** | **`71.86%`** | **`73.32%`** / `70.24%` | `0.7784` / `0.0421` |
| **10-Crop TTA (`10×`)** | **1 model (mean ± std)** | **`73.44% ± 0.11%`** | **`71.65% ± 0.17%`** | `72.52%` / `69.29%` | `0.7872` / `0.0427` |
| **10-Crop TTA (`10×`)** | **3-Seed Ensemble (`11.09M`)** | **`74.17%`** | **`72.37%`** | **`73.38%`** / `70.16%` | **`0.7542` / `0.0352`** |

---

## 5. Local Verification (CPU, Synthetic Data)

```powershell
.\.venv\Scripts\python.exe notebooks/sym-ddamfn-eac/verify_notebook.py
```

This script automatically verifies clean notebook formatting (no stored outputs), all 8 presets, the Exact CAM identity (`mean(CAM) + bias == logits`), `BSD` zero-initialization and horizontal flip equivariance, LLRD parameter grouping, two-branch `EAC` gradients, `MD5`/`dHash` deduplication, 1-channel disk caching, end-to-end training for both `mfn_sym_ddamfn_eac` and `effb0_sym_ddamfn_eac`, `BSD / DDAN / EAC` visualization exports, per-seed and `MD5`/`dHash` duplicate-free test breakdowns, `OFFICIAL_FER2013_SPLIT` (`Train/PublicTest/PrivateTest`) + `10-Crop TTA`, EMA checkpoint reloading, and guarantees that no other notebooks in the repository are modified.
