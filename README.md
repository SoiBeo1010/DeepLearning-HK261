# DeepLearning-HK261 — Compact FER2013 Recognition (`SymDDAMFN + EAC v3`)

Course project for **CO3133 — Deep Learning and Applications**: 7-class facial expression recognition on **FER2013** (`angry, disgust, fear, happy, neutral, sad, surprise`) using the compact **`SymDDAMFN + EAC v3`** architecture (`3.70M` parameters per model, `11.09M` for a 3-seed ensemble — still smaller than a single ResNet-18 at `11.22M`), complete with `MD5`/`dHash` duplicate leakage auditing, controlled 2×2 ablations, and a **Springer LNCS** scientific report in [report/main.tex](report/main.tex).

## Key Results

### 1. Official FER2013 Benchmark (`Official Split`: `28,709` Train / `3,589` PublicTest Val / `3,589` PrivateTest)

Trained with `effb0_sym_ddamfn_eac` (`160×160`, seeds `42, 43, 44`, `split_fingerprint = e6928d99ca...`, full execution log in [fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb](notebooks/sym-ddamfn-eac/results/fer2013-sym-ddamfn-eac-effb0-160-v3-official-3seed-privatetest-2026-12-08.ipynb)):

| Evaluation Mode (`PrivateTest`) | Model | Params | All (`3,589`) | Excl. `288` MD5 Duplicates (`3,301`) | Macro-F1 (All / Clean) | ECE (All) |
|---|---|---:|---:|---:|---:|---:|
| Single-View (`1×`) | 1 model (mean ± std) | `3.70M` | `72.93% ± 0.48%` | `71.16% ± 0.56%` | `72.68%` / `69.71%` | `0.0563` |
| Single-View (`1×`) | 3-Seed Ensemble | `11.09M` | `73.64%` | `71.86%` | `73.32%` / `70.24%` | `0.0421` |
| **10-Crop TTA (`10×`)** | **1 model (mean ± std)** | **`3.70M`** | **`73.44% ± 0.11%`** | **`71.65% ± 0.17%`** | `72.52%` / `69.29%` | `0.0427` |
| **10-Crop TTA (`10×`)** | **3-Seed Ensemble** | **`11.09M`** | **`74.17%`** | **`72.37%`** | **`73.38%`** / `70.16%` | **`0.0352`** |

### 2. Leakage-Controlled Protocol & 2×2 Ablation (`24,696` Clean Train / `2,738` Val / `7,178` Combined Test)

All four controlled configurations use 64-bit `dHash` grouped validation splitting (`split_fingerprint = b29031b0e5...`, seeds `42, 43, 44`, shared `MixUp = 0.30`; full breakdown in [docs/results-sym-ddamfn-eac.md](docs/results-sym-ddamfn-eac.md)):

| Configuration | BSD | EAC | Val Acc (1 model) | Val Macro-F1 | Val Acc (3-seed ens) |
|---|---|---|---:|---:|---:|
| `effb0_ddamfn_base` | Off | Off | `68.82% ± 0.42%` | `64.16% ± 0.96%` | `71.04%` |
| `effb0_ddamfn_bsd` | On | Off | `68.88% ± 0.29%` | `64.31% ± 0.88%` | `70.23%` |
| **`effb0_ddamfn_eac`** | **Off** | **On** | **`70.25% ± 0.56%`** | `65.68% ± 0.60%` | **`71.62%`** |
| `effb0_sym_ddamfn_eac` | On | On | `69.81% ± 0.27%` | **`65.71% ± 0.64%`** | `70.82%` |

- **EAC** consistently improves single-model accuracy by **`+0.93` to `+1.42` pp** across all 6 seed pairs and reduces ECE by ~33%, whereas **BSD** yields no measurable gain (`+0.06` / `−0.44` pp) due to unaligned head poses in FER2013.
- On the combined `7,178`-image test set (Protocol A), `effb0_sym_ddamfn_eac` achieves `70.95% ± 0.31%` (single model) and `72.61%` (3-seed ensemble); after removing **`493` exact MD5 pixel duplicates** shared with training, accuracy drops to `69.26%` / `70.89%` — clearly quantifying the inherent **~1.7 pp** inflation in FER2013 (and **~1.8 pp** on `PrivateTest` with `288` duplicates).

## Project Structure

```text
DL/
├── main.py                      # CLI entry point for webcam / static image inference
├── src/fer/                     # Installable & tested Python package
│   ├── sym_ddamfn.py            # SymDDAMFN + EAC v3 architecture (EffB0-HiRes, MFN, BSD, Bounded DDAN)
│   ├── losses.py                # SymDDAMFNEACLoss, ModelEMA, synchronized MixUp/CutMix & Erasing
│   ├── data.py                  # MD5/dHash deduplication, Official Split, 10-Crop TTA & ECE/Macro-F1
│   ├── predictor.py             # EmotionRecognizer auto-detecting SymDDAMFN (1/3 seeds) & CCT_ResNet
│   ├── app.py                   # Webcam / image CLI app + Haar Cascade + --tta-flip
│   ├── config.py                # Class constants, image sizes & InferenceConfig
│   ├── model.py                 # Legacy CCT_ResNet model (kept for backward compatibility)
│   └── training.py              # Legacy local CCT_ResNet training pipeline
├── notebooks/
│   ├── sym-ddamfn-eac/          # Primary research notebook (1-click Kaggle), verify_notebook.py & results/
│   └── archive/                 # 5 earlier exploratory families (ResNet-18, ConvNeXt-MRA, CCT, Custom CNN, Pair Correction)
├── report/                      # Springer LNCS scientific report (main.tex, references.bib, figures/)
├── docs/                        # Ablation summaries, internal reviews & legacy CCT architecture docs
├── models/                      # Local checkpoint directory (gitignored) & weight format guide
├── tests/                       # Unit tests for SymDDAMFN, losses, data, predictor, CLI & training
├── pyproject.toml
├── requirements.txt
└── requirements-notebook.txt
```

| Component | Role | Links |
|---|---|---|
| **SymDDAMFN + EAC v3 (Primary)** | Core research model in the report (Protocol A & B) | [Kaggle Notebook](notebooks/sym-ddamfn-eac/fer2013-sym-ddamfn-eac-kaggle.ipynb) · [README](notebooks/sym-ddamfn-eac/README.md) |
| **Springer LNCS Report** | Complete LaTeX manuscript, 30 citations, 4 figures | [main.tex](report/main.tex) · [README](report/README.md) |
| **Archived Experiments** | 5 model families explored prior to selecting SymDDAMFN | [notebooks/archive/README.md](notebooks/archive/README.md) |

## Installation

Verified on **Python 3.13**, PyTorch 2.11, and torchvision 0.26 (Windows). The `fer` package supports Python `>= 3.10`.

```powershell
git clone https://github.com/SoiBeo1010/DeepLearning-HK261.git
cd DeepLearning-HK261
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

For lightweight webcam/image inference only, install `requirements.txt` instead of `requirements-notebook.txt`. On Python versions other than 3.13, use `pip install -e ".[train]"`.

## Dataset Access & License

All experiments use the **FER2013** dataset (`35,887` grayscale `48×48` facial images across 7 emotion classes), originally introduced in the [ICML 2013 Challenges in Representation Learning](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge) (Goodfellow et al., 2015) and packaged on Kaggle as [`msambare/fer2013`](https://www.kaggle.com/datasets/msambare/fer2013).

- **License:** Distributed on Kaggle under the **Open Data Commons Open Database License (ODbL v1.0)** and **Database Contents License (DbCL v1.0)** (*Database: Open Database, Contents: Database Contents*). Raw dataset images are **not redistributed** in this repository to respect dataset licensing and repository size limits.
- **Kaggle (recommended for training):** Attach [`msambare/fer2013`](https://www.kaggle.com/datasets/msambare/fer2013) via *Add Input* in Kaggle; the notebook automatically detects `/kaggle/input/**/train/angry`.
- **Local download (optional):** Install the Kaggle CLI with your API token and download into `data/`:
  ```powershell
  kaggle datasets download -d msambare/fer2013 -p data --unzip
  ```
  This extracts `data/train/<emotion>/` and `data/test/<emotion>/`.

## Local Inference (Webcam / Static Image)

`EmotionRecognizer` and the CLI (`main.py` / `fer`) automatically detect checkpoint formats:
- **`SymDDAMFN + EAC v3` checkpoints** (saved from Kaggle as `best_checkpoint.pth`, containing `model_config` + `model_state_dict`, `160×160` input for `effb0` or `112×112` for `mfn`) — supports passing **one or multiple checkpoints** via `--weights` for **3-seed logit ensembling** combined with `--tta-flip`.
- **Legacy `CCT_ResNet` checkpoints** (raw `state_dict`, `224×224` input, fallback default if `models/cct_resnet_fer2013_best.pth` is present).

Binary model weights (`*.pth`, `*.pt`, `*.ckpt`) are excluded from Git via `.gitignore`. Published checkpoints can be downloaded from [GitHub Releases](https://github.com/SoiBeo1010/DeepLearning-HK261/releases) (when attached) or reproduced directly via the Kaggle notebook below; see [models/README.md](models/README.md) for checkpoint formats and file placement.

```powershell
# Run with a single SymDDAMFN + EAC v3 checkpoint (auto-uses 160x160)
.\.venv\Scripts\python.exe main.py --weights models/sym_ddamfn_eac_best.pth

# Run 3-seed logit ensemble + flip TTA on a static image (no webcam window)
.\.venv\Scripts\python.exe main.py `
  --weights models/seed_42.pth models/seed_43.pth models/seed_44.pth `
  --tta-flip --image data/example.jpg --output outputs/result.jpg --min-face-size 40

# Run with defaults (auto-loads models/sym_ddamfn_eac_best.pth if present, else falls back to CCT_ResNet)
.\.venv\Scripts\python.exe main.py --camera 0 --device auto
```

## Reproducing Experiments on Kaggle

The notebook [fer2013-sym-ddamfn-eac-kaggle.ipynb](notebooks/sym-ddamfn-eac/fer2013-sym-ddamfn-eac-kaggle.ipynb) is self-contained for 1-click execution on Kaggle GPUs (T4/P100) with the `msambare/fer2013` dataset:

1. **Protocol A (Leakage-Controlled 2×2 Ablation):** Keep `OFFICIAL_FER2013_SPLIT = False`, select `EXPERIMENT` from the 4 presets `effb0_ddamfn_{base,bsd,eac}` and `effb0_sym_ddamfn_eac`, with `TRAIN_SEEDS = (42, 43, 44)`.
2. **Protocol B (Official FER2013 Benchmark + 10-Crop TTA):** Set `OFFICIAL_FER2013_SPLIT = True` in cell 3 and `RUN_FINAL_TEST = True` in the final cell. The notebook automatically splits `PublicTest_*` for validation (`3,589`) and `PrivateTest_*` for test (`3,589`), outputting both full and duplicate-free breakdowns (excluding `288` MD5 duplicates).

See [notebooks/sym-ddamfn-eac/README.md](notebooks/sym-ddamfn-eac/README.md) for full details.

## Testing & Verification

```powershell
# 1. Full unit test suite for src/fer/ (SymDDAMFN, BSD, DDAN, EAC, data, CLI & legacy CCT)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. End-to-end verification of the Kaggle notebook on CPU with synthetic data
.\.venv\Scripts\python.exe notebooks/sym-ddamfn-eac/verify_notebook.py

# 3. Check installed package dependency consistency
.\.venv\Scripts\python.exe -m pip check
```

## Attribution & Contributions

To maintain transparency between reused components and our own implementation:
- **Reused components / standard libraries:** `EfficientNet-B0` and `ResNet-18` backbones from `torchvision` (ImageNet initialization); `MixConv` / `MixedFeatureNet` and Coordinate Attention concepts from DDAMFN (Zhang et al., 2023); Erasing Attention Consistency loss (EAC, Zhang et al., ECCV 2022); OpenCV Haar Cascade face detector.
- **Team-designed and implemented components:** High-resolution `EfficientNet-B0` variant preserving a `10×10` grid (`stage 6 stride=1`), zero-initialized flip-equivariant `BilateralSymmetryDecomposition (BSD)` module, `Bounded DDAN v3` with residual fusion and zero-mean Pearson decorrelation penalty, `MD5`/`dHash` pixel duplicate auditing across both train/val and test splits (`Protocol A & B`), parallel clean/full `10-Crop TTA` evaluation, modular Python package `src/fer/`, automated verification suite `tests/` + `verify_notebook.py`, and the Springer LNCS manuscript in `report/`.
