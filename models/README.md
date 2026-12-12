# Model weights

Place trained `.pth` checkpoints in this directory or pass `--weights PATH [PATH ...]`
when running `main.py` / `fer`. Trained weight files (`*.pth`, `*.pt`, `*.ckpt`) are
excluded from Git via `.gitignore` to keep the repository lightweight, while all training
configurations (`training.json`), ablation logs, confusion matrices, and test predictions
are tracked under [`notebooks/sym-ddamfn-eac/results/`](../notebooks/sym-ddamfn-eac/results/).

## Obtaining Checkpoints

1. **Pre-trained Releases (if published):** Download trained `.pth` checkpoints from
   [GitHub Releases](https://github.com/SoiBeo1010/DeepLearning-HK261/releases) and place
   them in `models/` (e.g., `models/sym_ddamfn_eac_best.pth` for single-model inference,
   or `models/seed_42.pth`, `models/seed_43.pth`, and `models/seed_44.pth` for 3-seed
   ensembling).
2. **Reproducing from Kaggle:** Run
   [fer2013-sym-ddamfn-eac-kaggle.ipynb](../notebooks/sym-ddamfn-eac/fer2013-sym-ddamfn-eac-kaggle.ipynb)
   with the [`msambare/fer2013`](https://www.kaggle.com/datasets/msambare/fer2013) dataset
   (ODbL v1.0 / DbCL v1.0) on a Kaggle GPU (T4/P100). Each seed saves
   `seed_<seed>/best_checkpoint.pth` (~15 MB) under
   `/kaggle/working/fer2013_<preset>_<timestamp>/`.

`EmotionRecognizer` automatically detects both supported checkpoint formats:

## 1. Primary format — `SymDDAMFN + EAC v3` (Recommended)

Produced by [fer2013-sym-ddamfn-eac-kaggle.ipynb](../notebooks/sym-ddamfn-eac/fer2013-sym-ddamfn-eac-kaggle.ipynb)
(`best_checkpoint.pth`). Expected dictionary payload:
- `model_config`: architecture specification (`backbone`, `image_size`, `use_bsd`, `ddan_*`, etc.)
- `model_state_dict`: `SymDDAMFN.state_dict()` (loaded with `strict=True`)
- `classes`: `["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]`

Input resolution is read automatically from `model_config["image_size"]` (`160×160` for
`effb0_*` presets, `112×112` for `mfn_*` presets). Place a single checkpoint at
`models/sym_ddamfn_eac_best.pth` for default auto-loading via `python main.py`, or pass
multiple seed checkpoints for multi-seed logit ensembling:

```powershell
.\.venv\Scripts\python.exe main.py --weights models/seed_42.pth models/seed_43.pth models/seed_44.pth --tta-flip
```

## 2. Legacy format — `CCT_ResNet`

Place `cct_resnet_fer2013_best.pth` here (fallback default when `sym_ddamfn_eac_best.pth`
is absent) or pass `--weights PATH`. Expected file is the raw `CCT_ResNet.state_dict()`
saved by the archived [local CCT training notebook](../notebooks/archive/cct/fer2013-cct-resnet18-local.ipynb)
(ResNet18 tokenizer, 49 positional tokens, 512-d embedding, 4 Transformer encoder layers,
8 attention heads, 7 classes, `224×224` input). Local checkpoints from the CCT + CBAM
experiment live in `models/cct-cbam/`.
