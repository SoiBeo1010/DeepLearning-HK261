# Model weights

Place trained `.pth` checkpoints in this directory or pass `--weights PATH [PATH ...]`
when running `main.py` / `fer`. Trained weight files (`*.pth`, `*.pt`, `*.ckpt`) are
excluded from Git via `.gitignore`.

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
