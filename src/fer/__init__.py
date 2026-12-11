"""Facial emotion recognition on FER2013 (SymDDAMFN + EAC v3 & legacy CCT + ResNet18)."""

from fer.config import CLASS_NAMES, EMOTION_LABELS
from fer.losses import ModelEMA, SymDDAMFNEACLoss
from fer.model import CCT_ResNet
from fer.predictor import EmotionRecognizer, Prediction
from fer.sym_ddamfn import (
    SYM_DDAMFN_DEFAULT_SPEC,
    SYM_DDAMFN_PRESETS,
    SymDDAMFN,
    build_sym_ddamfn,
    load_sym_ddamfn_checkpoint,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CLASS_NAMES",
    "EMOTION_LABELS",
    "SYM_DDAMFN_DEFAULT_SPEC",
    "SYM_DDAMFN_PRESETS",
    "SymDDAMFN",
    "build_sym_ddamfn",
    "load_sym_ddamfn_checkpoint",
    "ModelEMA",
    "SymDDAMFNEACLoss",
    "CCT_ResNet",
    "EmotionRecognizer",
    "Prediction",
]
