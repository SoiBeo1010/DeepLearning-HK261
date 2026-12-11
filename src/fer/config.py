"""Shared configuration for FER2013 training, evaluation, and inference."""

from dataclasses import dataclass
from pathlib import Path


# torchvision.datasets.ImageFolder assigns indices in alphabetical folder order.
CLASS_NAMES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
EMOTION_LABELS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
IMAGE_SIZE = 224  # Legacy CCT + ResNet18 input resolution.
SYM_DDAMFN_IMAGE_SIZE = 160  # Primary SymDDAMFN + EAC v3 (EffB0-HiRes) input resolution.
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)
DEFAULT_SYM_DDAMFN_CHECKPOINT = Path("models/sym_ddamfn_eac_best.pth")
DEFAULT_CHECKPOINT = Path("models/cct_resnet_fer2013_best.pth")


@dataclass(frozen=True)
class InferenceConfig:
    checkpoint: Path = DEFAULT_CHECKPOINT
    device: str = "auto"
    camera: int = 0
    mirror: bool = True
    min_face_size: int = 100
    checkpoints: tuple[Path, ...] = ()
    tta_flip: bool = False

    def __post_init__(self) -> None:
        if self.camera < 0:
            raise ValueError("Camera index must be zero or greater.")
        if self.min_face_size < 1:
            raise ValueError("Minimum face size must be greater than zero.")

    @property
    def resolved_checkpoints(self) -> tuple[Path, ...]:
        return self.checkpoints if self.checkpoints else (self.checkpoint,)
