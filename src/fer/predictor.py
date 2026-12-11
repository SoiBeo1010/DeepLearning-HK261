"""Model loading and image preprocessing independent of the camera interface.

Supports both primary ``SymDDAMFN + EAC v3`` checkpoints (single model or
multi-seed logit ensemble) and legacy ``CCT_ResNet`` state_dict checkpoints.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import pickle

import cv2
import numpy as np
import torch
from torchvision import transforms

from fer.config import CLASS_NAMES, EMOTION_LABELS, IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD
from fer.model import CCT_ResNet
from fer.sym_ddamfn import SymDDAMFN


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name not in {"cpu", "cuda", "mps"}:
        raise ValueError("Device must be one of: auto, cpu, cuda, mps.")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or install CUDA-enabled PyTorch.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable. Use --device cpu.")
    return torch.device(name)


def build_preprocess(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


def _normalize_checkpoints(
    checkpoint: Path | str | Sequence[Path | str],
) -> tuple[Path, ...]:
    if isinstance(checkpoint, (str, Path)):
        paths = (Path(checkpoint),)
    else:
        paths = tuple(Path(item) for item in checkpoint)
    if not paths:
        raise ValueError("At least one checkpoint path must be provided.")
    return tuple(path.expanduser().resolve() for path in paths)


def _load_single_checkpoint(
    checkpoint: Path,
    num_classes: int,
) -> tuple[torch.nn.Module, str, int]:
    """Auto-detect and load either a SymDDAMFN payload or a legacy CCT_ResNet state_dict."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "model_config" in payload and "model_state_dict" in payload:
        ckpt_classes = payload.get("classes", CLASS_NAMES)
        model = SymDDAMFN(
            payload["model_config"],
            pretrained=False,
            num_classes=len(ckpt_classes),
        )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        return model, "sym_ddamfn", model.image_size

    model = CCT_ResNet(num_classes=num_classes)
    model.load_state_dict(payload, strict=True)
    return model, "cct_resnet", IMAGE_SIZE


def _extract_logits(output: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    if isinstance(output, dict):
        return output["logits"]
    return output


class EmotionRecognizer:
    def __init__(
        self,
        checkpoint: Path | str | Sequence[Path | str],
        device: str = "auto",
        *,
        tta_flip: bool = False,
    ) -> None:
        checkpoints = _normalize_checkpoints(checkpoint)
        for path in checkpoints:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint not found: {path}. "
                    "Place a SymDDAMFN or CCT_ResNet .pth checkpoint in models/ or pass --weights PATH."
                )

        self.device = resolve_device(device)
        self.labels = EMOTION_LABELS
        self.tta_flip = bool(tta_flip)

        loaded_models: list[torch.nn.Module] = []
        architectures: list[str] = []
        image_sizes: set[int] = set()

        # Load on CPU first to avoid allocating duplicate checkpoint buffers on the GPU.
        for path in checkpoints:
            try:
                model, arch, image_size = _load_single_checkpoint(path, len(self.labels))
            except (
                RuntimeError,
                ValueError,
                TypeError,
                KeyError,
                pickle.UnpicklingError,
                EOFError,
            ) as exc:
                raise ValueError(
                    f"Invalid checkpoint: {path}. Expected a SymDDAMFN checkpoint payload "
                    "or a legacy CCT_ResNet state_dict."
                ) from exc
            loaded_models.append(model.to(self.device).eval())
            architectures.append(arch)
            image_sizes.add(image_size)

        if len(image_sizes) > 1:
            raise ValueError(
                f"Ensemble checkpoints require identical input sizes, got {sorted(image_sizes)}."
            )

        self.models = loaded_models
        self.model = loaded_models[0]
        self.architectures = tuple(architectures)
        self.architecture = architectures[0] if len(set(architectures)) == 1 else "mixed"
        self.image_size = next(iter(image_sizes))
        self.preprocess = build_preprocess(self.image_size)

    @torch.inference_mode()
    def predict(self, face_bgr: np.ndarray) -> Prediction:
        if face_bgr.ndim != 3 or face_bgr.shape[2] != 3 or face_bgr.size == 0:
            raise ValueError("Expected a non-empty BGR face image with three channels.")
        # OpenCV uses BGR; PIL/torchvision expects RGB before grayscale conversion.
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.preprocess(face_rgb).unsqueeze(0).to(self.device)

        models = getattr(self, "models", None) or [self.model]
        tta_flip = bool(getattr(self, "tta_flip", False))
        flipped = torch.flip(tensor, dims=[3]) if tta_flip else None

        logits_sum: torch.Tensor | None = None
        for model in models:
            logits = _extract_logits(model(tensor)).float()
            if flipped is not None:
                logits_flip = _extract_logits(model(flipped)).float()
                logits = 0.5 * (logits + logits_flip)
            logits_sum = logits if logits_sum is None else (logits_sum + logits)

        mean_logits = logits_sum / float(len(models))
        probabilities = mean_logits.softmax(dim=1)
        confidence, index = probabilities.max(dim=1)
        return Prediction(self.labels[index.item()], confidence.item())
