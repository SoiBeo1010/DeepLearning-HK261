"""Leakage-audited FER2013 data utilities, 10-crop transforms, and calibration metrics."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from fer.config import CLASS_NAMES, NORMALIZE_MEAN, NORMALIZE_STD


def decode_gray_array(path: str | Path) -> np.ndarray:
    """Decode an image into a contiguous 1-channel uint8 grayscale array."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8).copy()


def compute_pixel_md5_and_dhash(gray_array: np.ndarray) -> tuple[str, str]:
    """Compute exact pixel MD5 and 64-bit perceptual difference hash (dHash)."""
    md5 = hashlib.md5(gray_array.tobytes()).hexdigest()
    small = np.asarray(
        Image.fromarray(gray_array, mode="L").resize((9, 8), Image.Resampling.BILINEAR),
        dtype=np.int16,
    )
    diff = (small[:, 1:] > small[:, :-1]).reshape(-1)
    bits = 0
    for bit in diff:
        bits = (bits << 1) | int(bit)
    return md5, f"{bits:016x}"


def deduplicate_samples(
    samples: Sequence[tuple[str | Path, int]],
    *,
    enabled: bool = True,
) -> tuple[list[int], list[str], dict[str, Any]]:
    """Remove exact same-label and conflicting-label pixel duplicates; return dHash groups."""
    n = len(samples)
    if not enabled:
        return (
            list(range(n)),
            [str(i) for i in range(n)],
            {
                "deduplicate_enabled": False,
                "raw_train_pool": n,
                "kept_samples": n,
                "removed_same_label_exact_duplicates": 0,
                "removed_conflicting_label_exact_duplicates": 0,
                "unique_dhash_groups": n,
            },
        )

    md5_to_indices: dict[str, list[tuple[int, int]]] = {}
    dhashes: dict[int, str] = {}
    for idx, (path, label) in enumerate(samples):
        md5, dhash = compute_pixel_md5_and_dhash(decode_gray_array(path))
        md5_to_indices.setdefault(md5, []).append((idx, int(label)))
        dhashes[idx] = dhash

    kept_indices: list[int] = []
    removed_same_label = 0
    removed_conflict = 0
    for items in md5_to_indices.values():
        labels = {label for _, label in items}
        if len(labels) > 1:
            removed_conflict += len(items)
        else:
            kept_indices.append(items[0][0])
            removed_same_label += len(items) - 1

    kept_indices.sort()
    groups = [dhashes[idx] for idx in kept_indices]
    report = {
        "deduplicate_enabled": True,
        "raw_train_pool": n,
        "kept_samples": len(kept_indices),
        "removed_same_label_exact_duplicates": removed_same_label,
        "removed_conflicting_label_exact_duplicates": removed_conflict,
        "unique_dhash_groups": len(set(groups)),
    }
    return kept_indices, groups, report


def split_official_fer2013_indices(
    samples: Sequence[tuple[str | Path, int]],
) -> tuple[list[int], list[int]]:
    """Split ``PublicTest_*`` and ``PrivateTest_*`` indices from ``msambare/fer2013/test/``."""
    public_idx, private_idx = [], []
    for idx, (path, _) in enumerate(samples):
        name = Path(path).name
        if name.startswith("PublicTest_"):
            public_idx.append(idx)
        elif name.startswith("PrivateTest_"):
            private_idx.append(idx)
    if not public_idx or not private_idx:
        raise ValueError(
            "Expected PublicTest_* and PrivateTest_* filename prefixes in test/ "
            "(available in Kaggle dataset msambare/fer2013)."
        )
    return public_idx, private_idx


class TenCropToTensor:
    """Picklable callable stacking 10 PIL crops into a normalized (10, 3, H, W) tensor."""

    def __init__(
        self,
        mean: tuple[float, float, float] = NORMALIZE_MEAN,
        std: tuple[float, float, float] = NORMALIZE_STD,
    ) -> None:
        self.crop_tf = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def __call__(self, crops: Sequence[Image.Image]) -> torch.Tensor:
        return torch.stack([self.crop_tf(crop) for crop in crops], dim=0)


def build_ten_crop_transform(image_size: int = 160, scale: float = 1.125) -> transforms.Compose:
    """Build standard 10-crop evaluation transform (Resize -> TenCrop -> ImageNet norm)."""
    if scale < 1.0:
        raise ValueError("ten_crop scale must be >= 1.0.")
    resize_to = max(image_size, int(round(image_size * float(scale))))
    return transforms.Compose(
        [
            transforms.Resize(
                (resize_to, resize_to),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.TenCrop(image_size),
            TenCropToTensor(NORMALIZE_MEAN, NORMALIZE_STD),
        ]
    )


def compute_ece(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error (Guo et al., ICML 2017)."""
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(targets).float()
    bins = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    ece = probs.new_zeros(())
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (
            (confidences > lo) & (confidences <= hi)
            if i > 0
            else (confidences >= lo) & (confidences <= hi)
        )
        if mask.any():
            ece = ece + mask.float().mean() * (
                accuracies[mask].mean() - confidences[mask].mean()
            ).abs()
    return float(ece.item())


def compute_metrics_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = len(CLASS_NAMES),
) -> dict[str, float]:
    """Compute NLL, 15-bin ECE, accuracy, macro-F1, balanced accuracy, and composite."""
    logits_f = logits.float().cpu()
    targets_l = targets.long().cpu()
    nll = float(F.cross_entropy(logits_f, targets_l).item())
    probs = logits_f.softmax(dim=1)
    ece = compute_ece(probs, targets_l)
    preds = logits_f.argmax(dim=1).numpy()
    true = targets_l.numpy()

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (true, preds), 1)
    tp = np.diag(cm).astype(float)
    supports = cm.sum(axis=1).astype(float)
    pred_counts = cm.sum(axis=0).astype(float)
    recalls = np.divide(tp, supports, out=np.zeros(num_classes), where=supports > 0)
    precs = np.divide(tp, pred_counts, out=np.zeros(num_classes), where=pred_counts > 0)
    denom = precs + recalls
    f1s = np.divide(2.0 * precs * recalls, denom, out=np.zeros(num_classes), where=denom > 0)

    acc = float(np.mean(true == preds))
    macro_f1 = float(f1s.mean())
    bal_acc = float(recalls[supports > 0].mean()) if (supports > 0).any() else 0.0
    return {
        "nll": nll,
        "ece": ece,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "composite": 0.5 * acc + 0.5 * macro_f1,
    }
