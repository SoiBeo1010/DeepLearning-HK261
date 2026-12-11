"""Loss functions, EMA tracking, and synchronized batch augmentations for SymDDAMFN + EAC."""

from __future__ import annotations

import copy
import math
import random
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class ModelEMA:
    """Exponential Moving Average of model weights with exponential warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.998) -> None:
        self.ema = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 200.0))
        model_state = model.state_dict()
        for key, ema_val in self.ema.state_dict().items():
            src = model_state[key].detach()
            if ema_val.dtype.is_floating_point:
                ema_val.mul_(d).add_(src, alpha=1.0 - d)
            else:
                ema_val.copy_(src)


def batch_random_erasing(
    images: torch.Tensor,
    p: float = 0.35,
    scale: tuple[float, float] = (0.04, 0.20),
    ratio: tuple[float, float] = (0.3, 3.3),
) -> torch.Tensor:
    """Independent per-image Random Erasing on a normalized batch tensor."""
    if p <= 0.0:
        return images
    out = images.clone()
    b, _, h, w = out.shape
    area = float(h * w)
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for idx in range(b):
        if random.random() >= p:
            continue
        for _ in range(10):
            erase_area = area * random.uniform(scale[0], scale[1])
            aspect = math.exp(random.uniform(log_ratio[0], log_ratio[1]))
            eh = int(round(math.sqrt(erase_area * aspect)))
            ew = int(round(math.sqrt(erase_area / aspect)))
            if 1 <= eh < h and 1 <= ew < w:
                top = random.randint(0, h - eh)
                left = random.randint(0, w - ew)
                out[idx, :, top : top + eh, left : left + ew] = 0.0
                break
    return out


def apply_synchronized_mix(
    images: torch.Tensor,
    targets: torch.Tensor,
    *,
    mix_probability: float = 0.30,
    mixup_alpha: float = 0.30,
    cutmix_alpha: float = 1.0,
    cutmix_share: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply MixUp/CutMix before splitting views so EAC flip targets stay aligned."""
    if mix_probability <= 0 or random.random() >= mix_probability or images.size(0) < 2:
        return images, targets, targets, 1.0
    perm = torch.randperm(images.size(0), device=images.device)
    use_cutmix = cutmix_share > 0 and random.random() < cutmix_share
    if use_cutmix:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        _, _, h, w = images.shape
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
        cut_w = int(round(w * cut_ratio))
        cut_h = int(round(h * cut_ratio))
        cx = random.randint(0, w - 1)
        cy = random.randint(0, h - 1)
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - float((x2 - x1) * (y2 - y1)) / float(h * w)
        return mixed, targets, targets[perm], lam
    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
    mixed = lam * images + (1.0 - lam) * images[perm]
    return mixed, targets, targets[perm], lam


def current_eac_weight(
    epoch: int, *, use_eac: bool = True, eac_weight: float = 0.15, warmup_epochs: int = 3
) -> float:
    """Linear warmup schedule for the EAC loss weight."""
    if not use_eac or eac_weight <= 0:
        return 0.0
    if warmup_epochs <= 0:
        return float(eac_weight)
    return float(eac_weight) * min(1.0, epoch / float(warmup_epochs))


class SymDDAMFNEACLoss(nn.Module):
    """Joint CE (label smoothing + optional logit adjustment) + DDAN + EAC CAM MSE loss."""

    def __init__(
        self,
        class_counts: Sequence[int | float],
        label_smoothing: float = 0.05,
        logit_adj_tau: float = 0.0,
        att_loss_weight: float = 0.02,
    ) -> None:
        super().__init__()
        counts = torch.tensor(list(class_counts), dtype=torch.float32)
        priors = counts / counts.sum().clamp_min(1.0)
        self.register_buffer("log_priors", priors.clamp_min(1e-12).log())
        self.label_smoothing = float(label_smoothing)
        self.logit_adj_tau = float(logit_adj_tau)
        self.att_loss_weight = float(att_loss_weight)

    def _ce_single(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted = logits.float()
        if self.logit_adj_tau > 0:
            adjusted = adjusted + self.logit_adj_tau * self.log_priors.to(adjusted.device)
        return F.cross_entropy(adjusted, targets, label_smoothing=self.label_smoothing)

    def cls_loss(
        self, logits: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: float
    ) -> torch.Tensor:
        if lam == 1.0:
            return self._ce_single(logits, y_a)
        return lam * self._ce_single(logits, y_a) + (1.0 - lam) * self._ce_single(logits, y_b)

    def forward(
        self,
        out_orig: dict[str, Any],
        y_a: torch.Tensor,
        y_b: torch.Tensor,
        lam: float,
        out_flip: dict[str, Any] | None = None,
        eac_weight: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if out_flip is None:
            cls_l = self.cls_loss(out_orig["logits"], y_a, y_b, lam)
            att_l = out_orig["att_loss"].float()
            eac_l = cls_l.new_zeros(())
        else:
            cls_l = 0.5 * (
                self.cls_loss(out_orig["logits"], y_a, y_b, lam)
                + self.cls_loss(out_flip["logits"], y_a, y_b, lam)
            )
            att_l = 0.5 * (out_orig["att_loss"].float() + out_flip["att_loss"].float())
            cam_flip_aligned = torch.flip(out_flip["cam"].float(), dims=[3])
            eac_l = F.mse_loss(out_orig["cam"].float(), cam_flip_aligned)

        total = cls_l + self.att_loss_weight * att_l + float(eac_weight) * eac_l
        return total, cls_l.detach(), att_l.detach(), eac_l.detach()
