"""SymDDAMFN + EAC v3 architecture for compact FER2013 recognition.

Attribution of reused vs. team-designed components:
- Reused / adapted:
  - EfficientNet-B0 (Tan & Le, ICML 2019) via torchvision, adapted with stride=1 at
    stage 6 and truncated before the 1280-ch head to retain a 10x10 grid at 160x160.
  - MixedFeatureNet / MDConv (MixConv, Tan & Le, BMVC 2019; DDAMFN, Zhang et al., 2023).
  - Coordinate Attention (Hou et al., CVPR 2021), Exact CAM (Zhou et al., CVPR 2016),
    and Multi-Sample Dropout (Inoue, 2019).
- Team-designed / modified:
  - BilateralSymmetryDecomposition (BSD): zero-initialized, flip-equivariant symmetric
    and asymmetric feature decomposition blocks at mid and deep stages.
  - Bounded DualDirectionAttentionNet (v3): bounded Coordinate Attention heads with
    residual fusion and soft-margin zero-mean Pearson spatial decorrelation loss.

Parameter names and state_dict layout match ``fer2013-sym-ddamfn-eac-kaggle.ipynb``
with ``strict=True`` so Kaggle checkpoints load directly for local inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models

from fer.config import CLASS_NAMES

SYM_DDAMFN_DEFAULT_SPEC: dict[str, Any] = {
    "backbone": "effb0",
    "image_size": 160,
    "effb0_high_res_stage6": True,
    "ddan_heads": 2,
    "ddan_reduction": 32,
    "ddan_diversity_margin": 0.05,
    "ddan_residual_alpha": 0.50,
    "use_bsd": True,
    "bsd_mid_reduction": 4,
    "bsd_deep_reduction": 8,
    "dropout": 0.30,
    "ms_dropout_samples": 5,
}

SYM_DDAMFN_PRESETS: dict[str, dict[str, Any]] = {
    "effb0_ddamfn_base": {
        **SYM_DDAMFN_DEFAULT_SPEC,
        "backbone": "effb0",
        "image_size": 160,
        "use_bsd": False,
        "use_eac": False,
    },
    "effb0_ddamfn_bsd": {
        **SYM_DDAMFN_DEFAULT_SPEC,
        "backbone": "effb0",
        "image_size": 160,
        "use_bsd": True,
        "use_eac": False,
    },
    "effb0_ddamfn_eac": {
        **SYM_DDAMFN_DEFAULT_SPEC,
        "backbone": "effb0",
        "image_size": 160,
        "use_bsd": False,
        "use_eac": True,
    },
    "effb0_sym_ddamfn_eac": {
        **SYM_DDAMFN_DEFAULT_SPEC,
        "backbone": "effb0",
        "image_size": 160,
        "use_bsd": True,
        "use_eac": True,
    },
    "mfn_ddamfn_base": {
        **SYM_DDAMFN_DEFAULT_SPEC,
        "backbone": "mfn",
        "image_size": 112,
        "use_bsd": False,
        "use_eac": False,
    },
    "mfn_ddamfn_bsd": {
        **SYM_DDAMFN_DEFAULT_SPEC,
        "backbone": "mfn",
        "image_size": 112,
        "use_bsd": True,
        "use_eac": False,
    },
    "mfn_ddamfn_eac": {
        **SYM_DDAMFN_DEFAULT_SPEC,
        "backbone": "mfn",
        "image_size": 112,
        "use_bsd": False,
        "use_eac": True,
    },
    "mfn_sym_ddamfn_eac": {
        **SYM_DDAMFN_DEFAULT_SPEC,
        "backbone": "mfn",
        "image_size": 112,
        "use_bsd": True,
        "use_eac": True,
    },
}


def _split_channels(num_channels: int, num_groups: int) -> list[int]:
    splits = [num_channels // num_groups for _ in range(num_groups)]
    splits[0] += num_channels - sum(splits)
    return splits


class MDConv(nn.Module):
    """Mixed Depthwise Convolution (MixConv) used in MixedFeatureNet."""

    def __init__(
        self,
        channels: int,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.split_channels = _split_channels(channels, len(kernel_sizes))
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(
                    c,
                    c,
                    kernel_size=k,
                    stride=stride,
                    padding=k // 2,
                    groups=c,
                    bias=False,
                )
                for c, k in zip(self.split_channels, kernel_sizes)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.convs) == 1:
            return self.convs[0](x)
        chunks = torch.split(x, self.split_channels, dim=1)
        return torch.cat([conv(chunk) for conv, chunk in zip(self.convs, chunks)], dim=1)


class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm2d -> PReLU block used in MixedFeatureNet."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_c, out_c, kernel_size, stride, padding, groups=groups, bias=False
        )
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.PReLU(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class MixDepthWiseBlock(nn.Module):
    """Inverted bottleneck with mixed depthwise kernels."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        expand_c: int,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        stride: int = 1,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.residual = residual and (in_c == out_c) and (stride == 1)
        self.conv = ConvBlock(in_c, expand_c, kernel_size=1, stride=1, padding=0)
        self.conv_dw = MDConv(expand_c, kernel_sizes=kernel_sizes, stride=stride)
        self.bn_dw = nn.BatchNorm2d(expand_c)
        self.act_dw = nn.PReLU(expand_c)
        self.project = nn.Sequential(
            nn.Conv2d(expand_c, out_c, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = self.act_dw(self.bn_dw(self.conv_dw(out)))
        out = self.project(out)
        return x + out if self.residual else out


class MixResidualStage(nn.Module):
    """Sequence of residual MixDepthWiseBlock layers."""

    def __init__(
        self,
        channels: int,
        num_blocks: int,
        expand_c: int,
        kernel_sizes: tuple[int, ...] = (3, 5),
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                MixDepthWiseBlock(
                    channels,
                    channels,
                    expand_c,
                    kernel_sizes=kernel_sizes,
                    stride=1,
                    residual=True,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class MixedFeatureNetBackbone(nn.Module):
    """DDAMFN MixedFeatureNet backbone returning 128-ch mid and 512-ch deep maps."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = ConvBlock(3, 64, kernel_size=3, stride=2, padding=1)
        self.conv2_dw = ConvBlock(64, 64, kernel_size=3, stride=1, padding=1, groups=64)
        self.conv_23 = MixDepthWiseBlock(64, 64, expand_c=128, kernel_sizes=(3, 5, 7), stride=2)
        self.conv_3 = MixResidualStage(64, num_blocks=4, expand_c=128, kernel_sizes=(3, 5))
        self.conv_34 = MixDepthWiseBlock(64, 128, expand_c=256, kernel_sizes=(3, 5, 7), stride=2)
        self.conv_4 = MixResidualStage(128, num_blocks=6, expand_c=256, kernel_sizes=(3, 5, 7))
        self.conv_45 = MixDepthWiseBlock(
            128, 256, expand_c=512, kernel_sizes=(3, 5, 7, 9), stride=2
        )
        self.conv_5 = MixResidualStage(256, num_blocks=2, expand_c=512, kernel_sizes=(3, 5, 7))
        self.conv_6_sep = ConvBlock(256, 512, kernel_size=1, stride=1, padding=0)
        self.mid_channels = 128
        self.out_channels = 512
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(mod, nn.BatchNorm2d):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)

    def forward_mid(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2_dw(x)
        x = self.conv_23(x)
        x = self.conv_3(x)
        x = self.conv_34(x)
        x = self.conv_4(x)
        return x

    def forward_deep(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_45(x)
        x = self.conv_5(x)
        x = self.conv_6_sep(x)
        return x

    def llrd_stages(self) -> list[list[nn.Module]]:
        return [
            [self.conv1, self.conv2_dw],
            [self.conv_23, self.conv_3],
            [self.conv_34, self.conv_4],
            [self.conv_45, self.conv_5, self.conv_6_sep],
        ]


class EfficientNetB0Backbone(nn.Module):
    """High-resolution EfficientNet-B0 backbone (112-ch mid, 320-ch deep, 10x10 @ 160px)."""

    def __init__(self, pretrained: bool = True, high_res_stage6: bool = True) -> None:
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.efficientnet_b0(weights=weights)
        feats = list(base.features.children())
        if high_res_stage6:
            # Keep stride=(1, 1) at stage 6 so 160x160 preserves a 10x10 CAM grid.
            for mod in feats[6][0].modules():
                if isinstance(mod, nn.Conv2d) and mod.stride == (2, 2):
                    mod.stride = (1, 1)
                    break
        self.stage_early = nn.Sequential(*feats[:6])
        self.stage_deep = nn.Sequential(*feats[6:8])
        self.mid_channels = 112
        self.out_channels = 320

    def forward_mid(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage_early(x)

    def forward_deep(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage_deep(x)

    def llrd_stages(self) -> list[list[nn.Module]]:
        return [
            [self.stage_early[0], self.stage_early[1], self.stage_early[2]],
            [self.stage_early[3], self.stage_early[4]],
            [self.stage_early[5]],
            [self.stage_deep[0], self.stage_deep[1]],
        ]


class BilateralSymmetryDecomposition(nn.Module):
    """Zero-initialized, flip-equivariant symmetric/asymmetric feature decomposition."""

    def __init__(self, channels: int, reduction: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.eps = eps
        self.sym_proj = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.asym_proj = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.gamma_sym = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma_asym = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(
        self, x: torch.Tensor, return_maps: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_flip = torch.flip(x, dims=[3])
        f_sym = 0.5 * (x + x_flip)
        f_asym = 0.5 * torch.sqrt((x - x_flip).pow(2) + self.eps)
        out = x + self.gamma_sym * self.sym_proj(f_sym) + self.gamma_asym * self.asym_proj(f_asym)
        if return_maps:
            sym_map = f_sym.detach().abs().mean(dim=1)
            asym_map = f_asym.detach().mean(dim=1)
            return out, sym_map, asym_map
        return out


class CoordAttHead(nn.Module):
    """Single Bounded Coordinate Attention head with attention weights in (0, 1)."""

    def __init__(self, channels: int, reduction: int = 32) -> None:
        super().__init__()
        mip = max(16, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish(inplace=True)
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = x.shape
        x_h = F.adaptive_avg_pool2d(x, (h, 1))
        x_w = F.adaptive_avg_pool2d(x, (1, w)).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        att_map = a_h * a_w
        out = x * att_map
        spatial_map = att_map.mean(dim=1)
        return out, spatial_map


class DualDirectionAttentionNet(nn.Module):
    """Bounded DDAN v3 with residual blending and zero-mean Pearson decorrelation."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 2,
        reduction: int = 32,
        diversity_margin: float = 0.05,
        residual_alpha: float = 0.50,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.diversity_margin = float(diversity_margin)
        self.residual_alpha = float(residual_alpha)
        self.heads = nn.ModuleList(
            [CoordAttHead(channels, reduction=reduction) for _ in range(num_heads)]
        )
        self.head_logits = nn.Parameter(torch.zeros(num_heads))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        head_outs, spatial_maps = [], []
        for head in self.heads:
            out_k, map_k = head(x)
            head_outs.append(out_k)
            spatial_maps.append(map_k)

        weights = F.softmax(self.head_logits, dim=0)
        att_fused = sum(w * h_out for w, h_out in zip(weights, head_outs))
        fused = (1.0 - self.residual_alpha) * x + self.residual_alpha * att_fused

        maps_stack = torch.stack(spatial_maps, dim=1)
        flat = maps_stack.flatten(2).float()
        centered = flat - flat.mean(dim=-1, keepdim=True)
        norms = torch.sqrt(centered.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
        unit = centered / norms
        corr = torch.bmm(unit, unit.transpose(1, 2))
        eye = torch.eye(self.num_heads, device=corr.device, dtype=corr.dtype).unsqueeze(0)
        off_mask = 1.0 - eye
        pair_sq = corr.pow(2) * off_mask
        att_loss = (F.relu(pair_sq - self.diversity_margin) * off_mask).sum(
            dim=(1, 2)
        ).mean() / (self.num_heads * (self.num_heads - 1))
        return fused, maps_stack, att_loss


class SymDDAMFN(nn.Module):
    """SymDDAMFN v3: Backbone (EffB0-HiRes / MFN) + BSD + Bounded DDAN + Exact CAM."""

    def __init__(
        self,
        cfg: dict[str, Any],
        pretrained: bool = True,
        num_classes: int = len(CLASS_NAMES),
    ) -> None:
        super().__init__()
        spec = {**SYM_DDAMFN_DEFAULT_SPEC, **cfg}
        self.backbone_name = str(spec["backbone"])
        self.image_size = int(spec["image_size"])
        self.use_bsd = bool(spec["use_bsd"])
        self.ms_dropout_samples = int(spec["ms_dropout_samples"])
        self.dropout_p = float(spec["dropout"])

        if self.backbone_name == "mfn":
            self.backbone: nn.Module = MixedFeatureNetBackbone()
        elif self.backbone_name == "effb0":
            self.backbone = EfficientNetB0Backbone(
                pretrained=pretrained,
                high_res_stage6=bool(spec["effb0_high_res_stage6"]),
            )
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone_name}")

        if self.use_bsd:
            self.bsd_mid: BilateralSymmetryDecomposition | None = (
                BilateralSymmetryDecomposition(
                    self.backbone.mid_channels, reduction=int(spec["bsd_mid_reduction"])
                )
            )
            self.bsd_deep: BilateralSymmetryDecomposition | None = (
                BilateralSymmetryDecomposition(
                    self.backbone.out_channels, reduction=int(spec["bsd_deep_reduction"])
                )
            )
        else:
            self.bsd_mid = None
            self.bsd_deep = None

        self.ddan = DualDirectionAttentionNet(
            channels=self.backbone.out_channels,
            num_heads=int(spec["ddan_heads"]),
            reduction=int(spec["ddan_reduction"]),
            diversity_margin=float(spec["ddan_diversity_margin"]),
            residual_alpha=float(spec["ddan_residual_alpha"]),
        )
        self.dropouts = nn.ModuleList(
            [nn.Dropout(p=self.dropout_p) for _ in range(self.ms_dropout_samples)]
        )
        self.classifier = nn.Linear(self.backbone.out_channels, num_classes)

    def forward(
        self, x: torch.Tensor, return_diagnostics: bool = False
    ) -> dict[str, Any]:
        feat_mid = self.backbone.forward_mid(x)
        bsd_mid_maps = None
        if self.bsd_mid is not None:
            if return_diagnostics:
                feat_mid, sym_m, asym_m = self.bsd_mid(feat_mid, return_maps=True)
                bsd_mid_maps = (sym_m, asym_m)
            else:
                feat_mid = self.bsd_mid(feat_mid)

        feat_deep = self.backbone.forward_deep(feat_mid)
        bsd_deep_maps = None
        if self.bsd_deep is not None:
            if return_diagnostics:
                feat_deep, sym_d, asym_d = self.bsd_deep(feat_deep, return_maps=True)
                bsd_deep_maps = (sym_d, asym_d)
            else:
                feat_deep = self.bsd_deep(feat_deep)

        feat_att, head_maps, att_loss = self.ddan(feat_deep)

        # Exact CAM identity: mean_{h,w}(CAM) + classifier.bias == logits.
        cam_weight = self.classifier.weight.unsqueeze(-1).unsqueeze(-1)
        cam = F.conv2d(feat_att, cam_weight)

        pooled = feat_att.mean(dim=(2, 3))
        if self.training and self.ms_dropout_samples > 1 and self.dropout_p > 0:
            logits = (
                sum(self.classifier(drop(pooled)) for drop in self.dropouts)
                / self.ms_dropout_samples
            )
        else:
            logits = self.classifier(pooled)

        out: dict[str, Any] = {
            "logits": logits,
            "cam": cam,
            "att_loss": att_loss,
            "head_maps": head_maps,
        }
        if return_diagnostics:
            out["bsd_mid_maps"] = bsd_mid_maps
            out["bsd_deep_maps"] = bsd_deep_maps
        return out

    def stage_param_groups(
        self, backbone_lr: float, head_lr: float, llrd: float, weight_decay: float
    ) -> list[dict[str, Any]]:
        """Build LLRD parameter groups with zero weight decay on <=1D params and gates."""
        stages = self.backbone.llrd_stages()
        n_stages = len(stages)
        param_groups: list[dict[str, Any]] = []
        seen: set[int] = set()

        def is_no_decay(name: str, param: nn.Parameter) -> bool:
            return (
                param.ndim <= 1
                or name.endswith(".bias")
                or "gamma_sym" in name
                or "gamma_asym" in name
                or "head_logits" in name
            )

        def add_modules(modules: list[nn.Module | None], lr: float, role: str) -> None:
            decay, no_decay = [], []
            for mod in modules:
                if mod is None:
                    continue
                for name, param in mod.named_parameters():
                    if not param.requires_grad or id(param) in seen:
                        continue
                    seen.add(id(param))
                    if is_no_decay(name, param):
                        no_decay.append(param)
                    else:
                        decay.append(param)
            if decay:
                param_groups.append(
                    {"params": decay, "lr": lr, "weight_decay": weight_decay, "role": role}
                )
            if no_decay:
                param_groups.append(
                    {"params": no_decay, "lr": lr, "weight_decay": 0.0, "role": role}
                )

        for idx, mods in enumerate(stages):
            scale = llrd ** (n_stages - 1 - idx)
            add_modules(mods, backbone_lr * scale, role=f"backbone_stage_{idx}")

        add_modules(
            [self.bsd_mid, self.bsd_deep, self.ddan, self.classifier],
            head_lr,
            role="head",
        )
        return param_groups


def build_sym_ddamfn(
    preset: str = "effb0_sym_ddamfn_eac",
    *,
    pretrained: bool = False,
    overrides: dict[str, Any] | None = None,
) -> SymDDAMFN:
    """Instantiate a SymDDAMFN variant from one of the 8 named presets."""
    if preset not in SYM_DDAMFN_PRESETS:
        raise ValueError(
            f"Unknown preset '{preset}'. Choose from: {sorted(SYM_DDAMFN_PRESETS)}"
        )
    spec = {**SYM_DDAMFN_PRESETS[preset], **(overrides or {})}
    return SymDDAMFN(spec, pretrained=pretrained)


def load_sym_ddamfn_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[SymDDAMFN, dict[str, Any]]:
    """Load a checkpoint saved by ``fer2013-sym-ddamfn-eac-kaggle.ipynb``."""
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "model_config" not in payload or "model_state_dict" not in payload:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is missing 'model_config' or 'model_state_dict'."
        )
    num_classes = len(payload.get("classes", CLASS_NAMES))
    model = SymDDAMFN(payload["model_config"], pretrained=False, num_classes=num_classes)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device).eval(), payload
