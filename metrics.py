"""Per-sample equal-weighted MAE-aligned losses for detached v5 training.

Fixes two optimization biases identified in the v4 diagnostic audit:
1. Per-sample mask normalization (``per_sample_weighted_mean``): small/thin parts
   with ``valid_ratio = 0.016..0.05`` previously received up to 10x less gradient
   weight than large smooth objects when pooled across ``(B, C, H, W)``. Computing
   the foreground mean per sample first and then averaging across the batch aligns
   the training objective with validation ``WrapMAE`` / ``InitFFTMAE``.
2. Unweighted sharp-floor unit chord loss (``eps=1e-6``) + wrap-free interior
   phasor-gradient loss: removes the 3x bright-saturation weight distortion
   (saturation already had ``r = -0.12`` correlation with error) and keeps linear
   ``O(|dphi|)`` gradients down to ``0.001 rad``. Because Frontend outputs are
   ``.detach()``ed before ``PhaseUNet``, ``loss_front`` and ``loss_unet`` update
   strictly disjoint parameter sets without gradient competition.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def per_sample_weighted_mean(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Average over valid foreground pixels per sample first, then mean across batch."""
    weight = torch.broadcast_to(weight, values.shape)
    per_sample_sum = (values * weight).flatten(1).sum(dim=1)
    per_sample_cnt = weight.flatten(1).sum(dim=1)
    valid_samples = per_sample_cnt > 0.0
    if not bool(valid_samples.any()):
        return values.sum() * 0.0
    return (per_sample_sum[valid_samples] / per_sample_cnt[valid_samples].clamp_min(1.0)).mean()


def _phasor_conj_diff(md_a: torch.Tensor, md_b: torch.Tensor) -> torch.Tensor:
    """Compute unit phasor difference ``z_a * conj(z_b)`` in ``(sin, cos)`` order."""
    sin_a, cos_a = md_a[:, 0:1], md_a[:, 1:2]
    sin_b, cos_b = md_b[:, 0:1], md_b[:, 1:2]
    sin_d = sin_a * cos_b - cos_a * sin_b
    cos_d = cos_a * cos_b + sin_a * sin_b
    return torch.cat((sin_d, cos_d), dim=1)


@torch.no_grad()
def build_diagnostic_hard_mask(
    image: torch.Tensor,
    target_md: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Diagnostic-only mask of the true bottleneck regions (boundary <=8px, dark <0.10, steep >0.35)."""
    mask_f = (mask > 0.0).to(dtype=target_md.dtype)
    erode_8 = (-F.max_pool2d(-mask_f, kernel_size=17, stride=1, padding=8)) > 0.5
    is_boundary = (mask_f > 0.5) & (~erode_8)
    is_dark = (mask_f > 0.5) & (image < 0.10)

    tgt = F.normalize(target_md, dim=1, eps=1e-8)
    dx = _phasor_conj_diff(tgt[..., :, 1:], tgt[..., :, :-1])
    dy = _phasor_conj_diff(tgt[..., 1:, :], tgt[..., :-1, :])
    mx = mask_f[..., :, 1:] * mask_f[..., :, :-1]
    my = mask_f[..., 1:, :] * mask_f[..., :-1, :]

    phi_x = torch.atan2(dx[:, 0:1], dx[:, 1:2])
    phi_y = torch.atan2(dy[:, 0:1], dy[:, 1:2])
    mean_x = (phi_x * mx).sum(dim=(2, 3), keepdim=True) / mx.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    mean_y = (phi_y * my).sum(dim=(2, 3), keepdim=True) / my.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)

    dev_x = torch.atan2(torch.sin(phi_x - mean_x), torch.cos(phi_x - mean_x)).abs() * mx
    dev_y = torch.atan2(torch.sin(phi_y - mean_y), torch.cos(phi_y - mean_y)).abs() * my
    dev = torch.maximum(
        torch.maximum(F.pad(dev_x, (1, 0, 0, 0)), F.pad(dev_x, (0, 1, 0, 0))),
        torch.maximum(F.pad(dev_y, (0, 0, 1, 0)), F.pad(dev_y, (0, 0, 0, 1))),
    )
    is_steep = (mask_f > 0.5) & (dev > 0.35)
    return (is_boundary | is_dark | is_steep).to(dtype=target_md.dtype)


def phase_chord_loss(
    pred_md: torch.Tensor,
    target_md: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-sample equal-weighted smooth unit-chord loss ``sqrt(||u - u_gt||^2 + eps) - sqrt(eps)``."""
    pred_unit = F.normalize(pred_md, dim=1, eps=1e-8)
    error_sq = (pred_unit - target_md).square().sum(dim=1, keepdim=True)
    return per_sample_weighted_mean((error_sq + eps).sqrt() - math.sqrt(eps), mask)


def phasor_grad_loss(
    pred_md: torch.Tensor,
    target_md: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-sample wrap-free local phase-difference loss over valid interior pixel pairs."""
    pred_unit = F.normalize(pred_md, dim=1, eps=1e-8)
    tgt_unit = F.normalize(target_md, dim=1, eps=1e-8)
    mask_f = (mask > 0.0).to(dtype=pred_unit.dtype)

    dx_pred = _phasor_conj_diff(pred_unit[..., :, 1:], pred_unit[..., :, :-1])
    dx_tgt = _phasor_conj_diff(tgt_unit[..., :, 1:], tgt_unit[..., :, :-1])
    mx = mask_f[..., :, 1:] * mask_f[..., :, :-1]

    dy_pred = _phasor_conj_diff(pred_unit[..., 1:, :], pred_unit[..., :-1, :])
    dy_tgt = _phasor_conj_diff(tgt_unit[..., 1:, :], tgt_unit[..., :-1, :])
    my = mask_f[..., 1:, :] * mask_f[..., :-1, :]

    err_x = ((dx_pred - dx_tgt).square().sum(dim=1, keepdim=True) + eps).sqrt() - math.sqrt(eps)
    err_y = ((dy_pred - dy_tgt).square().sum(dim=1, keepdim=True) + eps).sqrt() - math.sqrt(eps)
    return 0.5 * (per_sample_weighted_mean(err_x, mx) + per_sample_weighted_mean(err_y, my))


class FringePhaseLoss(nn.Module):
    """Decoupled two-term phase supervision for Frontend (md0/md0_fft) and PhaseUNet (md)."""

    def __init__(
        self,
        lambda_fft: float = 0.25,
        beta_grad: float = 0.20,
    ):
        super().__init__()
        self.lambda_fft = float(lambda_fft)
        self.beta_grad = float(beta_grad)

    def forward(
        self,
        output: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        stage: str = "joint",
    ) -> Dict[str, torch.Tensor]:
        if stage not in {"joint", "frontend", "unet"}:
            raise ValueError(f"stage must be 'joint', 'frontend', or 'unet', got {stage!r}")

        target = batch["md_gt"].float()
        mask = batch["valid_mask"].float()
        image = batch["image"].float()
        hard_mask = build_diagnostic_hard_mask(image, target, mask)

        zero = target.sum() * 0.0
        if stage in {"joint", "frontend"}:
            l_phase0 = phase_chord_loss(output["md0"], target, mask)
            l_phase0_fft = phase_chord_loss(output["md0_fft"], target, mask)
            l_grad0 = phasor_grad_loss(output["md0"], target, mask)
            front_total = l_phase0 + self.lambda_fft * l_phase0_fft + self.beta_grad * l_grad0
        else:
            l_phase0 = zero
            l_phase0_fft = zero
            l_grad0 = zero
            front_total = zero

        if stage in {"joint", "unet"}:
            l_phase = phase_chord_loss(output["md"], target, mask)
            l_grad = phasor_grad_loss(output["md"], target, mask)
            unet_total = l_phase + self.beta_grad * l_grad
        else:
            l_phase = l_phase0.detach()
            l_grad = l_grad0.detach()
            unet_total = zero

        total = front_total + unet_total
        losses: Dict[str, torch.Tensor] = {
            "phase": l_phase,
            "phase0": l_phase0,
            "phase0_fft": l_phase0_fft,
            "grad": l_grad,
            "grad0": l_grad0,
            "total": total,
            "pre_share": front_total.detach() / total.detach().clamp_min(1e-8),
            "_hard_mask": hard_mask,
        }
        return losses
