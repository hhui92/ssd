from __future__ import annotations

import math
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


def per_sample_weighted_mean(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    weight = torch.broadcast_to(weight, values.shape)
    per_sample_sum = (values * weight).flatten(1).sum(dim=1)
    per_sample_cnt = weight.flatten(1).sum(dim=1)
    valid_f = (per_sample_cnt > 0.0).to(dtype=per_sample_sum.dtype)
    sample_means = (per_sample_sum / per_sample_cnt.clamp_min(1.0)) * valid_f
    return sample_means.sum() / valid_f.sum().clamp_min(1.0)


def phasor_conj_diff(md_a: torch.Tensor, md_b: torch.Tensor) -> torch.Tensor:
    """Compute unit phasor difference ``z_a * conj(z_b)`` in ``(sin, cos)`` order."""
    sin_a, cos_a = md_a[:, 0:1], md_a[:, 1:2]
    sin_b, cos_b = md_b[:, 0:1], md_b[:, 1:2]
    sin_d = sin_a * cos_b - cos_a * sin_b
    cos_d = cos_a * cos_b + sin_a * sin_b
    return F.normalize(torch.cat((sin_d, cos_d), dim=1), dim=1, eps=1e-8)


def compute_heterodyne_beats(md_3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """From ``md_3`` of shape ``(B, 3, 2, H, W)``, return ``(z12, z23, z123)`` each ``(B, 2, H, W)``."""
    z70 = F.normalize(md_3[:, 0], dim=1, eps=1e-8)
    z64 = F.normalize(md_3[:, 1], dim=1, eps=1e-8)
    z59 = F.normalize(md_3[:, 2], dim=1, eps=1e-8)
    z12 = phasor_conj_diff(z70, z64)
    z23 = phasor_conj_diff(z64, z59)
    z123 = phasor_conj_diff(z12, z23)
    return z12, z23, z123


def phase_chord_loss(
    pred_md: torch.Tensor,
    target_md: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Outlier-bounded unit-circle Euclidean chord loss ``2*sin(dphi/2)``."""
    pred_unit = F.normalize(pred_md, dim=1, eps=1e-8)
    tgt_unit = F.normalize(target_md, dim=1, eps=1e-8)
    error_sq = (pred_unit - tgt_unit).square().sum(dim=1, keepdim=True)
    return per_sample_weighted_mean((error_sq + eps).sqrt() - math.sqrt(eps), mask)


def phasor_grad_loss(
    pred_md: torch.Tensor,
    target_md: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    pred_unit = F.normalize(pred_md, dim=1, eps=1e-8)
    tgt_unit = F.normalize(target_md, dim=1, eps=1e-8)
    mask_f = (mask > 0.0).to(dtype=pred_unit.dtype)

    dx_pred = phasor_conj_diff(pred_unit[..., :, 1:], pred_unit[..., :, :-1])
    dx_tgt = phasor_conj_diff(tgt_unit[..., :, 1:], tgt_unit[..., :, :-1])
    mx = mask_f[..., :, 1:] * mask_f[..., :, :-1]

    dy_pred = phasor_conj_diff(pred_unit[..., 1:, :], pred_unit[..., :-1, :])
    dy_tgt = phasor_conj_diff(tgt_unit[..., 1:, :], tgt_unit[..., :-1, :])
    my = mask_f[..., 1:, :] * mask_f[..., :-1, :]

    err_x = ((dx_pred - dx_tgt).square().sum(dim=1, keepdim=True) + eps).sqrt() - math.sqrt(eps)
    err_y = ((dy_pred - dy_tgt).square().sum(dim=1, keepdim=True) + eps).sqrt() - math.sqrt(eps)
    return 0.5 * (per_sample_weighted_mean(err_x, mx) + per_sample_weighted_mean(err_y, my))


class FringePhaseLoss(nn.Module):
    """Decoupled joint tri-frequency equal-weight phase + heterodyne beat/super-beat supervision."""

    def __init__(
        self,
        lambda_fft: float = 0.25,
        beta_grad: float = 0.20,
        lambda_beat: float = 0.50,
        lambda_superbeat: float = 0.75,
    ):
        super().__init__()
        self.lambda_fft = float(lambda_fft)
        self.beta_grad = float(beta_grad)
        self.lambda_beat = float(lambda_beat)
        self.lambda_superbeat = float(lambda_superbeat)

    def _tri_chord_and_grad(
        self,
        pred_3: torch.Tensor,
        tgt_3: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_sum = pred_3.sum() * 0.0
        g_sum = pred_3.sum() * 0.0
        for m in range(3):
            c_sum = c_sum + phase_chord_loss(pred_3[:, m], tgt_3[:, m], mask)
            g_sum = g_sum + phasor_grad_loss(pred_3[:, m], tgt_3[:, m], mask)
        return c_sum / 3.0, g_sum / 3.0

    def forward_frontend(
        self,
        front_out: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        target = batch["md_gt"].float()
        mask = batch["valid_mask"].float()
        with torch.no_grad():
            z12_gt, z23_gt, z123_gt = compute_heterodyne_beats(target)
        md0 = front_out["md0"].float()
        md0_fft = front_out["md0_fft"].float()
        l_phase0, l_grad0 = self._tri_chord_and_grad(md0, target, mask)
        l_phase0_fft = sum(phase_chord_loss(md0_fft[:, m], target[:, m], mask) for m in range(3)) / 3.0
        z12_0, z23_0, z123_0 = compute_heterodyne_beats(md0)
        l_beat0 = 0.5 * (phase_chord_loss(z12_0, z12_gt, mask) + phase_chord_loss(z23_0, z23_gt, mask))
        l_sbeat0 = phase_chord_loss(z123_0, z123_gt, mask)
        front_total = (
            l_phase0
            + self.lambda_fft * l_phase0_fft
            + self.beta_grad * l_grad0
            + 0.25 * l_beat0
            + 0.35 * l_sbeat0
        )
        return {
            "front_total": front_total,
            "phase0": l_phase0,
            "phase0_fft": l_phase0_fft,
            "z12_gt": z12_gt,
            "z23_gt": z23_gt,
            "z123_gt": z123_gt,
        }

    def forward_unet(
        self,
        md: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        gt_beats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        target = batch["md_gt"].float()
        mask = batch["valid_mask"].float()
        with torch.no_grad():
            if gt_beats is None:
                z12_gt, z23_gt, z123_gt = compute_heterodyne_beats(target)
            else:
                z12_gt, z23_gt, z123_gt = gt_beats
        md_f = md.float()
        l_phase, l_grad = self._tri_chord_and_grad(md_f, target, mask)
        z12, z23, z123 = compute_heterodyne_beats(md_f)
        l_beat = 0.5 * (phase_chord_loss(z12, z12_gt, mask) + phase_chord_loss(z23, z23_gt, mask))
        l_sbeat = phase_chord_loss(z123, z123_gt, mask) + 0.25 * phasor_grad_loss(z123, z123_gt, mask)
        unet_total = l_phase + self.beta_grad * l_grad + self.lambda_beat * l_beat + self.lambda_superbeat * l_sbeat
        return {
            "unet_total": unet_total,
            "phase": l_phase,
            "grad": l_grad,
            "beat": l_beat,
            "superbeat": l_sbeat,
        }
