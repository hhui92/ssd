"""Physics-tethered tri-frequency Fourier & lock-in phase network (v5) for HDR fringes.

Key upgrades driven directly by the v4 validation diagnostic audit:
1. Calibrated carrier tethering (+/-3% max fx fine-tuning, +/-0.002 fy) across
   all three frequencies (70/64/59) + carrier-covariant local passband residuals
   via ``F.grid_sample``, preventing the 31% carrier runaway observed in v4.
2. Reversed dark-safe BNFTP -> Multi-scale unclamped AC ``FringeEnhancer``
   (``std_floor=0.008``, zero ``[0, 1]`` intensity clamping), eliminating
   half-wave clipping and 16x attenuation on the 43.4% dark foreground pixels.
3. 2-iteration Gerchberg-Papoulis band-limited boundary extrapolation before 2D
   FFT + foreground-masked spatial phase-locked demodulation (exact support
   normalization right up to 1 px of the silhouette), attacking the 66.3% mask-
   boundary error share.
4. Meso-scale pure-SO(2) ``LocalPhaseRefiner`` (``dphi0 in (-1.25*pi, 1.25*pi)``,
   zero radial drift).
5. Strict ``.detach()`` handoff into a lightweight 1/16 FFC ``PhaseUNet``
   (``base_channels=24``, ~3.1M params instead of 14.5M) equipped with carrier-
   free baseband phasor & wrap-free slope cues plus a pure-SO(2)
   ``AnchoredPhaseHead`` (removing the collapsible ``alpha``/``direct_md`` bypass).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


PROJECTOR_WIDTH_PX = 1920.0
SUPPORTED_FRINGE_FREQUENCIES: Tuple[int, int, int] = (70, 64, 59)
FREQ_TO_INDEX: Dict[int, int] = {70: 0, 64: 1, 59: 2}
REFERENCE_CARRIER_FX_70 = 0.05260015404893899
REFERENCE_CARRIER_FY_70 = 0.0005575885856120781


def _group_count(channels: int) -> int:
    for groups in (8, 6, 4, 3, 2):
        if channels % groups == 0:
            return groups
    return 1


def conv_norm_act(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    dilation: int = 1,
) -> nn.Sequential:
    padding = dilation * (kernel_size // 2)
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation=dilation, bias=False),
        nn.GroupNorm(_group_count(out_channels), out_channels),
        nn.SiLU(inplace=True),
    )


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, dilation, dilation=dilation, bias=False)
        self.norm1 = nn.GroupNorm(_group_count(channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, dilation, dilation=dilation, bias=False)
        self.norm2 = nn.GroupNorm(_group_count(channels), channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.norm1(self.conv1(x)), inplace=True)
        y = self.norm2(self.conv2(y))
        return F.silu(x + y, inplace=True)


class AntiAliasedDownsample(nn.Module):
    """Apply a fixed binomial low-pass filter before every stride-two step."""

    def __init__(self, channels: int):
        super().__init__()
        kernel = torch.tensor(((1.0, 2.0, 1.0), (2.0, 4.0, 2.0), (1.0, 2.0, 1.0))) / 16.0
        self.channels = int(channels)
        self.register_buffer("kernel", kernel[None, None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel = self.kernel.expand(self.channels, 1, 3, 3)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(padded, kernel, stride=2, groups=self.channels)


class InputFeatureBuilder(nn.Module):
    """Create I, sqrt(I), I^2 and fixed horizontal/vertical derivatives."""

    output_channels = 5

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.register_buffer("sobel_x", sobel_x[None, None], persistent=False)
        self.register_buffer("sobel_y", sobel_x.t()[None, None].contiguous(), persistent=False)

    @staticmethod
    def _derivative(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        padded = F.pad(image, (1, 1, 1, 1), mode="replicate")
        return F.conv2d(padded, kernel)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        image = image.float().clamp(0.0, 1.0)
        sqrt_image = torch.sqrt(image.clamp_min(1e-6))
        square_image = image.square()
        grad_x = self._derivative(image, self.sobel_x)
        grad_y = self._derivative(image, self.sobel_y)
        return torch.cat((image, sqrt_image, square_image, grad_x, grad_y), dim=1)


def compute_local_bnftp_stats(
    image: torch.Tensor,
    valid_mask: torch.Tensor,
    window: int = 21,
    std_floor: float = 0.008,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic foreground-masked BNFTP exposure & contrast decomposition.

    Uses ``std_floor=0.008`` (~2 gray levels) so low-SNR dark fringes
    (``0.02 < I < 0.10``, 25.6% of foreground pixels) retain full normalized AC
    amplitude instead of being crushed 16x prior to the 2D FFT.
    """
    pad = window // 2
    moments = torch.cat((valid_mask, image, image.square()), dim=1)
    moments = F.avg_pool2d(moments, (1, window), stride=1, padding=(0, pad))
    support, first, second = F.avg_pool2d(moments, (window, 1), stride=1, padding=(pad, 0)).chunk(3, dim=1)
    count = support.clamp_min(1.0 / float(window * window))
    mean_raw = first / count
    var = (second / count - mean_raw.square()).clamp_min(1e-8)
    std = var.sqrt() * valid_mask
    mean = mean_raw * valid_mask
    raw_ac = (image - mean_raw) * valid_mask
    mod_gate = std / (std + std_floor)
    raw_norm = (raw_ac / (std + std_floor)) * mod_gate * valid_mask
    return raw_ac, raw_norm, mean, std, support * valid_mask


def _depthwise_context_branch(
    channels: int,
    kernel_size: int,
    dilation: int = 1,
) -> nn.Sequential:
    padding = dilation * (kernel_size // 2)
    return nn.Sequential(
        nn.Conv2d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
            padding_mode="reflect",
        ),
        nn.Conv2d(channels, channels, 1, bias=False),
        nn.GroupNorm(_group_count(channels), channels),
        nn.SiLU(inplace=True),
    )


class ToneAdaptiveResidualBlock(nn.Module):
    """Implicitly select local, dilated and large-kernel corrections."""

    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.local = _depthwise_context_branch(channels, 3, 1)
        self.dilated = _depthwise_context_branch(channels, 3, dilation)
        self.large = _depthwise_context_branch(channels, 7, 1)
        self.selector = nn.Conv2d(channels, 3, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )
        nn.init.zeros_(self.selector.weight)
        nn.init.zeros_(self.selector.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.selector(x), dim=1)
        mixed = weights[:, 0:1] * self.local(x) + weights[:, 1:2] * self.dilated(x) + weights[:, 2:3] * self.large(x)
        return F.silu(x + self.fuse(mixed), inplace=True)


class FringeEnhancer(nn.Module):
    """Meso-scale unclamped zero-mean AC fringe restorer (zero half-wave clipping)."""

    in_extra_channels = 5  # raw_norm, mean, std, support, freq_scale

    def __init__(self, channels: int = 64):
        super().__init__()
        in_ch = InputFeatureBuilder.output_channels + self.in_extra_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, channels, 3, padding=1, bias=False, padding_mode="reflect"),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
        )
        self.pre_blocks = nn.ModuleList(
            [
                ToneAdaptiveResidualBlock(channels, dilation=1),
                ToneAdaptiveResidualBlock(channels, dilation=2),
            ]
        )
        # Lightweight 1/2 -> 1/4 meso-context path (~120 px RF) to bridge wide dark/specular zones
        self.down1 = nn.Sequential(AntiAliasedDownsample(channels), ResBlock(channels, dilation=2))
        self.down2 = nn.Sequential(
            AntiAliasedDownsample(channels),
            ResBlock(channels, dilation=2),
            ResBlock(channels, dilation=4),
        )
        self.meso_dec1 = conv_norm_act(2 * channels, channels, 3)
        self.meso_out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.meso_out.weight)
        nn.init.zeros_(self.meso_out.bias)

        self.post_blocks = nn.ModuleList(
            [
                ToneAdaptiveResidualBlock(channels, dilation=4),
                ToneAdaptiveResidualBlock(channels, dilation=8),
            ]
        )
        self.ac_head = nn.Conv2d(channels, 1, 3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.ac_head.weight)
        nn.init.zeros_(self.ac_head.bias)
        self.strength_raw = nn.Parameter(self._inverse_softplus(torch.tensor(0.35)))

    @staticmethod
    def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
        return value + torch.log(-torch.expm1(-value))

    def _meso_context(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(d1)
        u1 = F.interpolate(d2, size=d1.shape[-2:], mode="bilinear", align_corners=False)
        m1 = self.meso_dec1(torch.cat((d1, u1), dim=1))
        u0 = F.interpolate(m1, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.meso_out(u0)

    def forward(
        self,
        raw_norm: torch.Tensor,
        enh_inputs: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        context = self.stem(enh_inputs) * valid_mask
        for block in self.pre_blocks:
            if self.training and torch.is_grad_enabled():
                context = checkpoint(block, context, use_reentrant=False)
            else:
                context = block(context)
            context = context * valid_mask

        meso = self._meso_context(context)
        context = F.silu(context + meso) * valid_mask

        for block in self.post_blocks:
            if self.training and torch.is_grad_enabled():
                context = checkpoint(block, context, use_reentrant=False)
            else:
                context = block(context)
            context = context * valid_mask

        strength = F.softplus(self.strength_raw) + 1e-4
        delta_ac = 3.0 * torch.tanh(self.ac_head(context).float())
        enh_ac = (raw_norm + strength * delta_ac) * valid_mask
        vis_enhanced = (0.5 + 0.22 * enh_ac).clamp(0.0, 1.0) * valid_mask
        return enh_ac, vis_enhanced, context


class LocalPhaseRefiner(nn.Module):
    """Meso-scale pure-SO(2) rotation refiner for ``md0_fft`` (zero radial drift)."""

    def __init__(self, in_channels: int, hidden: int = 32):
        super().__init__()
        self.project = conv_norm_act(in_channels, hidden, kernel_size=1)
        self.pre_spatial = nn.ModuleList(
            _depthwise_context_branch(hidden, 3, dilation) for dilation in (1, 2)
        )
        self.down1 = ResBlock(hidden, dilation=2)
        self.down2 = ResBlock(hidden, dilation=2)
        self.meso_fuse = conv_norm_act(hidden, hidden, 3)
        self.meso_proj = nn.Conv2d(hidden, hidden, 1)
        nn.init.zeros_(self.meso_proj.weight)
        nn.init.zeros_(self.meso_proj.bias)

        self.post_spatial = nn.ModuleList(
            _depthwise_context_branch(hidden, 3, dilation) for dilation in (4, 8)
        )
        self.angle_head = nn.Conv2d(hidden, 1, 1)
        nn.init.zeros_(self.angle_head.weight)
        nn.init.zeros_(self.angle_head.bias)

    def _predict_dphi(self, features: torch.Tensor) -> torch.Tensor:
        x = self.project(features)
        for layer in self.pre_spatial:
            x = x + layer(x)
        d1 = self.down1(F.avg_pool2d(x, kernel_size=2, stride=2))
        d2 = self.down2(F.avg_pool2d(d1, kernel_size=2, stride=2))
        u1 = self.meso_fuse(d1 + F.interpolate(d2, size=d1.shape[-2:], mode="bilinear", align_corners=False))
        u0 = self.meso_proj(F.interpolate(u1, size=x.shape[-2:], mode="bilinear", align_corners=False))
        x = x + u0
        for layer in self.post_spatial:
            x = x + layer(x)
        # (-1.25*pi, +1.25*pi) avoids tanh saturation at the +/-pi antipodal point
        return (1.25 * math.pi) * torch.tanh(self.angle_head(x).float())

    def forward(self, features: torch.Tensor, md: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training and torch.is_grad_enabled():
            dphi = checkpoint(self._predict_dphi, features, use_reentrant=False)
        else:
            dphi = self._predict_dphi(features)
        sin_d, cos_d = torch.sin(dphi), torch.cos(dphi)
        m0, d0 = md[:, 0:1], md[:, 1:2]
        m = m0 * cos_d + d0 * sin_d
        d = d0 * cos_d - m0 * sin_d
        updated = F.normalize(torch.cat((m, d), dim=1), dim=1, eps=1e-6)
        return updated, dphi


def _resolve_carrier_table(
    fringe_frequency: int,
    carrier_centers_normalized: Any,
) -> torch.Tensor:
    """Build a ``(3, 2)`` calibrated carrier table for ``(70, 64, 59)``."""
    ref_fx = REFERENCE_CARRIER_FX_70
    ref_fy = REFERENCE_CARRIER_FY_70

    if isinstance(carrier_centers_normalized, Mapping):
        if "70" in carrier_centers_normalized or 70 in carrier_centers_normalized:
            c70 = carrier_centers_normalized.get("70", carrier_centers_normalized.get(70))
            ref_fx, ref_fy = float(c70[0]), float(c70[1])
        else:
            first_key = next(iter(carrier_centers_normalized))
            c_any = carrier_centers_normalized[first_key]
            f_any = float(first_key)
            ref_fx = float(c_any[0]) * (70.0 / f_any)
            ref_fy = float(c_any[1]) * (70.0 / f_any)
    elif isinstance(carrier_centers_normalized, (tuple, list)) and len(carrier_centers_normalized) == 2:
        ref_fx = float(carrier_centers_normalized[0]) * (70.0 / float(fringe_frequency))
        ref_fy = float(carrier_centers_normalized[1]) * (70.0 / float(fringe_frequency))

    rows: List[Tuple[float, float]] = []
    for freq in SUPPORTED_FRINGE_FREQUENCIES:
        if isinstance(carrier_centers_normalized, Mapping) and (
            str(freq) in carrier_centers_normalized or freq in carrier_centers_normalized
        ):
            pair = carrier_centers_normalized.get(str(freq), carrier_centers_normalized.get(freq))
            fx, fy = float(pair[0]), float(pair[1])
        else:
            scale = float(freq) / 70.0
            fx, fy = ref_fx * scale, ref_fy * scale
        rows.append((fx, fy))
    return torch.tensor(rows, dtype=torch.float32)


class FourierPhaseExtractor(nn.Module):
    """Tri-frequency boundary-extrapolated FFT + masked lock-in phase extractor."""

    BAND_LABELS = ("narrow", "medium", "wide")

    def __init__(
        self,
        context_channels: int,
        fringe_frequency: int = 70,
        mask_grid_size: int = 32,
        frequency_mode: str = "core",
        carrier_centers_normalized: Any = None,
        boundary_fill_iters: int = 2,
    ):
        super().__init__()
        if fringe_frequency not in SUPPORTED_FRINGE_FREQUENCIES:
            raise ValueError(f"fringe_frequency must be one of {SUPPORTED_FRINGE_FREQUENCIES}")
        if frequency_mode not in {"core", "full"}:
            raise ValueError("frequency_mode must be 'core' or 'full'")
        if mask_grid_size < 4:
            raise ValueError("mask_grid_size must be at least 4")

        self.fringe_frequency = int(fringe_frequency)
        self.frequency_mode = frequency_mode
        self.context_channels = int(context_channels)
        self.mask_grid_size = int(mask_grid_size)
        self.boundary_fill_iters = int(boundary_fill_iters)

        cal_table = _resolve_carrier_table(fringe_frequency, carrier_centers_normalized)
        self.register_buffer("cal_centers", cal_table, persistent=True)
        # Tightly tethered fine-tuning (+/-3% fx, +/-0.002 fy) prevents 31% carrier drift
        self.carrier_delta_raw = nn.Parameter(torch.zeros(len(SUPPORTED_FRINGE_FREQUENCIES), 2))

        # Dimensionless passband width ratios & carrier-covariant local grids (shared across 70/64/59)
        self.dc_width_raw = nn.Parameter(self._inverse_softplus(torch.tensor((0.38, 0.38))))
        initial_bandwidths = torch.tensor(((0.32, 0.36), (0.60, 0.68), (0.95, 1.05)))
        self.p1_width_raw = nn.Parameter(self._inverse_softplus(initial_bandwidths))
        self.dc_mask_delta = nn.Parameter(torch.zeros(1, 1, mask_grid_size, mask_grid_size))
        self.p1_mask_delta = nn.Parameter(torch.zeros(3, 1, mask_grid_size, mask_grid_size))

        self.raw_dc_width_raw = nn.Parameter(self._inverse_softplus(torch.tensor((0.40, 0.40))))
        self.raw_p1_width_raw = nn.Parameter(self._inverse_softplus(initial_bandwidths.clone()))
        self.raw_dc_mask_delta = nn.Parameter(torch.zeros(1, 1, mask_grid_size, mask_grid_size))
        self.raw_p1_mask_delta = nn.Parameter(torch.zeros(3, 1, mask_grid_size, mask_grid_size))

        if self.frequency_mode == "full":
            harmonic_widths = torch.tensor(((0.45, 0.45), (0.50, 0.50)))
            self.harmonic_width_raw = nn.Parameter(self._inverse_softplus(harmonic_widths))
            self.harmonic_mask_delta = nn.Parameter(torch.zeros(2, 1, mask_grid_size, mask_grid_size))
            self.raw_harmonic_width_raw = nn.Parameter(self._inverse_softplus(harmonic_widths.clone()))
            self.raw_harmonic_mask_delta = nn.Parameter(torch.zeros(2, 1, mask_grid_size, mask_grid_size))

        hidden = max(16, context_channels // 2)
        self.fusion_stem = nn.Sequential(
            nn.Conv2d(context_channels + 27, hidden, 1, bias=False),
            nn.GroupNorm(_group_count(hidden), hidden),
            nn.SiLU(inplace=True),
        )
        self.fusion_blocks = nn.ModuleList(
            [
                _depthwise_context_branch(hidden, 3, dilation=1),
                _depthwise_context_branch(hidden, 3, dilation=2),
            ]
        )
        self.fusion_head = nn.Conv2d(hidden, 6, 1)
        nn.init.zeros_(self.fusion_head.weight)
        nn.init.zeros_(self.fusion_head.bias)

        # LocalPhaseRefiner inputs: hidden + 29 channels
        self.phase_refiner = LocalPhaseRefiner(hidden + 29, hidden=32)

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.register_buffer("sobel_x", sobel_x[None, None], persistent=False)
        self.register_buffer("sobel_y", sobel_x.t()[None, None].contiguous(), persistent=False)

    @staticmethod
    def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
        return value + torch.log(-torch.expm1(-value))

    def _tethered_carrier_norm(self, freq_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        base_fx = self.cal_centers[freq_idx, 0]
        base_fy = self.cal_centers[freq_idx, 1]
        fx = base_fx * (1.0 + 0.03 * torch.tanh(self.carrier_delta_raw[freq_idx, 0]))
        fy = base_fy + 0.002 * torch.tanh(self.carrier_delta_raw[freq_idx, 1])
        return fx, fy

    def learned_center(self, width: int, device: torch.device | None = None) -> torch.Tensor:
        if device is None:
            device = self.carrier_delta_raw.device
        fx, _ = self._tethered_carrier_norm(FREQ_TO_INDEX[self.fringe_frequency])
        return (fx * float(width)).to(device=device)

    def learned_center_y(self, height: int, device: torch.device | None = None) -> torch.Tensor:
        if device is None:
            device = self.carrier_delta_raw.device
        _, fy = self._tethered_carrier_norm(FREQ_TO_INDEX[self.fringe_frequency])
        return (fy * float(height)).to(device=device)

    def learned_widths(self) -> Tuple[torch.Tensor, torch.Tensor]:
        dc = F.softplus(self.dc_width_raw) + 1e-4
        p1 = F.softplus(self.p1_width_raw) + 1e-4
        return dc, p1

    def calibrated_carrier_batch(
        self,
        freq_ids: torch.Tensor,
        fy_signs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return exact calibrated ``(fx0, fy0_signed)`` of shape ``(B, 1, 1, 1)``."""
        idx = torch.zeros_like(freq_ids, dtype=torch.long)
        for f_val, f_idx in FREQ_TO_INDEX.items():
            idx = torch.where(freq_ids == f_val, torch.full_like(idx, f_idx), idx)
        fx0 = self.cal_centers[idx, 0].view(-1, 1, 1, 1)
        fy0 = (self.cal_centers[idx, 1] * fy_signs).view(-1, 1, 1, 1)
        return fx0, fy0

    @staticmethod
    def _origin_mirror(value: torch.Tensor) -> torch.Tensor:
        mirrored = torch.flip(value, dims=(-2, -1))
        shifts = tuple(1 if size % 2 == 0 else 0 for size in value.shape[-2:])
        return torch.roll(mirrored, shifts=shifts, dims=(-2, -1))

    @staticmethod
    def _hann_1d(distance: torch.Tensor, half_width: torch.Tensor | float) -> torch.Tensor:
        normalized = distance.abs() / torch.as_tensor(half_width, dtype=distance.dtype, device=distance.device).clamp_min(1e-6)
        core = torch.where(normalized <= 1.0, 0.5 * (1.0 + torch.cos(math.pi * normalized)), torch.zeros_like(normalized))
        search_tail = 1e-3 * torch.exp(-0.5 * (normalized / 2.5).square())
        return (core + search_tail).clamp_max(1.0)

    @classmethod
    def _hann(cls, xx: torch.Tensor, yy: torch.Tensor, center_x: torch.Tensor | float, half_width: torch.Tensor) -> torch.Tensor:
        return cls._hann_1d(xx - center_x, half_width[0]) * cls._hann_1d(yy, half_width[1])

    @staticmethod
    def _sample_local_delta(delta: torch.Tensor, u_norm: torch.Tensor, v_norm: torch.Tensor) -> torch.Tensor:
        """Sample carrier-covariant spectral residual grid ``(K, 1, G, G)`` -> ``(K, H, W)``."""
        k = delta.shape[0]
        grid = torch.stack((u_norm, v_norm), dim=-1).unsqueeze(0).expand(k, -1, -1, -1)
        return F.grid_sample(delta, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]

    @staticmethod
    def _learnable_mask(prior: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        prior = prior.clamp(1e-4, 1.0 - 1e-4)
        return torch.sigmoid(torch.logit(prior) + residual)

    def _build_single_pair_stream_masks(
        self,
        xx: torch.Tensor,
        yy: torch.Tensor,
        center: torch.Tensor,
        center_y: torch.Tensor,
        fy_sign_val: float,
        center_abs: torch.Tensor,
        half_plane: torch.Tensor,
        device: torch.device,
        dc_width_raw: torch.Tensor,
        p1_width_raw: torch.Tensor,
        dc_mask_delta: torch.Tensor,
        p1_mask_delta: torch.Tensor,
        harmonic_width_raw: Optional[torch.Tensor] = None,
        harmonic_mask_delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        dc_ratio = (F.softplus(dc_width_raw) + 1e-4).to(device=device)
        p1_ratios = (F.softplus(p1_width_raw) + 1e-4).to(device=device)

        dc_prior = self._hann(xx, yy, 0.0, center_abs * dc_ratio)
        dc_sym = 0.5 * (dc_mask_delta + torch.flip(dc_mask_delta, dims=(-2, -1)))
        dc_u = xx / (1.8 * center_abs)
        dc_v = (yy * fy_sign_val) / (1.8 * center_abs)
        dc_delta = self._sample_local_delta(dc_sym, dc_u, dc_v)[0]
        dc_delta = 0.5 * (dc_delta + self._origin_mirror(dc_delta))
        dc_mask = self._learnable_mask(dc_prior, dc_delta)

        p1_u = (xx - center) / (2.2 * center_abs)
        p1_v = ((yy - center_y) * fy_sign_val) / (2.2 * center_abs)
        p1_delta = self._sample_local_delta(p1_mask_delta, p1_u, p1_v)

        positive_masks: List[torch.Tensor] = []
        negative_masks: List[torch.Tensor] = []
        for index in range(len(self.BAND_LABELS)):
            prior = self._hann(xx, yy - center_y, center, center_abs * p1_ratios[index])
            positive = (1.0 - dc_mask) * self._learnable_mask(prior, p1_delta[index]) * half_plane
            negative = self._origin_mirror(positive)
            positive_masks.append(positive)
            negative_masks.append(negative)

        harmonic_masks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        occupied = [*positive_masks, *negative_masks]
        if self.frequency_mode == "full" and harmonic_width_raw is not None and harmonic_mask_delta is not None:
            harmonic_ratios = (F.softplus(harmonic_width_raw) + 1e-4).to(device=device)
            for index, harmonic in enumerate((2, 3)):
                hu = (xx - harmonic * center) / (2.0 * center_abs)
                hv = ((yy - harmonic * center_y) * fy_sign_val) / (2.0 * center_abs)
                h_delta = self._sample_local_delta(harmonic_mask_delta[index : index + 1], hu, hv)[0]
                prior = self._hann(xx, yy - harmonic * center_y, harmonic * center, center_abs * harmonic_ratios[index])
                positive = (1.0 - dc_mask) * self._learnable_mask(prior, h_delta) * half_plane
                negative = self._origin_mirror(positive)
                harmonic_masks.append((positive, negative))
                occupied.extend((positive, negative))

        occupied_max = torch.stack(occupied, dim=0).amax(dim=0)
        rest_mask = (1.0 - dc_mask) * (1.0 - occupied_max).clamp(0.0, 1.0)
        return dc_mask, positive_masks, harmonic_masks, rest_mask

    def _build_batched_masks(
        self,
        height: int,
        width: int,
        freq_ids: torch.Tensor,
        fy_signs: torch.Tensor,
        device: torch.device,
        return_diagnostics: bool = False,
    ) -> Tuple[
        Tuple[torch.Tensor, List[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor],
        Tuple[torch.Tensor, List[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor],
        Dict[str, torch.Tensor],
    ]:
        fy = torch.arange(height, device=device, dtype=torch.float32) - height // 2
        fx = torch.arange(width, device=device, dtype=torch.float32) - width // 2
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        half_plane = torch.sigmoid(xx / 2.0)

        pairs: List[Tuple[int, float]] = [
            (int(f.item()), 1.0 if float(s.item()) >= 0.0 else -1.0)
            for f, s in zip(freq_ids.detach().cpu(), fy_signs.detach().cpu())
        ]
        unique_pairs: List[Tuple[int, float]] = []
        inv_indices: List[int] = []
        for p in pairs:
            if p not in unique_pairs:
                unique_pairs.append(p)
            inv_indices.append(unique_pairs.index(p))

        raw_per_u = []
        enh_per_u = []
        for f_val, s_val in unique_pairs:
            f_idx = FREQ_TO_INDEX[f_val]
            fx_norm, fy_norm = self._tethered_carrier_norm(f_idx)
            center = (fx_norm * float(width)).to(device=device)
            center_y = (fy_norm * s_val * float(height)).to(device=device)
            center_abs = center.abs().clamp_min(1.0)

            enh_u = self._build_single_pair_stream_masks(
                xx, yy, center, center_y, s_val, center_abs, half_plane, device,
                self.dc_width_raw, self.p1_width_raw, self.dc_mask_delta, self.p1_mask_delta,
                getattr(self, "harmonic_width_raw", None), getattr(self, "harmonic_mask_delta", None),
            )
            raw_u = self._build_single_pair_stream_masks(
                xx, yy, center, center_y, s_val, center_abs, half_plane, device,
                self.raw_dc_width_raw, self.raw_p1_width_raw, self.raw_dc_mask_delta, self.raw_p1_mask_delta,
                getattr(self, "raw_harmonic_width_raw", None), getattr(self, "raw_harmonic_mask_delta", None),
            )
            enh_per_u.append(enh_u)
            raw_per_u.append(raw_u)

        if len(unique_pairs) == 1:
            enh_dc, enh_p1, enh_harm, enh_rest = enh_per_u[0]
            raw_dc, raw_p1, raw_harm, raw_rest = raw_per_u[0]
            enh_pack = (
                enh_dc[None, None],
                [m[None, None] for m in enh_p1],
                [(p[None, None], n[None, None]) for p, n in enh_harm],
                enh_rest[None, None],
            )
            raw_pack = (
                raw_dc[None, None],
                [m[None, None] for m in raw_p1],
                [(p[None, None], n[None, None]) for p, n in raw_harm],
                raw_rest[None, None],
            )
        else:
            idx_t = torch.tensor(inv_indices, device=device, dtype=torch.long)

            def _gather(tensors: List[torch.Tensor]) -> torch.Tensor:
                return torch.stack(tensors, dim=0)[idx_t].unsqueeze(1)

            enh_pack = (
                _gather([u[0] for u in enh_per_u]),
                [_gather([u[1][i] for u in enh_per_u]) for i in range(len(self.BAND_LABELS))],
                [
                    (_gather([u[2][i][0] for u in enh_per_u]), _gather([u[2][i][1] for u in enh_per_u]))
                    for i in range(len(enh_per_u[0][2]))
                ],
                _gather([u[3] for u in enh_per_u]),
            )
            raw_pack = (
                _gather([u[0] for u in raw_per_u]),
                [_gather([u[1][i] for u in raw_per_u]) for i in range(len(self.BAND_LABELS))],
                [
                    (_gather([u[2][i][0] for u in raw_per_u]), _gather([u[2][i][1] for u in raw_per_u]))
                    for i in range(len(raw_per_u[0][2]))
                ],
                _gather([u[3] for u in raw_per_u]),
            )

        diagnostics: Dict[str, torch.Tensor] = {}
        if return_diagnostics:
            diagnostics["dc"] = enh_pack[0][:1]
            diagnostics["rest"] = enh_pack[3][:1]
            diagnostics["raw_dc"] = raw_pack[0][:1]
            diagnostics["raw_rest"] = raw_pack[3][:1]
            for i, label in enumerate(self.BAND_LABELS):
                p_e = enh_pack[1][i][:1]
                diagnostics[f"p1_{label}"] = p_e
                diagnostics[f"m1_{label}"] = self._origin_mirror(p_e)
                p_r = raw_pack[1][i][:1]
                diagnostics[f"raw_p1_{label}"] = p_r
                diagnostics[f"raw_m1_{label}"] = self._origin_mirror(p_r)

        return raw_pack, enh_pack, diagnostics

    @staticmethod
    def _spectrum(image: torch.Tensor) -> torch.Tensor:
        return torch.fft.fftshift(torch.fft.fft2(image.float(), norm="ortho"), dim=(-2, -1))

    @staticmethod
    def _field(spectrum: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.fft.ifft2(torch.fft.ifftshift(spectrum * mask, dim=(-2, -1)), norm="ortho")

    @classmethod
    def _analytic(cls, spectrum: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
        return cls._field(spectrum, positive_mask)

    def _band_limited_fill(
        self,
        ac: torch.Tensor,
        valid_mask: torch.Tensor,
        positive_wide_mask: torch.Tensor,
        clip_limit: float,
    ) -> torch.Tensor:
        """Gerchberg-Papoulis exterior fringe continuation reducing mask-edge Gibbs ringing."""
        if self.boundary_fill_iters <= 0:
            return ac * valid_mask
        sym_band = (positive_wide_mask + self._origin_mirror(positive_wide_mask)).clamp(0.0, 1.0)
        x = ac * valid_mask
        inv_mask = 1.0 - valid_mask
        for _ in range(self.boundary_fill_iters):
            est = self._field(self._spectrum(x), sym_band).real
            x = ac * valid_mask + (1.15 * est).clamp(-clip_limit, clip_limit) * inv_mask
        return x

    def _rest_context(self, field: torch.Tensor) -> torch.Tensor:
        real = field.real
        padded = F.pad(real, (1, 1, 1, 1), mode="replicate")
        grad_x = F.conv2d(padded, self.sobel_x)
        grad_y = F.conv2d(padded, self.sobel_y)
        return torch.cat((real, field.abs(), grad_x, grad_y), dim=1)

    @staticmethod
    def _md(field: torch.Tensor) -> torch.Tensor:
        return torch.cat((field.imag, field.real), dim=1)

    @staticmethod
    def _masked_direction(field: torch.Tensor, valid_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        amplitude = field.abs()
        defined = valid_mask.bool().expand_as(field) & amplitude.gt(0.0)
        safe_field = torch.where(defined, field, torch.ones_like(field))
        direction = safe_field / safe_field.abs()
        direction = torch.where(defined, direction, torch.zeros_like(direction))
        amplitude = torch.where(defined, amplitude, torch.zeros_like(amplitude))
        return direction, amplitude

    @classmethod
    def _masked_md(cls, field: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        direction, amplitude = cls._masked_direction(field, valid_mask)
        md = cls._md(direction)
        defined = valid_mask.bool() & amplitude.gt(0.0)
        background_md = torch.cat((torch.zeros_like(valid_mask), torch.ones_like(valid_mask)), dim=1)
        return torch.where(defined.expand_as(md), md, background_md)

    @staticmethod
    def demodulate_to_baseband(
        md: torch.Tensor,
        valid_mask: torch.Tensor,
        fx0: torch.Tensor,
        fy0: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Remove exact calibrated 2D carrier -> smooth baseband ``(sin, cos)`` phasor."""
        height, width = md.shape[-2:]
        device = md.device
        y_coord = torch.arange(height, device=device, dtype=torch.float32).view(1, 1, height, 1)
        x_coord = torch.arange(width, device=device, dtype=torch.float32).view(1, 1, 1, width)
        theta = (2.0 * math.pi) * (fx0 * x_coord + fy0 * y_coord)
        cos_c = torch.cos(theta)
        sin_c = torch.sin(theta)
        m, d = md[:, 0:1], md[:, 1:2]
        base_r = (d * cos_c + m * sin_c) * valid_mask
        base_i = (m * cos_c - d * sin_c) * valid_mask
        return torch.cat((base_i, base_r), dim=1), cos_c, sin_c

    @staticmethod
    def local_phase_slope_xy(
        md: torch.Tensor,
        valid_mask: torch.Tensor,
        fx0: torch.Tensor,
        fy0: torch.Tensor,
    ) -> torch.Tensor:
        """Carrier-removed wrap-free local phase gradient ``(gx, gy) / pi`` in ``[-1, 1]``."""
        m, d = md[:, 0:1], md[:, 1:2]
        # z[x+1] * conj(z[x])
        sx = m[:, :, :, 1:] * d[:, :, :, :-1] - d[:, :, :, 1:] * m[:, :, :, :-1]
        cx = d[:, :, :, 1:] * d[:, :, :, :-1] + m[:, :, :, 1:] * m[:, :, :, :-1]
        # Multiply by exp(-i * 2*pi*fx0)
        ang_x = (2.0 * math.pi) * fx0
        cos_x, sin_x = torch.cos(ang_x), torch.sin(ang_x)
        rx = cx * cos_x + sx * sin_x
        ix = sx * cos_x - cx * sin_x
        mx = valid_mask[:, :, :, 1:] * valid_mask[:, :, :, :-1]
        valid_x = (mx > 0.5) & ((rx.square() + ix.square()) > 1e-12)
        safe_rx = torch.where(valid_x, rx, torch.ones_like(rx))
        safe_ix = torch.where(valid_x, ix, torch.zeros_like(ix))
        gx_pair = (torch.atan2(safe_ix, safe_rx) / math.pi) * mx

        sy = m[:, :, 1:, :] * d[:, :, :-1, :] - d[:, :, 1:, :] * m[:, :, :-1, :]
        cy = d[:, :, 1:, :] * d[:, :, :-1, :] + m[:, :, 1:, :] * m[:, :, :-1, :]
        ang_y = (2.0 * math.pi) * fy0
        cos_y, sin_y = torch.cos(ang_y), torch.sin(ang_y)
        ry = cy * cos_y + sy * sin_y
        iy = sy * cos_y - cy * sin_y
        my = valid_mask[:, :, 1:, :] * valid_mask[:, :, :-1, :]
        valid_y = (my > 0.5) & ((ry.square() + iy.square()) > 1e-12)
        safe_ry = torch.where(valid_y, ry, torch.ones_like(ry))
        safe_iy = torch.where(valid_y, iy, torch.zeros_like(iy))
        gy_pair = (torch.atan2(safe_iy, safe_ry) / math.pi) * my

        gx = F.pad(gx_pair, (1, 0, 0, 0)) + F.pad(gx_pair, (0, 1, 0, 0))
        gx_w = F.pad(mx, (1, 0, 0, 0)) + F.pad(mx, (0, 1, 0, 0))
        gx = (gx / gx_w.clamp_min(1.0)) * valid_mask

        gy = F.pad(gy_pair, (0, 0, 1, 0)) + F.pad(gy_pair, (0, 0, 0, 1))
        gy_w = F.pad(my, (0, 0, 1, 0)) + F.pad(my, (0, 0, 0, 1))
        gy = (gy / gy_w.clamp_min(1.0)) * valid_mask
        return torch.cat((gx, gy), dim=1)

    def _demod_smooth(
        self,
        md: torch.Tensor,
        valid_mask: torch.Tensor,
        fx0: torch.Tensor,
        fy0: torch.Tensor,
        kernel_size: int = 9,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Demodulate by exact calibrated carrier, smooth in baseband, and remodulate."""
        md_base, cos_c, sin_c = self.demodulate_to_baseband(md, valid_mask, fx0, fy0)
        base_i, base_r = md_base[:, 0:1], md_base[:, 1:2]

        pad = kernel_size // 2
        packed = torch.cat((valid_mask, base_r, base_i), dim=1)
        packed = F.avg_pool2d(packed, (1, kernel_size), stride=1, padding=(0, pad))
        support, sum_r, sum_i = F.avg_pool2d(packed, (kernel_size, 1), stride=1, padding=(pad, 0)).chunk(3, dim=1)
        denom = support.clamp_min(1.0 / float(kernel_size * kernel_size))
        mean_r = sum_r / denom
        mean_i = sum_i / denom

        coherence = torch.sqrt((mean_r.square() + mean_i.square()).clamp_min(1e-12)).clamp(0.0, 1.0)
        safe_mag = coherence.clamp_min(1e-6)
        unit_r = mean_r / safe_mag
        unit_i = mean_i / safe_mag

        m_smooth = unit_i * cos_c + unit_r * sin_c
        d_smooth = unit_r * cos_c - unit_i * sin_c
        md_smooth = torch.cat((m_smooth, d_smooth), dim=1)
        background_md = torch.cat((torch.zeros_like(valid_mask), torch.ones_like(valid_mask)), dim=1)
        md_smooth = torch.where(valid_mask.bool().expand_as(md_smooth), md_smooth, background_md)

        m, d = md[:, 0:1], md[:, 1:2]
        diff_sin = (m * d_smooth - d * m_smooth) * valid_mask
        diff_cos = (d * d_smooth + m * m_smooth) * valid_mask
        smooth_diff = torch.cat((diff_sin, diff_cos), dim=1)
        return md_base, md_smooth, smooth_diff, coherence * valid_mask

    @staticmethod
    def _phase_locked_demod(
        signal: torch.Tensor,
        z_ref: torch.Tensor,
        valid_mask: torch.Tensor,
        kx: int = 21,
        ky: int = 7,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Foreground-support-normalized spatial lock-in demodulation (zero outside-mask bleed)."""
        s, c = z_ref[:, 0:1], z_ref[:, 1:2]
        br = signal * c * valid_mask
        bi = -signal * s * valid_mask  # Im{signal * conj(z_ref)} = +(B/2)*sin(phi - phi_ref)
        packed = torch.cat((valid_mask, br, bi), dim=1)
        packed = F.avg_pool2d(packed, (1, kx), stride=1, padding=(0, kx // 2), count_include_pad=False)
        packed = F.avg_pool2d(packed, (ky, 1), stride=1, padding=(ky // 2, 0), count_include_pad=False)
        w, mean_r, mean_i = packed.chunk(3, dim=1)
        denom = w.clamp_min(1.0 / float(kx * ky))
        mean_r = mean_r / denom
        mean_i = mean_i / denom

        conf = torch.sqrt((mean_r.square() + mean_i.square()).clamp_min(1e-12)).clamp(0.0, 2.0) * valid_mask
        m2 = s * mean_r + c * mean_i + 1e-5 * s
        d2 = c * mean_r - s * mean_i + 1e-5 * c
        md_pld = F.normalize(torch.cat((m2, d2), dim=1), dim=1, eps=1e-6)
        background_md = torch.cat((torch.zeros_like(valid_mask), torch.ones_like(valid_mask)), dim=1)
        md_pld = torch.where(valid_mask.bool().expand_as(md_pld), md_pld, background_md)
        return md_pld, conf

    def _run_fusion(self, fusion_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.fusion_stem(fusion_features)
        for block in self.fusion_blocks:
            h = h + block(h)
        logits = self.fusion_head(h)
        return h, logits

    def forward(
        self,
        raw_ac: torch.Tensor,
        enh_ac: torch.Tensor,
        local_mean: torch.Tensor,
        local_std: torch.Tensor,
        local_support: torch.Tensor,
        enhancement_features: torch.Tensor,
        valid_mask: torch.Tensor,
        freq_ids: torch.Tensor,
        fy_signs: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        height, width = raw_ac.shape[-2:]
        device = raw_ac.device

        (raw_dc_mask, raw_positive_masks, raw_harmonic_masks, raw_rest_mask), (
            _enh_dc_mask, enh_positive_masks, enh_harmonic_masks, enh_rest_mask
        ), diagnostics = self._build_batched_masks(
            height, width, freq_ids, fy_signs, device, return_diagnostics=return_diagnostics
        )

        raw_filled = self._band_limited_fill(raw_ac, valid_mask, raw_positive_masks[2], clip_limit=1.5)
        enh_filled = self._band_limited_fill(enh_ac, valid_mask, enh_positive_masks[2], clip_limit=3.5)
        raw_spectrum = self._spectrum(raw_filled)
        enhanced_spectrum = self._spectrum(enh_filled)

        raw_candidates = [self._analytic(raw_spectrum, positive) for positive in raw_positive_masks]
        enhanced_candidates = [self._analytic(enhanced_spectrum, positive) for positive in enh_positive_masks]
        candidates = torch.cat((*raw_candidates, *enhanced_candidates), dim=1)
        candidate_directions, candidate_amplitudes = self._masked_direction(candidates, valid_mask)
        consensus_field = candidate_directions.sum(dim=1, keepdim=True)
        consensus_direction, consensus_amplitude = self._masked_direction(consensus_field, valid_mask)
        consensus_confidence = (consensus_amplitude / 6.0).clamp(0.0, 1.0) * valid_mask

        candidate_consistency = (
            candidate_directions.real * consensus_direction.real
            + candidate_directions.imag * consensus_direction.imag
        )
        candidate_consistency = torch.where(
            candidate_amplitudes.gt(0.0), candidate_consistency, torch.zeros_like(candidate_consistency)
        )
        amplitude_features = torch.log1p(candidate_amplitudes)
        direction_features = torch.cat((candidate_directions.imag, candidate_directions.real), dim=1)
        fusion_features = torch.cat(
            (
                enhancement_features,
                direction_features,
                amplitude_features,
                candidate_consistency,
                local_mean,
                local_std,
                local_support,
            ),
            dim=1,
        )
        if self.training and torch.is_grad_enabled():
            fusion_context, fusion_logits = checkpoint(self._run_fusion, fusion_features, use_reentrant=False)
        else:
            fusion_context, fusion_logits = self._run_fusion(fusion_features)

        fusion_weights = torch.softmax(fusion_logits, dim=1)
        fused_field = (fusion_weights * candidate_directions).sum(dim=1, keepdim=True)

        md0_fft = self._masked_md(fused_field, valid_mask)
        md0_raw = self._masked_md(raw_candidates[1], valid_mask)
        md0_enhanced = self._masked_md(enhanced_candidates[1], valid_mask)

        fx0, fy0 = self.calibrated_carrier_batch(freq_ids, fy_signs)
        md0_fft_base, md0_smooth, smooth_diff, baseband_coherence = self._demod_smooth(
            md0_fft, valid_mask, fx0, fy0, kernel_size=9
        )
        fft_slope_xy = self.local_phase_slope_xy(md0_fft, valid_mask, fx0, fy0)

        # Boundary-safe & slope-adaptive foreground-masked lock-in demodulation
        z_ref = md0_smooth.detach()
        md0_pld1, pld_conf1 = self._phase_locked_demod(enh_ac, z_ref, valid_mask, kx=21, ky=7)
        md0_pld2, pld_conf2 = self._phase_locked_demod(enh_ac, z_ref, valid_mask, kx=11, ky=5)
        m_f, d_f = md0_fft[:, 0:1], md0_fft[:, 1:2]
        m_p, d_p = md0_pld1[:, 0:1], md0_pld1[:, 1:2]
        pld_diff1 = torch.cat(((m_f * d_p - d_f * m_p) * valid_mask, (d_f * d_p + m_f * m_p) * valid_mask), dim=1)

        correction_features = torch.cat(
            (
                fusion_context,
                md0_fft,
                md0_fft_base,
                md0_smooth,
                smooth_diff,
                baseband_coherence,
                md0_pld1,
                pld_diff1,
                pld_conf1,
                md0_pld2,
                pld_conf2,
                md0_raw,
                md0_enhanced,
                consensus_confidence,
                fft_slope_xy,
                raw_ac,
                enh_ac,
                local_mean,
                local_std,
                local_support,
            ),
            dim=1,
        )
        md0, dphi0 = self.phase_refiner(correction_features, md0_fft)
        background_md = torch.cat((torch.zeros_like(valid_mask), torch.ones_like(valid_mask)), dim=1)
        md0 = torch.where(valid_mask.bool().expand_as(md0), md0, background_md)

        md0_base, _, _ = self.demodulate_to_baseband(md0, valid_mask, fx0, fy0)
        md0_slope_xy = self.local_phase_slope_xy(md0, valid_mask, fx0, fy0)

        dc_raw = self._field(self._spectrum(raw_ac * valid_mask), raw_dc_mask)
        rest_raw = self._field(raw_spectrum, raw_rest_mask)
        rest_enhanced = self._field(enhanced_spectrum, enh_rest_mask)
        dphi0_cue = (dphi0 / math.pi) * valid_mask

        # Core context = 28 channels (including carrier-free md0_base & md0_slope_xy for deep UNet scales)
        context_parts = [
            dc_raw.real,
            local_mean,
            local_std,
            local_support,
            md0,
            md0_base,
            md0_slope_xy,
            md0_fft,
            md0_pld1,
            pld_conf1,
            smooth_diff,
            baseband_coherence,
            consensus_confidence,
            dphi0_cue,
        ]
        if self.frequency_mode == "full":
            for (raw_pos, _raw_neg), (enh_pos, _enh_neg) in zip(raw_harmonic_masks, enh_harmonic_masks):
                raw_harmonic = self._analytic(raw_spectrum, raw_pos)
                enhanced_harmonic = self._analytic(enhanced_spectrum, enh_pos)
                context_parts.extend(
                    (raw_harmonic.imag, raw_harmonic.real, enhanced_harmonic.imag, enhanced_harmonic.real)
                )

        context_parts.extend((self._rest_context(rest_raw), self._rest_context(rest_enhanced)))
        frequency_context = torch.cat(context_parts, dim=1) * valid_mask

        if return_diagnostics:
            for index, label in enumerate(
                ("raw_narrow", "raw_medium", "raw_wide", "enhanced_narrow", "enhanced_medium", "enhanced_wide")
            ):
                diagnostics[f"fusion_{label}"] = fusion_weights[:1, index : index + 1] * valid_mask[:1]

        diagnostics["md0_fft"] = md0_fft
        diagnostics["fusion_enh_weight"] = fusion_weights[:, 3:6].sum(dim=1, keepdim=True) * valid_mask
        diagnostics["refiner_delta_mag"] = dphi0.abs() * valid_mask
        return md0, md0_raw, md0_enhanced, frequency_context, diagnostics


class FourierUnit(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(2 * channels, 2 * channels, 1, bias=False)
        self.norm = nn.GroupNorm(_group_count(2 * channels), 2 * channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        spectrum = torch.fft.rfft2(x.float(), norm="ortho")
        split = torch.cat((spectrum.real, spectrum.imag), dim=1)
        split = F.silu(self.norm(self.conv(split)), inplace=True)
        real, imag = split.chunk(2, dim=1)
        return torch.fft.irfft2(torch.complex(real, imag), s=(height, width), norm="ortho")


class FFCBlock(nn.Module):
    """Global Fourier-spatial mixer at the 1/16 U-Net bottleneck."""

    def __init__(self, channels: int):
        super().__init__()
        local_channels = channels // 2
        global_channels = channels - local_channels
        self.local_channels = local_channels
        self.local = conv_norm_act(local_channels, local_channels)
        self.global_spatial = conv_norm_act(global_channels, global_channels)
        self.global_fourier = FourierUnit(global_channels)
        self.local_to_global = nn.Conv2d(local_channels, global_channels, 1)
        self.global_to_local = nn.Conv2d(global_channels, local_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local, global_ = torch.split(x, [self.local_channels, x.shape[1] - self.local_channels], dim=1)
        local_out = self.local(local) + self.global_to_local(global_)
        global_out = self.global_spatial(global_) + self.global_fourier(global_) + self.local_to_global(local)
        return torch.cat((local_out, global_out), dim=1)


class MultiScaleBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        branch_channels = max(channels // 4, 4)
        self.branch1 = conv_norm_act(channels, branch_channels, 1)
        self.branch3 = conv_norm_act(channels, branch_channels, 3)
        self.branch7 = conv_norm_act(channels, branch_channels, 7)
        self.fuse = conv_norm_act(3 * branch_channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        merged = torch.cat((self.branch1(x), self.branch3(x), self.branch7(x)), dim=1)
        return x + self.fuse(merged)


class HarmonicAwareSkipAttention(nn.Module):
    """Zero-initialized residual spatial gate on U-Net skip connections."""

    def __init__(self, hidden_channels: int = 8):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(4, hidden_channels, 3, 1, 1, bias=False),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 3, 1, 1, bias=True),
        )
        nn.init.zeros_(self.spatial[-1].weight)
        nn.init.zeros_(self.spatial[-1].bias)

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if skip.shape[-2:] != gate.shape[-2:]:
            gate = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        local_mean = F.avg_pool2d(F.pad(skip, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1, padding=0)
        high_pass = skip - local_mean
        descriptor = torch.cat(
            (
                skip.mean(dim=1, keepdim=True),
                high_pass.abs().mean(dim=1, keepdim=True),
                gate.mean(dim=1, keepdim=True),
                gate.abs().mean(dim=1, keepdim=True),
            ),
            dim=1,
        )
        weight = 2.0 * torch.sigmoid(self.spatial(descriptor))
        return skip * weight


class AnchoredPhaseHead(nn.Module):
    """Pure SO(2) phase-rotation head strictly anchored to ``md0``.

    Eliminates the non-identifiable ``alpha`` / ``direct_md`` bypass that caused
    v3/v4 to abandon ``md0`` and degrade 40.5% of validation pixels. Starts at
    exact ``dphi=0`` (``md == md0``), preserves ``||md|| == 1`` everywhere, and
    covers ``(-1.25*pi, +1.25*pi)`` without antipodal ``tanh`` saturation.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.refine = ResBlock(channels)
        self.depthwise = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1, 1, 0, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
        )
        self.output = nn.Conv2d(channels, 1, 3, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor, md0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dphi = (1.25 * math.pi) * torch.tanh(self.output(self.depthwise(self.refine(x))).float())
        sin_d, cos_d = torch.sin(dphi), torch.cos(dphi)
        m0, d0 = md0[:, 0:1], md0[:, 1:2]
        m = m0 * cos_d + d0 * sin_d
        d = d0 * cos_d - m0 * sin_d
        return torch.cat((m, d), dim=1), dphi


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.low_pass = AntiAliasedDownsample(in_channels)
        self.project = conv_norm_act(in_channels, out_channels)
        self.refine = ResBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refine(self.project(self.low_pass(x)))


class PhaseUNet(nn.Module):
    """Lightweight 1/16 anti-aliased FFC U-Net (~3.1M params at ``base=24``)."""

    def __init__(self, input_channels: int, base_channels: int = 24, dropout: float = 0.05):
        super().__init__()
        self.deep_drop = nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity()
        b = base_channels
        c0, c1, c2, c3, c4 = b, 2 * b, 4 * b, 6 * b, 8 * b

        self.input_projection = conv_norm_act(input_channels, c0)
        self.enc0 = ResBlock(c0)
        self.enc1 = DownBlock(c0, c1)
        self.enc2 = DownBlock(c1, c2)
        self.enc3 = DownBlock(c2, c3)
        self.enc4 = DownBlock(c3, c4)

        self.bottleneck = nn.Sequential(FFCBlock(c4), MultiScaleBlock(c4), ResBlock(c4, dilation=2))

        self.attn3 = HarmonicAwareSkipAttention()
        self.attn2 = HarmonicAwareSkipAttention()
        self.attn1 = HarmonicAwareSkipAttention()
        self.attn0 = HarmonicAwareSkipAttention()

        self.dec3 = nn.Sequential(conv_norm_act(c4 + c3, c3), ResBlock(c3))
        self.dec2 = nn.Sequential(conv_norm_act(c3 + c2, c2), ResBlock(c2))
        self.dec1 = nn.Sequential(conv_norm_act(c2 + c1, c1), ResBlock(c1))
        self.dec0 = nn.Sequential(conv_norm_act(c1 + c0, c0), ResBlock(c0))
        self.output_head = AnchoredPhaseHead(c0)

    @staticmethod
    def _up_to(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

    def _decode(
        self,
        y: torch.Tensor,
        skip: torch.Tensor,
        attention: HarmonicAwareSkipAttention,
        decoder: nn.Module,
    ) -> torch.Tensor:
        y = self._up_to(y, skip)
        skip = attention(skip, y)
        return decoder(torch.cat((y, skip), dim=1))

    def forward(self, x: torch.Tensor, md0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skip0 = self.enc0(self.input_projection(x))      # 1
        skip1 = self.enc1(skip0)                         # 1/2
        skip2 = self.enc2(skip1)                         # 1/4
        skip3 = self.enc3(skip2)                         # 1/8
        encoded = self.deep_drop(self.enc4(skip3))       # 1/16

        y = self.deep_drop(self.bottleneck(encoded))
        y = self.deep_drop(self._decode(y, skip3, self.attn3, self.dec3))
        y = self._decode(y, skip2, self.attn2, self.dec2)
        y = self._decode(y, skip1, self.attn1, self.dec1)
        y = self._decode(y, skip0, self.attn0, self.dec0)
        return self.output_head(y, md0)


class FourierPhaseNet(nn.Module):
    """Detached physics-tethered tri-frequency phase initialization & SO(2) U-Net."""

    def __init__(
        self,
        fringe_frequency: int = 70,
        enhancer_channels: int = 64,
        base_channels: int = 24,
        mask_grid_size: int = 32,
        frequency_mode: str = "core",
        carrier_center_normalized: Any = None,
        carrier_centers_normalized: Any = None,
        unet_dropout: float = 0.05,
        boundary_fill_iters: int = 2,
        detach_frontend: bool = True,
    ):
        super().__init__()
        centers_arg = carrier_centers_normalized if carrier_centers_normalized is not None else carrier_center_normalized
        self.detach_frontend = bool(detach_frontend)
        self.fringe_frequency = int(fringe_frequency)
        self.config = {
            "fringe_frequency": self.fringe_frequency,
            "enhancer_channels": int(enhancer_channels),
            "base_channels": int(base_channels),
            "mask_grid_size": int(mask_grid_size),
            "frequency_mode": frequency_mode,
            "carrier_centers_normalized": centers_arg,
            "unet_dropout": float(unet_dropout),
            "boundary_fill_iters": int(boundary_fill_iters),
            "detach_frontend": self.detach_frontend,
        }
        self.input_features = InputFeatureBuilder()
        self.fringe_enhancer = FringeEnhancer(enhancer_channels)
        self.phase_extractor = FourierPhaseExtractor(
            context_channels=enhancer_channels,
            fringe_frequency=fringe_frequency,
            mask_grid_size=mask_grid_size,
            frequency_mode=frequency_mode,
            carrier_centers_normalized=centers_arg,
            boundary_fill_iters=boundary_fill_iters,
        )
        frequency_channels = 28 if frequency_mode == "core" else 36
        # enhancement_features + frequency_context + input_features(5) + enh_ac(1) + freq_scale(1)
        predictor_channels = enhancer_channels + frequency_channels + InputFeatureBuilder.output_channels + 2
        self.phase_unet = PhaseUNet(predictor_channels, base_channels, dropout=unet_dropout)

    def _prepare_freq_and_sign(
        self,
        batch_size: int,
        device: torch.device,
        fringe_frequency: int | torch.Tensor | None,
        fy_sign: float | torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if fringe_frequency is None:
            freq_ids = torch.full((batch_size,), self.fringe_frequency, device=device, dtype=torch.long)
        elif torch.is_tensor(fringe_frequency):
            freq_ids = fringe_frequency.to(device=device, dtype=torch.long).view(-1)
            if freq_ids.numel() == 1 and batch_size > 1:
                freq_ids = freq_ids.expand(batch_size)
        else:
            freq_ids = torch.full((batch_size,), int(fringe_frequency), device=device, dtype=torch.long)

        if fy_sign is None:
            fy_signs = torch.ones((batch_size,), device=device, dtype=torch.float32)
        elif torch.is_tensor(fy_sign):
            fy_signs = fy_sign.to(device=device, dtype=torch.float32).view(-1)
            if fy_signs.numel() == 1 and batch_size > 1:
                fy_signs = fy_signs.expand(batch_size)
        else:
            fy_signs = torch.full((batch_size,), float(fy_sign), device=device, dtype=torch.float32)
        return freq_ids, fy_signs

    def forward(
        self,
        image: torch.Tensor,
        valid_mask: torch.Tensor,
        return_masks: bool = False,
        fringe_frequency: int | torch.Tensor | None = None,
        fy_sign: float | torch.Tensor | None = None,
        frontend_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError(f"expected (B,1,H,W), got {tuple(image.shape)}")
        if valid_mask.shape != image.shape:
            raise ValueError(f"expected valid mask shape {tuple(image.shape)}, got {tuple(valid_mask.shape)}")

        batch_size, _, height, width = image.shape
        device = image.device
        image = image.float().clamp(0.0, 1.0)
        valid_mask = valid_mask.to(device=device).gt(0.0).to(dtype=image.dtype)
        image = image * valid_mask

        freq_ids, fy_signs = self._prepare_freq_and_sign(batch_size, device, fringe_frequency, fy_sign)
        fx0, _ = self.phase_extractor.calibrated_carrier_batch(freq_ids, fy_signs)
        freq_scale_map = (fx0 / REFERENCE_CARRIER_FX_70).expand(batch_size, 1, height, width) * valid_mask

        input_features = self.input_features(image) * valid_mask
        raw_ac, raw_norm, local_mean, local_std, local_support = compute_local_bnftp_stats(image, valid_mask)
        enh_inputs = torch.cat(
            (input_features, raw_norm, local_mean, local_std, local_support, freq_scale_map), dim=1
        ) * valid_mask
        enh_ac, vis_enhanced, enhancement_features = self.fringe_enhancer(raw_norm, enh_inputs, valid_mask)

        initial_md, raw_initial_md, enhanced_initial_md, frequency_context, diagnostics = self.phase_extractor(
            raw_ac,
            enh_ac,
            local_mean,
            local_std,
            local_support,
            enhancement_features,
            valid_mask,
            freq_ids=freq_ids,
            fy_signs=fy_signs,
            return_diagnostics=return_masks,
        )

        enhancer_strength = F.softplus(self.fringe_enhancer.strength_raw) + 1e-4
        background_md = torch.cat((torch.zeros_like(valid_mask), torch.ones_like(valid_mask)), dim=1)

        if frontend_only:
            refined_md = initial_md
            unet_delta_mag = torch.zeros_like(valid_mask)
        else:
            if self.detach_frontend:
                unet_enh_feat = enhancement_features.detach()
                unet_freq_ctx = frequency_context.detach()
                unet_enh_ac = enh_ac.detach()
                unet_anchor = initial_md.detach()
            else:
                unet_enh_feat = enhancement_features
                unet_freq_ctx = frequency_context
                unet_enh_ac = enh_ac
                unet_anchor = initial_md

            refinement_features = torch.cat(
                (unet_enh_feat, unet_freq_ctx, input_features, unet_enh_ac, freq_scale_map),
                dim=1,
            ) * valid_mask
            refined_md, dphi_unet = self.phase_unet(refinement_features, unet_anchor)
            refined_md = torch.where(valid_mask.bool().expand_as(refined_md), refined_md, background_md)
            unet_delta_mag = dphi_unet.abs() * valid_mask

        output: Dict[str, torch.Tensor] = {
            "md": refined_md,
            "md0": initial_md,
            "md0_fft": diagnostics.pop("md0_fft"),
            "md0_raw": raw_initial_md,
            "md0_enhanced": enhanced_initial_md,
            "enhanced_image": vis_enhanced,
            "fusion_enh_weight": diagnostics.pop("fusion_enh_weight"),
            "refiner_delta_mag": diagnostics.pop("refiner_delta_mag"),
            "unet_delta_mag": unet_delta_mag,
            "enhancer_strength": enhancer_strength,
        }
        if return_masks:
            for name, value in diagnostics.items():
                output[f"mask_{name}"] = value
        return output


def wrapped_phase(md: torch.Tensor) -> torch.Tensor:
    """Convert channel order ``(M,D)`` to wrapped phase in ``[0,2*pi)``."""
    return torch.remainder(torch.atan2(md[:, 0], md[:, 1]), 2.0 * math.pi)
