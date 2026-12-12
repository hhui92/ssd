
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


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
    window: int = 23,
    std_floor: float = 0.004,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic foreground-masked BNFTP exposure & contrast decomposition."""
    image = image.float()
    valid_mask = valid_mask.float()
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
    """Joint tri-frequency unclamped zero-mean AC fringe restorer (disentangles static A, B across 70/64/59)."""

    def __init__(self, in_channels: int, channels: int = 64, num_freqs: int = 3, extractor_channels: int = 64):
        super().__init__()
        self.num_freqs = int(num_freqs)
        self.extractor_channels = int(extractor_channels)
        self.stem = nn.Sequential(
            nn.Conv2d(int(in_channels), channels, 3, padding=1, bias=False, padding_mode="reflect"),
            nn.GroupNorm(_group_count(channels), channels),
            nn.SiLU(inplace=True),
        )
        self.pre_blocks = nn.ModuleList(
            [
                ToneAdaptiveResidualBlock(channels, dilation=1),
                ToneAdaptiveResidualBlock(channels, dilation=2),
            ]
        )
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
        self.ac_head = nn.Conv2d(channels, self.num_freqs, 3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.ac_head.weight)
        nn.init.zeros_(self.ac_head.bias)
        self.strength_raw = nn.Parameter(self._inverse_softplus(torch.full((1, self.num_freqs, 1, 1), 0.35)))
        self.freq_proj = nn.Sequential(
            nn.Conv2d(channels, self.num_freqs * self.extractor_channels, 1, bias=False),
            nn.GroupNorm(_group_count(self.num_freqs * self.extractor_channels), self.num_freqs * self.extractor_channels),
            nn.SiLU(inplace=True),
        )
        self._channels_last: bool = False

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
        if self._channels_last and enh_inputs.is_cuda and torch.is_autocast_enabled("cuda"):
            ac_dtype = torch.get_autocast_dtype("cuda")
            enh_in = enh_inputs.to(dtype=ac_dtype, memory_format=torch.channels_last)
            vm_c = valid_mask.to(dtype=ac_dtype)
        elif self._channels_last:
            enh_in = enh_inputs.to(memory_format=torch.channels_last)
            vm_c = valid_mask
        else:
            enh_in, vm_c = enh_inputs, valid_mask

        context = self.stem(enh_in) * vm_c
        for block in self.pre_blocks:
            context = block(context) * vm_c

        meso = self._meso_context(context)
        context = F.silu(context + meso) * vm_c

        for block in self.post_blocks:
            context = block(context) * vm_c

        strength = F.softplus(self.strength_raw) + 1e-4
        delta_ac = 3.0 * torch.tanh(self.ac_head(context).float())
        enh_ac = (raw_norm + strength * delta_ac) * valid_mask
        b, _, h, w = context.shape
        per_freq_ctx = (self.freq_proj(context) * vm_c).reshape(b * self.num_freqs, self.extractor_channels, h, w)
        return enh_ac, context, per_freq_ctx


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
        self.sin_head = nn.Conv2d(hidden, 1, 1)
        self.cos_head = nn.Conv2d(hidden, 1, 1)
        nn.init.zeros_(self.sin_head.weight)
        nn.init.zeros_(self.sin_head.bias)
        nn.init.zeros_(self.cos_head.weight)
        nn.init.zeros_(self.cos_head.bias)
        self._channels_last: bool = False
        self._compiled_dphi_box: List[Any] = []

    def _predict_rot(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
        u = 0.25 * self.sin_head(x).float()
        v = 1.0 + 0.25 * self.cos_head(x).float()
        inv_n = torch.rsqrt(u * u + v * v + 1e-4)
        return u * inv_n, v * inv_n

    def forward(self, features: torch.Tensor, md: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._channels_last and features.is_cuda and torch.is_autocast_enabled("cuda"):
            features = features.to(dtype=torch.get_autocast_dtype("cuda"), memory_format=torch.channels_last)
        elif self._channels_last:
            features = features.to(memory_format=torch.channels_last)
        fn = self._compiled_dphi_box[0] if self._compiled_dphi_box else self._predict_rot
        sin_d, cos_d = fn(features)
        m0, d0 = md[:, 0:1], md[:, 1:2]
        m = m0 * cos_d + d0 * sin_d
        d = d0 * cos_d - m0 * sin_d
        updated = F.normalize(torch.cat((m, d), dim=1), dim=1, eps=1e-6)
        return updated, torch.atan2(sin_d, cos_d)


def _resolve_carrier_table(carrier_centers_normalized: Any) -> torch.Tensor:
    """Build a ``(3, 2)`` calibrated carrier table for ``(70, 64, 59)``."""
    ref_fx = REFERENCE_CARRIER_FX_70
    ref_fy = REFERENCE_CARRIER_FY_70

    if isinstance(carrier_centers_normalized, Mapping) and carrier_centers_normalized:
        if "70" in carrier_centers_normalized or 70 in carrier_centers_normalized:
            c70 = carrier_centers_normalized.get("70", carrier_centers_normalized.get(70))
            ref_fx, ref_fy = float(c70[0]), float(c70[1])
        else:
            first_key = next(iter(carrier_centers_normalized))
            c_any = carrier_centers_normalized[first_key]
            f_any = float(first_key)
            ref_fx = float(c_any[0]) * (70.0 / f_any)
            ref_fy = float(c_any[1]) * (70.0 / f_any)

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
        mask_grid_size: int = 32,
        carrier_centers_normalized: Any = None,
        boundary_fill_iters: int = 2,
    ):
        super().__init__()
        if mask_grid_size < 4:
            raise ValueError("mask_grid_size must be at least 4")

        self.context_channels = int(context_channels)
        self.mask_grid_size = int(mask_grid_size)
        self.boundary_fill_iters = int(boundary_fill_iters)

        cal_table = _resolve_carrier_table(carrier_centers_normalized)
        self.register_buffer("cal_centers", cal_table, persistent=True)
        # Tightly tethered fine-tuning (+/-3% fx, +/-0.002 fy) prevents carrier drift
        self.carrier_delta_raw = nn.Parameter(torch.zeros(len(SUPPORTED_FRINGE_FREQUENCIES), 2))

        # Dimensionless passband width ratios & carrier-covariant local grids (shared across 70/64/59)
        self.dc_width_raw = nn.Parameter(self._inverse_softplus(torch.tensor((0.38, 0.38))))
        enh_init_bandwidths = torch.tensor(((0.32, 0.36), (0.60, 0.68), (1.80, 1.80)))
        raw_init_bandwidths = torch.tensor(((0.32, 0.36), (0.60, 0.68), (0.95, 1.05)))
        self.p1_width_raw = nn.Parameter(self._inverse_softplus(enh_init_bandwidths))
        self.dc_mask_delta = nn.Parameter(torch.zeros(1, 1, mask_grid_size, mask_grid_size))
        self.p1_mask_delta = nn.Parameter(torch.zeros(3, 1, mask_grid_size, mask_grid_size))

        self.raw_dc_width_raw = nn.Parameter(self._inverse_softplus(torch.tensor((0.40, 0.40))))
        self.raw_p1_width_raw = nn.Parameter(self._inverse_softplus(raw_init_bandwidths))
        self.raw_dc_mask_delta = nn.Parameter(torch.zeros(1, 1, mask_grid_size, mask_grid_size))
        self.raw_p1_mask_delta = nn.Parameter(torch.zeros(3, 1, mask_grid_size, mask_grid_size))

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

        self.phase_refiner = LocalPhaseRefiner(hidden + 29, hidden=32)

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        self.register_buffer("sobel_x", sobel_x[None, None], persistent=False)
        self.register_buffer("sobel_y", sobel_x.t()[None, None].contiguous(), persistent=False)
        self._freq_grid_cache: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._channels_last: bool = False
        self._compiled_ops: Dict[str, Any] = {}

    @staticmethod
    def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
        return value + torch.log(-torch.expm1(-value))

    def _tethered_carrier_norm(self, freq_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        base_fx = self.cal_centers[freq_idx, 0]
        base_fy = self.cal_centers[freq_idx, 1]
        fx = base_fx * (1.0 + 0.03 * torch.tanh(self.carrier_delta_raw[freq_idx, 0]))
        fy = base_fy + 0.002 * torch.tanh(self.carrier_delta_raw[freq_idx, 1])
        return fx, fy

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
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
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

        occupied_max = torch.stack([*positive_masks, *negative_masks], dim=0).amax(dim=0)
        rest_mask = (1.0 - dc_mask) * (1.0 - occupied_max).clamp(0.0, 1.0)
        return dc_mask, positive_masks, rest_mask

    def _get_freq_grid(
        self, height: int, width: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (height, width, str(device))
        cached = self._freq_grid_cache.get(key)
        if cached is not None:
            return cached
        fy = torch.arange(height, device=device, dtype=torch.float32) - height // 2
        fx = torch.arange(width, device=device, dtype=torch.float32) - width // 2
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        half_plane = torch.sigmoid(xx / 2.0)
        self._freq_grid_cache[key] = (yy, xx, half_plane)
        return yy, xx, half_plane

    def _build_all_freq_masks(
        self,
        height: int,
        width: int,
        batch_size: int,
        fy_signs_b: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[
        Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor],
        Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor],
    ]:
        """Zero-CPU-sync mask builder for all SUPPORTED_FRINGE_FREQUENCIES laid out as (B * F, 1, H, W)."""
        yy, xx, half_plane = self._get_freq_grid(height, width, device)
        nf = len(SUPPORTED_FRINGE_FREQUENCIES)
        n_bands = len(self.BAND_LABELS)
        need_neg = fy_signs_b is not None

        def _build_for_sign(s_val: float):
            raw_list, enh_list = [], []
            for f_val in SUPPORTED_FRINGE_FREQUENCIES:
                f_idx = FREQ_TO_INDEX[f_val]
                fx_norm, fy_norm = self._tethered_carrier_norm(f_idx)
                center = (fx_norm * float(width)).to(device=device)
                center_y = (fy_norm * s_val * float(height)).to(device=device)
                center_abs = center.abs().clamp_min(1.0)
                enh_list.append(
                    self._build_single_pair_stream_masks(
                        xx, yy, center, center_y, s_val, center_abs, half_plane, device,
                        self.dc_width_raw, self.p1_width_raw, self.dc_mask_delta, self.p1_mask_delta,
                    )
                )
                raw_list.append(
                    self._build_single_pair_stream_masks(
                        xx, yy, center, center_y, s_val, center_abs, half_plane, device,
                        self.raw_dc_width_raw, self.raw_p1_width_raw, self.raw_dc_mask_delta, self.raw_p1_mask_delta,
                    )
                )
            return raw_list, enh_list

        raw_pos, enh_pos = _build_for_sign(1.0)
        if need_neg:
            raw_neg, enh_neg = _build_for_sign(-1.0)
            is_pos = (fy_signs_b >= 0.0).view(batch_size, 1, 1, 1)

        def _select_pack(pos_list, neg_list):
            def _sel(pos_t: torch.Tensor, neg_t: Optional[torch.Tensor]) -> torch.Tensor:
                p = pos_t.unsqueeze(0)
                if neg_t is None:
                    out = p.expand(batch_size, nf, height, width)
                else:
                    out = torch.where(is_pos, p, neg_t.unsqueeze(0))
                return out.reshape(batch_size * nf, 1, height, width)

            dc_p = torch.stack([u[0] for u in pos_list], dim=0)
            dc_n = torch.stack([u[0] for u in neg_list], dim=0) if neg_list is not None else None
            dc_out = _sel(dc_p, dc_n)

            p1_out = []
            for bi in range(n_bands):
                p_b = torch.stack([u[1][bi] for u in pos_list], dim=0)
                n_b = torch.stack([u[1][bi] for u in neg_list], dim=0) if neg_list is not None else None
                p1_out.append(_sel(p_b, n_b))

            rest_p = torch.stack([u[2] for u in pos_list], dim=0)
            rest_n = torch.stack([u[2] for u in neg_list], dim=0) if neg_list is not None else None
            rest_out = _sel(rest_p, rest_n)
            return dc_out, p1_out, rest_out

        raw_pack = _select_pack(raw_pos, raw_neg if need_neg else None)
        enh_pack = _select_pack(enh_pos, enh_neg if need_neg else None)
        return raw_pack, enh_pack

    @staticmethod
    def _spectrum(image: torch.Tensor) -> torch.Tensor:
        return torch.fft.fftshift(torch.fft.fft2(image.float(), norm="ortho"), dim=(-2, -1))

    def _band_limited_fill(
        self,
        ac: torch.Tensor,
        valid_mask: torch.Tensor,
        positive_wide_mask: torch.Tensor,
        clip_limit: float,
    ) -> torch.Tensor:
        """Gerchberg-Papoulis exterior fringe continuation reducing mask-edge Gibbs ringing (exact rfft2 half-spectrum)."""
        if self.boundary_fill_iters <= 0:
            return ac * valid_mask
        sym_band = (positive_wide_mask + self._origin_mirror(positive_wide_mask)).clamp(0.0, 1.0)
        h, w = ac.shape[-2:]
        sym_r = torch.fft.ifftshift(sym_band, dim=(-2, -1))[..., : w // 2 + 1]
        x = ac * valid_mask
        inv_mask = 1.0 - valid_mask
        for _ in range(self.boundary_fill_iters):
            est = torch.fft.irfft2(torch.fft.rfft2(x.float(), norm="ortho") * sym_r, s=(h, w), norm="ortho")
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
        sx = m[:, :, :, 1:] * d[:, :, :, :-1] - d[:, :, :, 1:] * m[:, :, :, :-1]
        cx = d[:, :, :, 1:] * d[:, :, :, :-1] + m[:, :, :, 1:] * m[:, :, :, :-1]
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
        bi = -signal * s * valid_mask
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
        precomputed_masks: Any = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        height, width = raw_ac.shape[-2:]
        device = raw_ac.device

        if precomputed_masks is None:
            nf = len(SUPPORTED_FRINGE_FREQUENCIES)
            b_est = raw_ac.shape[0] // nf
            precomputed_masks = self._build_all_freq_masks(height, width, b_est, fy_signs[::nf], device)
        (raw_dc_mask, raw_positive_masks, raw_rest_mask), (
            _enh_dc_mask, enh_positive_masks, enh_rest_mask
        ) = precomputed_masks

        raw_filled = self._band_limited_fill(raw_ac, valid_mask, raw_positive_masks[2], clip_limit=1.5)
        enh_filled = self._band_limited_fill(enh_ac, valid_mask, enh_positive_masks[2], clip_limit=3.5)
        raw_spectrum = self._spectrum(raw_filled)
        enhanced_spectrum = self._spectrum(enh_filled)

        raw_p1_3 = torch.cat(raw_positive_masks, dim=1)
        enh_p1_3 = torch.cat(enh_positive_masks, dim=1)
        spec_6 = torch.cat((raw_spectrum * raw_p1_3, enhanced_spectrum * enh_p1_3), dim=1)
        candidates = torch.fft.ifft2(torch.fft.ifftshift(spec_6, dim=(-2, -1)), norm="ortho")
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
        if self._channels_last and fusion_features.is_cuda and torch.is_autocast_enabled("cuda"):
            fusion_in = fusion_features.to(dtype=torch.get_autocast_dtype("cuda"), memory_format=torch.channels_last)
        elif self._channels_last:
            fusion_in = fusion_features.to(memory_format=torch.channels_last)
        else:
            fusion_in = fusion_features

        fuse_fn = self._compiled_ops.get("run_fusion", self._run_fusion)
        fusion_context, fusion_logits = fuse_fn(fusion_in)

        fusion_weights = torch.softmax(fusion_logits, dim=1)
        fused_field = (fusion_weights * candidate_directions).sum(dim=1, keepdim=True)

        md0_fft = self._masked_md(fused_field, valid_mask)
        md0_raw = self._masked_md(candidates[:, 1:2], valid_mask)
        md0_enhanced = self._masked_md(candidates[:, 4:5], valid_mask)

        fx0, fy0 = self.calibrated_carrier_batch(freq_ids, fy_signs)
        demod_fn = self._compiled_ops.get("demod_smooth", self._demod_smooth)
        slope_fn = self._compiled_ops.get("slope_xy", self.local_phase_slope_xy)
        pld_fn = self._compiled_ops.get("pld", self._phase_locked_demod)

        md0_fft_base, md0_smooth, smooth_diff, baseband_coherence = demod_fn(
            md0_fft, valid_mask, fx0, fy0, kernel_size=9
        )
        fft_slope_xy = slope_fn(md0_fft, valid_mask, fx0, fy0)

        # Boundary-safe & slope-adaptive foreground-masked lock-in demodulation
        z_ref = md0_smooth.detach()
        md0_pld1, pld_conf1 = pld_fn(enh_ac, z_ref, valid_mask, kx=21, ky=7)
        md0_pld2, pld_conf2 = pld_fn(enh_ac, z_ref, valid_mask, kx=11, ky=5)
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

        with torch.no_grad():
            md0_c = md0.detach()
            md0_base, _, _ = self.demodulate_to_baseband(md0_c, valid_mask, fx0, fy0)
            md0_slope_xy = slope_fn(md0_c, valid_mask, fx0, fy0)

            dc_r = torch.fft.ifftshift(raw_dc_mask, dim=(-2, -1))[..., : width // 2 + 1]
            dc_raw_real = torch.fft.irfft2(
                torch.fft.rfft2((raw_ac * valid_mask).float(), norm="ortho") * dc_r,
                s=(height, width),
                norm="ortho",
            )
            rest_spec = torch.cat((raw_spectrum * raw_rest_mask, enhanced_spectrum * enh_rest_mask), dim=1)
            rest_both = torch.fft.ifft2(torch.fft.ifftshift(rest_spec, dim=(-2, -1)), norm="ortho")
            rest_raw, rest_enhanced = rest_both[:, 0:1], rest_both[:, 1:2]
            dphi0_cue = (dphi0.detach() / math.pi) * valid_mask

            context_parts = [
                dc_raw_real,
                local_mean,
                local_std,
                local_support,
                md0_c,
                md0_base,
                md0_slope_xy,
                md0_fft.detach(),
                md0_pld1.detach(),
                pld_conf1.detach(),
                smooth_diff.detach(),
                baseband_coherence.detach(),
                consensus_confidence.detach(),
                dphi0_cue,
                self._rest_context(rest_raw),
                self._rest_context(rest_enhanced),
            ]
            frequency_context = torch.cat(context_parts, dim=1) * valid_mask

        return md0, md0_fft, frequency_context


class FourierUnit(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(2 * channels, 2 * channels, 1, bias=False)
        self.norm = nn.GroupNorm(_group_count(2 * channels), 2 * channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        spectrum = torch.fft.rfft2(x.float().contiguous(), norm="ortho")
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
    """Pure SO(2) S^1 phase-rotation head anchored to ``md0`` (zero tanh saturation brick walls)."""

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
        self.out_sin = nn.Conv2d(channels, 1, 3, 1, 1)
        self.out_cos = nn.Conv2d(channels, 1, 3, 1, 1)
        nn.init.zeros_(self.out_sin.weight)
        nn.init.zeros_(self.out_sin.bias)
        nn.init.zeros_(self.out_cos.weight)
        nn.init.zeros_(self.out_cos.bias)

    def forward(self, x: torch.Tensor, md0: torch.Tensor) -> torch.Tensor:
        feat = self.depthwise(self.refine(x))
        u = 0.20 * self.out_sin(feat).float()
        v = 1.0 + 0.20 * self.out_cos(feat).float()
        inv_n = torch.rsqrt(u * u + v * v + 1e-4)
        sin_d, cos_d = u * inv_n, v * inv_n
        m0, d0 = md0[:, 0:1], md0[:, 1:2]
        m = m0 * cos_d + d0 * sin_d
        d = d0 * cos_d - m0 * sin_d
        return F.normalize(torch.cat((m, d), dim=1), dim=1, eps=1e-6)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.low_pass = AntiAliasedDownsample(in_channels)
        self.project = conv_norm_act(in_channels, out_channels)
        self.refine = ResBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refine(self.project(self.low_pass(x)))


def _conj_diff_unit(md_a: torch.Tensor, md_b: torch.Tensor) -> torch.Tensor:
    sa, ca = md_a[:, 0:1], md_a[:, 1:2]
    sb, cb = md_b[:, 0:1], md_b[:, 1:2]
    return F.normalize(torch.cat((sa * cb - ca * sb, ca * cb + sa * sb), dim=1), dim=1, eps=1e-6)


class PhaseUNet(nn.Module):
    """Joint multi-frequency 1/16 anti-aliased FFC U-Net with per-frequency SO(2) anchored heads."""

    def __init__(self, input_channels: int, base_channels: int = 64, dropout: float = 0.05, num_freqs: int = 3):
        super().__init__()
        self.num_freqs = int(num_freqs)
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
        self.output_heads = nn.ModuleList([AnchoredPhaseHead(c0) for _ in range(self.num_freqs)])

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

    def _run_enc0(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc0(self.input_projection(x))

    def forward(self, x: torch.Tensor, md0_multi: torch.Tensor) -> torch.Tensor:
        skip0 = self._run_enc0(x)
        skip1 = self.enc1(skip0)
        skip2 = self.enc2(skip1)
        skip3 = self.enc3(skip2)
        encoded = self.deep_drop(self.enc4(skip3))

        y = self.deep_drop(self.bottleneck(encoded))
        y = self.deep_drop(self._decode(y, skip3, self.attn3, self.dec3))
        y = self._decode(y, skip2, self.attn2, self.dec2)
        y = self._decode(y, skip1, self.attn1, self.dec1)
        y = self._decode(y, skip0, self.attn0, self.dec0)

        ckpt_heads = self.training and torch.is_grad_enabled()
        mds = []
        for idx, head in enumerate(self.output_heads):
            if ckpt_heads:
                m_i = checkpoint(head, y, md0_multi[:, idx], use_reentrant=False)
            else:
                m_i = head(y, md0_multi[:, idx])
            mds.append(m_i)
        return torch.stack(mds, dim=1)


class FourierPhaseNet(nn.Module):
    """Joint Tri-Frequency (70/64/59) Physics-Tethered Phase Network."""

    # Symmetric 23x23 BNFTP window (>=1.0 full period for 70/64/59: 19.0/21.0/22.9 px, tighter edges) + floor=0.004
    BNFTP_WINDOW: int = 23
    BNFTP_STD_FLOOR: float = 0.004
    FREQUENCY_CONTEXT_CHANNELS: int = 28

    def __init__(
        self,
        enhancer_channels: int = 64,
        extractor_channels: int = 64,
        base_channels: int = 64,
        mask_grid_size: int = 32,
        carrier_centers_normalized: Any = None,
        unet_dropout: float = 0.05,
        boundary_fill_iters: int = 2,
    ):
        super().__init__()
        self.num_freqs = len(SUPPORTED_FRINGE_FREQUENCIES)
        self.extractor_channels = int(extractor_channels)
        self.config = {
            "enhancer_channels": int(enhancer_channels),
            "extractor_channels": int(extractor_channels),
            "base_channels": int(base_channels),
            "mask_grid_size": int(mask_grid_size),
            "carrier_centers_normalized": carrier_centers_normalized,
            "unet_dropout": float(unet_dropout),
            "boundary_fill_iters": int(boundary_fill_iters),
        }
        self.input_features = InputFeatureBuilder()
        enh_in_ch = self.num_freqs * InputFeatureBuilder.output_channels + 19
        self.fringe_enhancer = FringeEnhancer(
            in_channels=enh_in_ch,
            channels=enhancer_channels,
            num_freqs=self.num_freqs,
            extractor_channels=extractor_channels,
        )
        self.phase_extractor = FourierPhaseExtractor(
            context_channels=extractor_channels,
            mask_grid_size=mask_grid_size,
            carrier_centers_normalized=carrier_centers_normalized,
            boundary_fill_iters=boundary_fill_iters,
        )
        predictor_channels = (
            enhancer_channels
            + self.num_freqs * self.FREQUENCY_CONTEXT_CHANNELS
            + self.num_freqs * InputFeatureBuilder.output_channels
            + 18
        )
        self.phase_unet = PhaseUNet(predictor_channels, base_channels, dropout=unet_dropout, num_freqs=self.num_freqs)
        self.register_buffer("_freq_ids_row", torch.tensor(SUPPORTED_FRINGE_FREQUENCIES, dtype=torch.long), persistent=False)
        self._unet_channels_last: bool = False
        self._compiled_unet_box: List[Any] = []
        self._compiled_fe_box: List[Any] = []

    def enable_optimizations(
        self,
        channels_last: bool = True,
        compile_model: bool = False,
    ) -> None:
        """Enable lossless runtime optimizations without altering state_dict keys or math."""
        mem_fmt = torch.channels_last if channels_last else torch.contiguous_format
        self.fringe_enhancer.to(memory_format=mem_fmt)
        self.fringe_enhancer._channels_last = bool(channels_last)
        self.phase_extractor.fusion_stem.to(memory_format=mem_fmt)
        self.phase_extractor.fusion_blocks.to(memory_format=mem_fmt)
        self.phase_extractor.fusion_head.to(memory_format=mem_fmt)
        self.phase_extractor.phase_refiner.to(memory_format=mem_fmt)
        self.phase_extractor._channels_last = bool(channels_last)
        self.phase_extractor.phase_refiner._channels_last = bool(channels_last)
        self.phase_unet.to(memory_format=mem_fmt)
        self._unet_channels_last = bool(channels_last)

        if compile_model:
            self._compiled_fe_box = [torch.compile(self.fringe_enhancer)]
            self._compiled_unet_box = [torch.compile(self.phase_unet)]
            self.phase_extractor._compiled_ops = {
                "run_fusion": torch.compile(self.phase_extractor._run_fusion),
                "demod_smooth": torch.compile(self.phase_extractor._demod_smooth),
                "slope_xy": torch.compile(self.phase_extractor.local_phase_slope_xy),
                "pld": torch.compile(self.phase_extractor._phase_locked_demod),
            }
            self.phase_extractor.phase_refiner._compiled_dphi_box = [
                torch.compile(self.phase_extractor.phase_refiner._predict_rot)
            ]
        else:
            self._compiled_fe_box = []
            self._compiled_unet_box = []
            self.phase_extractor._compiled_ops = {}
            self.phase_extractor.phase_refiner._compiled_dphi_box = []

    def forward_frontend(
        self,
        image: torch.Tensor,
        valid_mask: torch.Tensor,
        fy_sign: float | torch.Tensor | None = None,
    ) -> Tuple[Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"expected joint tri-frequency image (B,3,H,W), got {tuple(image.shape)}")
        if valid_mask.ndim != 4 or valid_mask.shape[1] != 1 or valid_mask.shape[-2:] != image.shape[-2:]:
            raise ValueError(f"expected valid mask shape (B,1,H,W), got {tuple(valid_mask.shape)}")

        b, _, h, w = image.shape
        nf = self.num_freqs
        device = image.device
        valid_mask = valid_mask.to(device=device).gt(0.0).to(dtype=torch.float32)

        if fy_sign is None:
            fy_signs_b = torch.ones((b,), device=device, dtype=torch.float32)
        elif torch.is_tensor(fy_sign):
            fy_signs_b = fy_sign.to(device=device, dtype=torch.float32).view(-1)
            if fy_signs_b.numel() == 1 and b > 1:
                fy_signs_b = fy_signs_b.expand(b)
        else:
            fy_signs_b = torch.full((b,), float(fy_sign), device=device, dtype=torch.float32)

        with torch.no_grad():
            img_clamped = image.float().clamp(0.0, 1.0) * valid_mask
            feat_list, raw_ac_list, raw_norm_list, mean_list, std_list = [], [], [], [], []
            local_support = valid_mask
            for m in range(nf):
                im_m = img_clamped[:, m : m + 1]
                feat_list.append(self.input_features(im_m) * valid_mask)
                rac, rnorm, lmean, lstd, lsup = compute_local_bnftp_stats(
                    im_m, valid_mask, window=self.BNFTP_WINDOW, std_floor=self.BNFTP_STD_FLOOR
                )
                raw_ac_list.append(rac)
                raw_norm_list.append(rnorm)
                mean_list.append(lmean)
                std_list.append(lstd)
                if m == 0:
                    local_support = lsup

            feat_all = torch.cat(feat_list, dim=1)
            raw_ac = torch.cat(raw_ac_list, dim=1)
            raw_norm = torch.cat(raw_norm_list, dim=1)
            local_mean = torch.cat(mean_list, dim=1)
            local_std = torch.cat(std_list, dim=1)

            cross_mean = img_clamped.mean(dim=1, keepdim=True) * valid_mask
            cross_ac = (img_clamped - cross_mean) * valid_mask
            cross_std = cross_ac.square().mean(dim=1, keepdim=True).clamp_min(1e-8).sqrt() * valid_mask
            img_log = (torch.log1p(img_clamped * 64.0) * (1.0 / math.log1p(64.0))) * valid_mask
            edge_sup_9 = (
                F.avg_pool2d(valid_mask, kernel_size=9, stride=1, padding=4, count_include_pad=False) * valid_mask
            )

            enh_inputs = torch.cat(
                (
                    feat_all,
                    raw_norm,
                    local_mean,
                    local_std,
                    cross_ac,
                    cross_mean,
                    cross_std,
                    local_support,
                    edge_sup_9,
                    img_log,
                ),
                dim=1,
            ) * valid_mask

        fe_fn = self._compiled_fe_box[0] if self._compiled_fe_box else self.fringe_enhancer
        enh_ac, enhancement_features, per_freq_ctx = fe_fn(raw_norm, enh_inputs, valid_mask)

        precomputed_masks = self.phase_extractor._build_all_freq_masks(
            h, w, b, fy_signs_b if fy_sign is not None else None, device
        )
        sup_bf = local_support.unsqueeze(1).expand(b, nf, 1, h, w).reshape(b * nf, 1, h, w)
        msk_bf = valid_mask.unsqueeze(1).expand(b, nf, 1, h, w).reshape(b * nf, 1, h, w)
        fid_bf = self._freq_ids_row.unsqueeze(0).expand(b, nf).reshape(b * nf)
        fys_bf = fy_signs_b.unsqueeze(1).expand(b, nf).reshape(b * nf)

        m0_bf, m0_fft_bf, fc_bf = self.phase_extractor(
            raw_ac.reshape(b * nf, 1, h, w),
            enh_ac.reshape(b * nf, 1, h, w),
            local_mean.reshape(b * nf, 1, h, w),
            local_std.reshape(b * nf, 1, h, w),
            sup_bf,
            per_freq_ctx,
            msk_bf,
            freq_ids=fid_bf,
            fy_signs=fys_bf,
            precomputed_masks=precomputed_masks,
        )

        md0 = m0_bf.view(b, nf, 2, h, w)
        md0_fft = m0_fft_bf.view(b, nf, 2, h, w)
        freq_ctx = fc_bf.view(b, nf * fc_bf.shape[1], h, w)
        bg_md = torch.stack((torch.zeros_like(valid_mask[:, 0]), torch.ones_like(valid_mask[:, 0])), dim=1).unsqueeze(1)
        front_out: Dict[str, torch.Tensor] = {"md0": md0, "md0_fft": md0_fft}

        with torch.no_grad():
            unet_enh_feat = enhancement_features.detach()
            unet_freq_ctx = freq_ctx.detach()
            unet_enh_ac = enh_ac.detach()
            unet_anchor = md0.detach()

            # Raw globally consistent low-frequency heterodyne beats (f12=6, f23=5, f123=1 cycles/projector)
            z12_0 = _conj_diff_unit(unet_anchor[:, 0], unet_anchor[:, 1]) * valid_mask
            z23_0 = _conj_diff_unit(unet_anchor[:, 1], unet_anchor[:, 2]) * valid_mask
            z123_0 = _conj_diff_unit(z12_0, z23_0) * valid_mask

            refinement_features = torch.cat(
                (
                    unet_enh_feat,
                    unet_freq_ctx,
                    feat_all,
                    cross_ac,
                    cross_mean,
                    cross_std,
                    unet_enh_ac,
                    z12_0,
                    z23_0,
                    z123_0,
                    img_log,
                    edge_sup_9,
                ),
                dim=1,
            ) * valid_mask
            if refinement_features.is_cuda and torch.is_autocast_enabled("cuda"):
                refinement_features = refinement_features.to(dtype=torch.get_autocast_dtype("cuda"))

        return front_out, (refinement_features, unet_anchor, valid_mask, bg_md)

    def forward_unet(
        self,
        unet_pack: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        refinement_features, unet_anchor, valid_mask, bg_md = unet_pack
        if self._unet_channels_last:
            refinement_features = refinement_features.to(memory_format=torch.channels_last)
        unet_fn = self._compiled_unet_box[0] if self._compiled_unet_box else self.phase_unet
        refined_md = unet_fn(refinement_features, unet_anchor)
        return torch.where(
            valid_mask.unsqueeze(1).bool().expand_as(refined_md), refined_md, bg_md.expand_as(refined_md)
        )

    def forward(
        self,
        image: torch.Tensor,
        valid_mask: torch.Tensor,
        fy_sign: float | torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        front_out, unet_pack = self.forward_frontend(image, valid_mask, fy_sign=fy_sign)
        front_out["md"] = self.forward_unet(unet_pack)
        return front_out


def wrapped_phase(md: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 2, H, W)`` in ``(M, D)`` order to wrapped phase in ``[0, 2*pi)``."""
    return torch.remainder(torch.atan2(md[..., 0, :, :], md[..., 1, :, :]), 2.0 * math.pi)
