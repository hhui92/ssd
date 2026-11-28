"""Evaluation, EMA, visualization, logging, checkpointing and inference utilities."""

from __future__ import annotations

import argparse
import copy
import logging
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


DISPLAY_METRICS = (
    ("phase", "Chord"),
    ("phase0", "Chord0"),
    ("phase0_fft", "ChordFFT"),
    ("grad", "Grad"),
    ("grad0", "Grad0"),
    ("total", "Total"),
    ("pre_share", "PreShare"),
    ("wrap_mae", "WrapMAE"),
    ("sample_wrap_mae", "SampWrapMAE"),
    ("pixel_wrap_mae", "PixWrapMAE"),
    ("hard_wrap_mae", "HardWrapMAE"),
    ("fourier_phase_mae", "InitFFTMAE"),
    ("sample_init_mae", "SampInitMAE"),
    ("pixel_init_mae", "PixInitMAE"),
    ("hard_init_mae", "HardInitMAE"),
    ("fused_fft_mae", "FusedFFTMAE"),
    ("raw_fourier_phase_mae", "RawFFTMAE"),
    ("enhanced_fourier_phase_mae", "EnhFFTMAE"),
    ("fusion_enh_mean", "EnhFuseW"),
    ("refiner_delta_mean", "RefDelta"),
    ("unet_delta_mean", "UNetDelta"),
    ("enhancer_strength", "EnhStr"),
)


class ModelEMA:
    """Warmup-ramped Exponential Moving Average of model parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for param in self.shadow.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        effective_decay = min(self.decay, (1.0 + float(step)) / (20.0 + float(step)))
        one_minus = 1.0 - effective_decay
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.lerp_(m_param.detach(), one_minus)
        for s_buf, m_buf in zip(self.shadow.buffers(), model.buffers()):
            s_buf.copy_(m_buf.detach())


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def move_batch(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def init_logger(output_dir: Path) -> logging.Logger:
    """Create reference-style console logging plus an append-only file log."""
    logger = logging.getLogger("fringe_net.train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "train.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


def peak_allocated_gib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device)) / float(1024**3)


def format_metrics(stats: Dict[str, float]) -> str:
    return " ".join(f"{label}:{stats[name]:.5f}" for name, label in DISPLAY_METRICS if name in stats)


@torch.no_grad()
def wrapped_phase_mae(pred_md: torch.Tensor, target_md: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return the batch-masked circular MAE in radians (legacy-compatible metric)."""
    if pred_md.shape != target_md.shape or pred_md.ndim != 4 or pred_md.shape[1] != 2:
        raise ValueError(f"expected matching (B,2,H,W) M/D tensors, got {tuple(pred_md.shape)} and {tuple(target_md.shape)}")
    if mask.ndim != 4 or mask.shape[1] != 1 or mask.shape[0] != pred_md.shape[0]:
        raise ValueError(f"expected mask shape (B,1,H,W), got {tuple(mask.shape)}")

    pred_phase = torch.atan2(pred_md[:, 0:1].float(), pred_md[:, 1:2].float())
    target_phase = torch.atan2(target_md[:, 0:1].float(), target_md[:, 1:2].float())
    delta = pred_phase - target_phase
    error = torch.atan2(torch.sin(delta), torch.cos(delta)).abs()
    finite = torch.isfinite(error)
    valid = (mask > 0.0) & finite
    weight = valid.to(dtype=error.dtype)
    safe_error = torch.where(finite, error, torch.zeros_like(error))
    return (safe_error * weight).sum() / weight.sum().clamp_min(1.0)


@torch.no_grad()
def sample_and_pixel_phase_errors(
    pred_md: torch.Tensor,
    target_md: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, float, float]:
    """Compute per-sample circular MAEs ``(B,)`` plus exact pixel error sum & valid pixel count."""
    pred_phase = torch.atan2(pred_md[:, 0:1].float(), pred_md[:, 1:2].float())
    target_phase = torch.atan2(target_md[:, 0:1].float(), target_md[:, 1:2].float())
    delta = pred_phase - target_phase
    error = torch.atan2(torch.sin(delta), torch.cos(delta)).abs()
    finite = torch.isfinite(error)
    valid = (mask > 0.0) & finite
    weight = valid.to(dtype=error.dtype)
    safe_error = torch.where(finite, error, torch.zeros_like(error))
    sample_err = (safe_error * weight).flatten(1).sum(dim=1)
    sample_px = weight.flatten(1).sum(dim=1)
    sample_mae = sample_err / sample_px.clamp_min(1.0)
    return sample_mae, float(sample_err.sum().item()), float(sample_px.sum().item())


def _phase_from_md(md: torch.Tensor) -> torch.Tensor:
    return torch.remainder(torch.atan2(md[:, 0:1].float(), md[:, 1:2].float()), 2.0 * math.pi)


def _circular_phase_error(pred_phase: torch.Tensor, target_phase: torch.Tensor) -> torch.Tensor:
    delta = pred_phase - target_phase
    return torch.atan2(torch.sin(delta), torch.cos(delta)).abs()


def _gray01_to_bgr(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    u8 = np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def _phase_to_bgr(phase: np.ndarray, mask: np.ndarray) -> np.ndarray:
    phase = np.asarray(phase, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    phase = np.mod(np.nan_to_num(phase, nan=0.0), 2.0 * math.pi)
    hsv = np.zeros((*phase.shape, 3), dtype=np.uint8)
    hsv[..., 0] = np.round(phase / (2.0 * math.pi) * 179.0).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.where(mask, 255, 0).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _phase_error_to_bgr(error: np.ndarray, mask: np.ndarray, log_gain: float = 80.0) -> np.ndarray:
    error = np.asarray(error, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    error = np.clip(np.nan_to_num(error, nan=0.0, posinf=math.pi, neginf=0.0), 0.0, math.pi)
    normalized = error / math.pi
    normalized = np.log1p(float(log_gain) * normalized) / math.log1p(float(log_gain))
    u8 = np.round(normalized * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    color[~mask] = 0
    return color


def _overlay_error_on_gray(
    image: np.ndarray,
    error: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.65,
    log_gain: float = 80.0,
) -> np.ndarray:
    base = _gray01_to_bgr(image).astype(np.float32)
    error = np.asarray(error, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    normalized = np.clip(np.nan_to_num(error, nan=0.0), 0.0, math.pi) / math.pi
    normalized = np.log1p(float(log_gain) * normalized) / math.log1p(float(log_gain))
    heat = cv2.applyColorMap(np.round(normalized * 255.0).astype(np.uint8), cv2.COLORMAP_JET).astype(np.float32)
    strength = (float(alpha) * normalized * mask.astype(np.float32))[..., None]
    out = base * (1.0 - strength) + heat * strength
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _panel_title(panel: np.ndarray, title: str) -> np.ndarray:
    panel = panel.copy()
    height, width = panel.shape[:2]
    font_scale = max(0.45, min(1.0, width / 900.0))
    thickness = max(1, int(round(font_scale * 2.0)))
    (text_w, text_h), baseline = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad = max(5, int(round(6 * font_scale)))
    y2 = min(height, text_h + baseline + 2 * pad)
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (min(width - 1, text_w + 2 * pad), y2), (0, 0, 0), -1)
    panel = cv2.addWeighted(overlay, 0.62, panel, 0.38, 0.0)
    cv2.putText(panel, title, (pad, text_h + pad), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return panel


def _centered_spectrum(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    return np.fft.fftshift(np.fft.fft2(image))


def _spectrum_to_bgr(spectrum: np.ndarray, upper: float | None = None) -> np.ndarray:
    log_magnitude = np.log1p(np.abs(spectrum)).astype(np.float32)
    if upper is None:
        finite = log_magnitude[np.isfinite(log_magnitude)]
        upper = float(np.percentile(finite, 99.8)) if finite.size else 1.0
    normalized = np.clip(log_magnitude / max(float(upper), 1e-8), 0.0, 1.0)
    u8 = np.round(normalized * 255.0).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)


def _save_frequency_band_visualization(
    raw_image: np.ndarray,
    dc_mask: np.ndarray,
    positive_masks: Dict[str, np.ndarray],
    path: Path,
) -> None:
    raw_spectrum = _centered_spectrum(raw_image)
    height, width = raw_spectrum.shape
    right_half = np.zeros((height, width), dtype=np.float32)
    right_half[:, width // 2 + 1 :] = 1.0
    after_dc = raw_spectrum * (1.0 - dc_mask)
    reference_log_magnitude = np.log1p(np.abs(after_dc)).astype(np.float32)
    reference_finite = reference_log_magnitude[np.isfinite(reference_log_magnitude)]
    shared_upper = float(np.percentile(reference_finite, 99.8)) if reference_finite.size else 1.0
    panels = [
        _panel_title(
            _spectrum_to_bgr(after_dc, upper=shared_upper),
            "After soft 0-order filter | full spectrum | common log scale",
        )
    ]
    for label in ("narrow", "medium", "wide"):
        after_positive = raw_spectrum * positive_masks[label] * right_half
        panels.append(
            _panel_title(
                _spectrum_to_bgr(after_positive, upper=shared_upper),
                f"After 0-order x +1 | right half | {label} | common log scale",
            )
        )
    canvas = np.concatenate(panels, axis=1)
    ok = cv2.imwrite(str(path), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"failed to save frequency-band visualization: {path}")


def _masked_mean_np(values: np.ndarray, mask: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(values)
    if not np.any(mask):
        return float("nan")
    return float(values[mask].mean())


@torch.no_grad()
def save_validation_visualizations(
    batch: Dict[str, object],
    output: Dict[str, torch.Tensor],
    out_dir: Path,
    index_base: int = 0,
    max_samples: Optional[int] = None,
) -> int:
    """Save phase diagnostics and +/-1 filter-band spectra."""
    out_dir.mkdir(parents=True, exist_ok=True)
    image = batch["image"]
    target_md = batch["md_gt"]
    valid_mask = batch["valid_mask"]
    if not (torch.is_tensor(image) and torch.is_tensor(target_md) and torch.is_tensor(valid_mask)):
        raise TypeError("validation batch must contain tensor image/md_gt/valid_mask")

    pred_md = output["md"]
    md0 = output["md0"]
    md0_raw = output["md0_raw"]
    md0_enhanced = output["md0_enhanced"]
    enhanced_image = output["enhanced_image"]
    target_phase = _phase_from_md(target_md)
    pred_phase = _phase_from_md(pred_md)
    md0_phase = _phase_from_md(md0)
    md0_raw_phase = _phase_from_md(md0_raw)
    md0_enhanced_phase = _phase_from_md(md0_enhanced)
    pred_error = _circular_phase_error(pred_phase, target_phase)
    md0_error = _circular_phase_error(md0_phase, target_phase)
    md0_raw_error = _circular_phase_error(md0_raw_phase, target_phase)
    md0_enhanced_error = _circular_phase_error(md0_enhanced_phase, target_phase)

    dc_key = "mask_dc"
    if dc_key not in output:
        raise KeyError(f"validation output is missing {dc_key}; call model with return_masks=True")
    dc_mask = output[dc_key][0, 0].detach().cpu().numpy().astype(np.float32)
    positive_masks: Dict[str, np.ndarray] = {}
    for label in ("narrow", "medium", "wide"):
        positive_key = f"mask_p1_{label}"
        if positive_key not in output:
            raise KeyError(f"validation output is missing {positive_key}; call model with return_masks=True")
        positive_masks[label] = output[positive_key][0, 0].detach().cpu().numpy().astype(np.float32)

    batch_size = int(image.shape[0])
    limit = batch_size if max_samples is None else min(batch_size, max(0, int(max_samples)))
    saved = 0
    for sample_index in range(limit):
        raw_np = image[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        enhanced_np = enhanced_image[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        mask_np = valid_mask[sample_index, 0].detach().cpu().numpy() > 0.5
        gt_np = target_phase[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        pred_np = pred_phase[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        md0_np = md0_phase[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        md0_raw_np = md0_raw_phase[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        md0_enhanced_np = md0_enhanced_phase[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        err_np = pred_error[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        md0_err_np = md0_error[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        md0_raw_err_np = md0_raw_error[sample_index, 0].detach().cpu().numpy().astype(np.float32)
        md0_enhanced_err_np = md0_enhanced_error[sample_index, 0].detach().cpu().numpy().astype(np.float32)

        final_mae_rad = _masked_mean_np(err_np, mask_np)
        md0_mae_rad = _masked_mean_np(md0_err_np, mask_np)
        md0_raw_mae_rad = _masked_mean_np(md0_raw_err_np, mask_np)
        md0_enhanced_mae_rad = _masked_mean_np(md0_enhanced_err_np, mask_np)

        panels = [
            _panel_title(_gray01_to_bgr(raw_np), "Input fringe"),
            _panel_title(_gray01_to_bgr(enhanced_np), "Enhanced AC fringe (vis)"),
            _panel_title(_phase_to_bgr(gt_np, mask_np), "GT wrapped phase"),
            _panel_title(_phase_to_bgr(pred_np, mask_np), f"Final wrapped | MAE {final_mae_rad:.5f} rad"),
            _panel_title(_phase_error_to_bgr(err_np, mask_np), "Final circular error [0, pi]"),
            _panel_title(_phase_to_bgr(md0_raw_np, mask_np), f"Raw AC FFT phase | MAE {md0_raw_mae_rad:.5f} rad"),
            _panel_title(_phase_to_bgr(md0_enhanced_np, mask_np), f"Enh AC FFT phase | MAE {md0_enhanced_mae_rad:.5f} rad"),
            _panel_title(_phase_to_bgr(md0_np, mask_np), f"Pre-UNet md0 | MAE {md0_mae_rad:.5f} rad"),
            _panel_title(_phase_error_to_bgr(md0_raw_err_np, mask_np), "Raw AC FFT error [0, pi]"),
            _panel_title(_phase_error_to_bgr(md0_enhanced_err_np, mask_np), "Enh AC FFT error [0, pi]"),
            _panel_title(_phase_error_to_bgr(md0_err_np, mask_np), "Pre-UNet md0 error [0, pi]"),
            _panel_title(_overlay_error_on_gray(raw_np, err_np, mask_np), "Final error overlay"),
        ]

        row_top = np.concatenate(panels[:4], axis=1)
        row_middle = np.concatenate(panels[4:8], axis=1)
        row_bottom = np.concatenate(panels[8:], axis=1)
        canvas = np.concatenate((row_top, row_middle, row_bottom), axis=0)
        save_index = index_base + sample_index
        path = out_dir / f"{save_index:06d}.png"
        ok = cv2.imwrite(str(path), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise OSError(f"failed to save validation visualization: {path}")
        _save_frequency_band_visualization(
            raw_np,
            dc_mask,
            positive_masks,
            out_dir / f"{save_index:06d}_frequency_bands.png",
        )
        saved += 1

    return saved


def save_checkpoint(
    path: Path,
    eval_model: torch.nn.Module,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    global_step: int,
    best_metric: float,
    args: argparse.Namespace,
    best_initializer: float | None = None,
) -> None:
    """Save ``eval_model`` (EMA if enabled) under ``model`` for direct inference/diagnostics,
    plus ``raw_model`` for exact optimizer resumption.
    """
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "best_initializer": best_initializer,
        "model": eval_model.state_dict(),
        "raw_model": raw_model.state_dict(),
        "model_config": raw_model.config,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "args": vars(args),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_grayscale_image(path: str | Path) -> torch.Tensor:
    path = Path(path).resolve()
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        rgb = array[..., :3].astype(np.float32)
        array = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    original_dtype = array.dtype
    array = array.astype(np.float32)
    if np.issubdtype(original_dtype, np.integer):
        scale = float(np.iinfo(original_dtype).max)
    else:
        scale = 1.0 if float(np.nanmax(array)) <= 1.0 else 255.0
    array = np.nan_to_num(array / scale, nan=0.0, posinf=1.0, neginf=0.0)
    return torch.from_numpy(array).unsqueeze(0).clamp_(0.0, 1.0)


def zero_background_valid_mask(image: torch.Tensor) -> torch.Tensor:
    if image.ndim != 3 or image.shape[0] != 1:
        raise ValueError(f"expected image shape (1,H,W), got {tuple(image.shape)}")
    zero = image[0].eq(0.0).cpu().numpy().astype(np.uint8)
    _count, labels = cv2.connectedComponents(zero, connectivity=4)
    border_labels = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    background = (zero > 0) & np.isin(labels, border_labels)
    return torch.from_numpy((~background).astype(np.float32)).unsqueeze(0)


def infer_single_image(
    checkpoint_path: str | Path,
    image_path: str | Path,
    output_dir: str | Path = "prediction",
    device_name: str = "auto",
    fringe_frequency: Optional[int] = None,
) -> Path:
    from model import FourierPhaseNet, wrapped_phase

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = FourierPhaseNet(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    loaded_image = load_grayscale_image(image_path)
    valid_mask = zero_background_valid_mask(loaded_image).unsqueeze(0).to(device)
    image = loaded_image.unsqueeze(0).to(device)

    with torch.inference_mode():
        output = model(image, valid_mask, fringe_frequency=fringe_frequency)
        md = output["md"]
        phase = wrapped_phase(md)
        phase0 = wrapped_phase(output["md0"])
        phase0_raw = wrapped_phase(output["md0_raw"])
        phase0_enhanced = wrapped_phase(output["md0_enhanced"])

    md_np = md[0].float().cpu().numpy()
    phase_np = phase[0].float().cpu().numpy()
    phase0_np = phase0[0].float().cpu().numpy()
    phase0_raw_np = phase0_raw[0].float().cpu().numpy()
    phase0_enhanced_np = phase0_enhanced[0].float().cpu().numpy()
    enhanced_np = output["enhanced_image"][0, 0].float().cpu().numpy()

    result_dir = Path(output_dir).resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / "phase_result.npz"
    np.savez_compressed(
        result_path,
        M=md_np[0],
        D=md_np[1],
        wrapped_phase=phase_np,
        fourier_phase=phase0_np,
        raw_fourier_phase=phase0_raw_np,
        enhanced_fourier_phase=phase0_enhanced_np,
        enhanced_fringe=enhanced_np,
        valid_mask=valid_mask[0, 0].cpu().numpy().astype(np.uint8),
    )
    phase_u16 = np.round(phase_np / (2.0 * np.pi) * 65535.0).astype(np.uint16)
    phase0_u16 = np.round(phase0_np / (2.0 * np.pi) * 65535.0).astype(np.uint16)
    phase0_raw_u16 = np.round(phase0_raw_np / (2.0 * np.pi) * 65535.0).astype(np.uint16)
    phase0_enhanced_u16 = np.round(phase0_enhanced_np / (2.0 * np.pi) * 65535.0).astype(np.uint16)
    enhanced_u16 = np.round(np.clip(enhanced_np, 0.0, 1.0) * 65535.0).astype(np.uint16)
    Image.fromarray(phase_u16).save(result_dir / "wrapped_phase_u16.png")
    Image.fromarray(phase0_u16).save(result_dir / "fourier_phase_u16.png")
    Image.fromarray(phase0_raw_u16).save(result_dir / "raw_fourier_phase_u16.png")
    Image.fromarray(phase0_enhanced_u16).save(result_dir / "enhanced_fourier_phase_u16.png")
    Image.fromarray(enhanced_u16).save(result_dir / "enhanced_fringe_u16.png")
    return result_path
