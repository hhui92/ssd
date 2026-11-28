"""LMDB dataset for tri-frequency (70/64/59) HDR fringe phase recovery.

Supports:
1. Joint multi-frequency training across ``(70, 64, 59)`` stored in every LMDB
   record (3x training pairs with zero extra capture/render cost), while keeping
   single-frequency validation (e.g. ``f=70``) 100% apple-to-apple comparable.
2. Foreground-bbox-aware random ``768x768`` crop (guarantees small/thin parts
   with ``valid_ratio=0.02..0.05`` are never cropped out while providing spatial
   shift diversity and cutting VRAM by 44% so ``batch_size=4`` fits easily).
3. Phase-consistent horizontal flip (``M -> -M`` to preserve ``+fx`` carrier)
   and vertical flip, returning exact ``fy_sign`` for 2D carrier alignment.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, Final, Sequence, Tuple

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset


SUPPORTED_FREQUENCIES: Final[tuple[int, int, int]] = (70, 64, 59)
FREQUENCY_FIELDS: Final[dict[int, tuple[str, str]]] = {
    70: ("img1", "wrap1"),
    64: ("img2", "wrap2"),
    59: ("img3", "wrap3"),
}
REQUIRED_FIELDS: Final[tuple[str, ...]] = ("img1", "img2", "img3", "wrap1", "wrap2", "wrap3", "abs")
LMDB_FORMAT: Final[str] = "structured_light_lmdb_v1"


class FringePhotometricAugment:
    """Phase-preserving photometric augmentation for reflective fringes."""

    def __init__(self, probability: float = 0.50):
        if not 0.0 <= probability <= 1.0:
            raise ValueError("augmentation probability must be in [0, 1]")
        self.probability = float(probability)

    @staticmethod
    def _uniform(low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(())

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) >= self.probability:
            return image

        mode = int(torch.randint(0, 3, ()).item())
        if mode == 0:  # bright/specular response with natural clipping
            gain = self._uniform(1.10, 1.90)
            gamma = self._uniform(0.72, 1.00)
            bias = self._uniform(0.00, 0.05)
            noise_sigma = self._uniform(0.001, 0.006)
        elif mode == 1:  # dark/low-SNR response
            gain = self._uniform(0.40, 0.85)
            gamma = self._uniform(1.00, 1.35)
            bias = self._uniform(-0.010, 0.015)
            noise_sigma = self._uniform(0.002, 0.010)
        else:  # mild exposure/camera-response variation
            gain = self._uniform(0.80, 1.25)
            gamma = self._uniform(0.85, 1.15)
            bias = self._uniform(-0.015, 0.025)
            noise_sigma = self._uniform(0.001, 0.006)

        transformed = image.clamp_min(1e-5).pow(gamma) * gain + bias
        signal_noise = noise_sigma * (0.25 + transformed.clamp_min(0.0).sqrt())
        transformed = transformed + signal_noise * torch.randn_like(transformed)
        return transformed.clamp(0.0, 1.0)


class FringeGeometricAugment:
    """Foreground-bbox-aware crop and phase-consistent horizontal/vertical flips."""

    def __init__(
        self,
        crop_size: int = 768,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
    ):
        if crop_size < 0 or (crop_size > 0 and crop_size % 16 != 0):
            raise ValueError("crop_size must be 0 (disabled) or a positive multiple of 16")
        if not (0.0 <= hflip_prob <= 1.0 and 0.0 <= vflip_prob <= 1.0):
            raise ValueError("flip probabilities must be in [0, 1]")
        self.crop_size = int(crop_size)
        self.hflip_prob = float(hflip_prob)
        self.vflip_prob = float(vflip_prob)

    @staticmethod
    def _sample_axis_crop(mask_min: int, mask_max: int, full_size: int, crop_size: int) -> int:
        max_start = full_size - crop_size
        lo = max(0, mask_max - crop_size + 1)
        hi = min(max_start, mask_min)
        if lo <= hi:
            # Object fits completely inside crop_size: keep 100% of object with random shift
            return int(torch.randint(lo, hi + 1, ()).item())
        # Object exceeds crop_size: sample a random window inside the object span
        c_lo = max(0, min(max_start, mask_min))
        c_hi = max(c_lo, min(max_start, mask_max - crop_size + 1))
        return int(torch.randint(c_lo, c_hi + 1, ()).item())

    def __call__(
        self,
        image: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        height, width = image.shape[-2:]
        if self.crop_size > 0 and (self.crop_size < height or self.crop_size < width):
            ch = min(self.crop_size, height)
            cw = min(self.crop_size, width)
            mask_2d = valid_mask[0] > 0.5
            rows = torch.any(mask_2d, dim=1)
            cols = torch.any(mask_2d, dim=0)
            if bool(rows.any()) and bool(cols.any()):
                y_idx = torch.where(rows)[0]
                x_idx = torch.where(cols)[0]
                y0 = self._sample_axis_crop(int(y_idx[0].item()), int(y_idx[-1].item()), height, ch)
                x0 = self._sample_axis_crop(int(x_idx[0].item()), int(x_idx[-1].item()), width, cw)
            else:
                y0 = int(torch.randint(0, height - ch + 1, ()).item())
                x0 = int(torch.randint(0, width - cw + 1, ()).item())
            image = image[:, y0 : y0 + ch, x0 : x0 + cw]
            target = target[:, y0 : y0 + ch, x0 : x0 + cw]
            valid_mask = valid_mask[:, y0 : y0 + ch, x0 : x0 + cw]

        fy_sign = 1.0
        if self.vflip_prob > 0.0 and float(torch.rand(()).item()) < self.vflip_prob:
            image = image.flip(-2)
            target = target.flip(-2)
            valid_mask = valid_mask.flip(-2)
            fy_sign *= -1.0

        if self.hflip_prob > 0.0 and float(torch.rand(()).item()) < self.hflip_prob:
            image = image.flip(-1)
            target = target.flip(-1)
            valid_mask = valid_mask.flip(-1)
            # phi'(x') = -phi(W-1-x') keeps d(phi')/dx' = +2*pi*fx > 0
            target = torch.cat((-target[0:1], target[1:2]), dim=0)
            fy_sign *= -1.0

        return image.contiguous(), target.contiguous(), valid_mask.contiguous(), fy_sign


def wrapped_phase_to_md(wrapped_phase: torch.Tensor) -> torch.Tensor:
    """Convert wrapped phase to ``(M,D)=(sin(phi),cos(phi))`` targets."""
    if wrapped_phase.ndim < 2:
        raise ValueError(f"wrapped_phase must have at least two spatial dimensions, got {tuple(wrapped_phase.shape)}")
    return torch.stack((torch.sin(wrapped_phase), torch.cos(wrapped_phase)), dim=-3)


class LmdbFringeDataset(Dataset[Dict[str, torch.Tensor | str]]):
    """Read single or multiple fringe frequencies from a validated LMDB split."""

    def __init__(
        self,
        split_path: str | Path,
        fringe_frequency: int = 70,
        photometric_augment: bool = False,
        augmentation_probability: float = 0.50,
        frequencies: Sequence[int] | None = None,
        geometric_augment: bool = False,
        crop_size: int = 0,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
    ):
        self.split_path = Path(split_path).resolve()
        if frequencies is None:
            freq_tuple = (int(fringe_frequency),)
        else:
            freq_tuple = tuple(int(f) for f in frequencies)
        if not freq_tuple or any(f not in FREQUENCY_FIELDS for f in freq_tuple):
            raise ValueError(f"frequencies must be chosen from {SUPPORTED_FREQUENCIES}, got {freq_tuple}")
        if not self.split_path.is_dir():
            raise FileNotFoundError(f"LMDB split directory does not exist: {self.split_path}")

        self.frequencies: tuple[int, ...] = freq_tuple
        self.fringe_frequency = int(freq_tuple[0])
        self.photometric_augment = bool(photometric_augment)
        self.geometric_augment = bool(geometric_augment)
        self.augment = FringePhotometricAugment(augmentation_probability)
        self.geo_augment = FringeGeometricAugment(
            crop_size=crop_size if geometric_augment else 0,
            hflip_prob=hflip_prob if geometric_augment else 0.0,
            vflip_prob=vflip_prob if geometric_augment else 0.0,
        )
        self._env: lmdb.Environment | None = None
        self.metadata = self._read_metadata()
        self.record_count = int(self.metadata["count"])
        if self.record_count < 1:
            raise ValueError(f"LMDB split contains no records: {self.split_path}")
        self.count = self.record_count * len(self.frequencies)
        self.split_name = str(self.metadata["split"])

    def _open_env(self) -> lmdb.Environment:
        if self._env is None:
            self._env = lmdb.open(
                str(self.split_path),
                subdir=True,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=128,
            )
        return self._env

    def _read_metadata(self) -> Dict[str, object]:
        env = self._open_env()
        with env.begin(write=False) as transaction:
            payload = transaction.get(b"__meta__")
        if payload is None:
            raise ValueError(f"LMDB is missing __meta__: {self.split_path}")
        metadata = json.loads(payload.decode("utf-8"))
        if metadata.get("format") != LMDB_FORMAT:
            raise ValueError(f"unsupported LMDB format {metadata.get('format')!r} in {self.split_path}")
        if tuple(metadata.get("fields", ())) != REQUIRED_FIELDS:
            raise ValueError(f"unexpected LMDB fields in {self.split_path}: {metadata.get('fields')}")
        if metadata.get("image_dtype") != "uint8":
            raise ValueError(f"expected uint8 images in {self.split_path}")
        if metadata.get("phase_dtype") != "float32":
            raise ValueError(f"expected float32 phases in {self.split_path}")
        if metadata.get("phase_unit") != "radian":
            raise ValueError(f"expected radian wrapped phases in {self.split_path}")
        if metadata.get("record_encoding") != "np.savez_compressed":
            raise ValueError(f"unexpected record encoding in {self.split_path}")
        if not isinstance(metadata.get("count"), int):
            raise ValueError(f"invalid record count in {self.split_path}")
        return metadata

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_env"] = None
        return state

    def __del__(self) -> None:
        if self._env is not None:
            self._env.close()

    def __len__(self) -> int:
        return self.count

    @staticmethod
    def _array(record: np.lib.npyio.NpzFile, field: str) -> np.ndarray:
        array = record[field]
        if array.ndim != 2 or array.shape != (1024, 1024):
            raise ValueError(f"expected {field} shape (1024, 1024), got {array.shape}")
        return array

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        if index < 0 or index >= self.count:
            raise IndexError(index)
        num_freqs = len(self.frequencies)
        record_index = index // num_freqs
        freq = self.frequencies[index % num_freqs]
        image_field, phase_field = FREQUENCY_FIELDS[freq]

        env = self._open_env()
        key = f"{record_index:08d}".encode("ascii")
        with env.begin(write=False, buffers=False) as transaction:
            payload = transaction.get(key)
        if payload is None:
            raise KeyError(f"missing LMDB record {key.decode()} in {self.split_path}")

        with np.load(io.BytesIO(payload), allow_pickle=False) as record:
            image_array = self._array(record, image_field)
            phase_array = self._array(record, phase_field)
            absolute_array = self._array(record, "abs")
            if image_array.dtype != np.uint8:
                raise ValueError(f"expected uint8 {image_field}, got {image_array.dtype}")
            if not np.issubdtype(phase_array.dtype, np.floating):
                raise ValueError(f"expected floating {phase_field}, got {phase_array.dtype}")
            if not np.issubdtype(absolute_array.dtype, np.floating):
                raise ValueError(f"expected floating abs, got {absolute_array.dtype}")
            image = torch.from_numpy(np.ascontiguousarray(image_array, dtype=np.float32) / 255.0).unsqueeze(0)
            phase = np.ascontiguousarray(phase_array, dtype=np.float32)
            absolute = np.ascontiguousarray(absolute_array, dtype=np.float32)

        if not np.isfinite(phase).all() or not np.isfinite(absolute).all():
            raise ValueError(f"non-finite phase values in record {key.decode()}")

        wrapped_phase = torch.from_numpy(phase)
        absolute_phase = torch.from_numpy(absolute)
        valid_mask = absolute_phase.abs().gt(0.0).to(torch.float32).unsqueeze(0)
        target = wrapped_phase_to_md(wrapped_phase)

        fy_sign = 1.0
        if self.geometric_augment:
            image, target, valid_mask, fy_sign = self.geo_augment(image, target, valid_mask)

        if self.photometric_augment:
            image = self.augment(image)

        image = image * valid_mask
        background_target = torch.cat((torch.zeros_like(valid_mask), torch.ones_like(valid_mask)), dim=0)
        target = torch.where(valid_mask.bool().expand_as(target), target, background_target)

        name = (
            f"{self.split_name}:{record_index:08d}"
            if num_freqs == 1
            else f"{self.split_name}:{record_index:08d}:f{freq}"
        )
        return {
            "image": image,
            "md_gt": target,
            "valid_mask": valid_mask,
            "fringe_frequency": torch.tensor(freq, dtype=torch.long),
            "fy_sign": torch.tensor(fy_sign, dtype=torch.float32),
            "name": name,
        }
