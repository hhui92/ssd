from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, Final, Tuple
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


class JointPhotometricAugment:
    """Scene-consistent photometric augmentation (shared gain/gamma/bias + per-frame sensor noise)."""

    def __init__(self, probability: float = 0.50):
        if not 0.0 <= probability <= 1.0:
            raise ValueError("augmentation probability must be in [0, 1]")
        self.probability = float(probability)

    @staticmethod
    def _uniform(low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(())

    def __call__(self, image_3ch: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) >= self.probability:
            return image_3ch

        mode = int(torch.randint(0, 3, ()).item())
        if mode == 0:
            gain = self._uniform(1.10, 1.85)
            gamma = self._uniform(0.74, 1.00)
            bias = self._uniform(0.00, 0.045)
            noise_sigma = self._uniform(0.001, 0.006)
        elif mode == 1:
            gain = self._uniform(0.42, 0.85)
            gamma = self._uniform(1.00, 1.32)
            bias = self._uniform(-0.010, 0.015)
            noise_sigma = self._uniform(0.002, 0.009)
        else:
            gain = self._uniform(0.80, 1.25)
            gamma = self._uniform(0.86, 1.14)
            bias = self._uniform(-0.015, 0.022)
            noise_sigma = self._uniform(0.001, 0.006)

        transformed = image_3ch.clamp_min(1e-5).pow(gamma) * gain + bias
        signal_noise = noise_sigma * (0.25 + transformed.clamp_min(0.0).sqrt())
        transformed = transformed + signal_noise * torch.randn_like(transformed)
        return transformed.clamp(0.0, 1.0)


class JointGeometricAugment:
    """Synchronized foreground-bbox-aware crop and phase-covariant flips across all 3 frequencies."""

    def __init__(
        self,
        crop_size: int = 768,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
    ):
        if crop_size < 0 or (crop_size > 0 and crop_size % 16 != 0):
            raise ValueError("crop_size must be 0 (disabled) or a positive multiple of 16")
        self.crop_size = int(crop_size)
        self.hflip_prob = float(hflip_prob)
        self.vflip_prob = float(vflip_prob)

    @staticmethod
    def _sample_axis_crop(mask_min: int, mask_max: int, full_size: int, crop_size: int) -> int:
        max_start = full_size - crop_size
        lo = max(0, mask_max - crop_size + 1)
        hi = min(max_start, mask_min)
        if lo <= hi:
            return int(torch.randint(lo, hi + 1, ()).item())
        c_lo = max(0, min(max_start, mask_min))
        c_hi = max(c_lo, min(max_start, mask_max - crop_size + 1))
        return int(torch.randint(c_lo, c_hi + 1, ()).item())

    def __call__(
        self,
        image: torch.Tensor,
        md_gt: torch.Tensor,
        abs_gt: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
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
            md_gt = md_gt[:, :, y0 : y0 + ch, x0 : x0 + cw]
            abs_gt = abs_gt[:, y0 : y0 + ch, x0 : x0 + cw]
            valid_mask = valid_mask[:, y0 : y0 + ch, x0 : x0 + cw]

        fy_sign = 1.0
        if self.vflip_prob > 0.0 and float(torch.rand(()).item()) < self.vflip_prob:
            image = image.flip(-2)
            md_gt = md_gt.flip(-2)
            abs_gt = abs_gt.flip(-2)
            valid_mask = valid_mask.flip(-2)
            fy_sign *= -1.0

        if self.hflip_prob > 0.0 and float(torch.rand(()).item()) < self.hflip_prob:
            image = image.flip(-1)
            md_gt = md_gt.flip(-1)
            abs_gt = abs_gt.flip(-1)
            valid_mask = valid_mask.flip(-1)
            # phi'(x') = -phi(W-1-x') keeps d(phi')/dx' = +2*pi*fx > 0 across all 3 frequencies
            md_gt = torch.stack((-md_gt[:, 0], md_gt[:, 1]), dim=1)
            fy_sign *= -1.0

        return image.contiguous(), md_gt.contiguous(), abs_gt.contiguous(), valid_mask.contiguous(), fy_sign


def wrapped_phase_to_md(wrapped_phase: torch.Tensor) -> torch.Tensor:
    return torch.stack((torch.sin(wrapped_phase), torch.cos(wrapped_phase)), dim=-3)


class LmdbFringeDataset(Dataset[Dict[str, torch.Tensor | str]]):
    """Read all 3 frequencies (70, 64, 59) jointly from each LMDB record."""

    def __init__(
        self,
        split_path: str | Path,
        photometric_augment: bool = False,
        augmentation_probability: float = 0.50,
        geometric_augment: bool = False,
        crop_size: int = 0,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
    ):
        self.split_path = Path(split_path).resolve()
        if not self.split_path.is_dir():
            raise FileNotFoundError(f"LMDB split directory does not exist: {self.split_path}")

        self.frequencies = SUPPORTED_FREQUENCIES
        self.photometric_augment = bool(photometric_augment)
        self.geometric_augment = bool(geometric_augment)
        self.augment = JointPhotometricAugment(augmentation_probability)
        self.geo_augment = JointGeometricAugment(
            crop_size=crop_size if geometric_augment else 0,
            hflip_prob=hflip_prob if geometric_augment else 0.0,
            vflip_prob=vflip_prob if geometric_augment else 0.0,
        )
        self._env: lmdb.Environment | None = None
        self.metadata = self._read_metadata()
        self.record_count = int(self.metadata["count"])
        if self.record_count < 1:
            raise ValueError(f"LMDB split contains no records: {self.split_path}")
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
        env = lmdb.open(
            str(self.split_path),
            subdir=True,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=128,
        )
        try:
            with env.begin(write=False) as transaction:
                payload = transaction.get(b"__meta__")
        finally:
            env.close()
        if payload is None:
            raise ValueError(f"LMDB is missing __meta__: {self.split_path}")
        metadata = json.loads(payload.decode("utf-8"))
        if metadata.get("format") != LMDB_FORMAT:
            raise ValueError(f"unsupported LMDB format {metadata.get('format')!r} in {self.split_path}")
        if tuple(metadata.get("fields", ())) != REQUIRED_FIELDS:
            raise ValueError(f"unexpected LMDB fields in {self.split_path}: {metadata.get('fields')}")
        return metadata

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_env"] = None
        return state

    def __del__(self) -> None:
        if self._env is not None:
            self._env.close()

    def __len__(self) -> int:
        return self.record_count

    @staticmethod
    def _array(record: np.lib.npyio.NpzFile, field: str) -> np.ndarray:
        array = record[field]
        if array.ndim != 2 or array.shape != (1024, 1024):
            raise ValueError(f"expected {field} shape (1024, 1024), got {array.shape}")
        return array

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        if index < 0 or index >= self.record_count:
            raise IndexError(index)

        env = self._open_env()
        key = f"{index:08d}".encode("ascii")
        with env.begin(write=False, buffers=False) as transaction:
            payload = transaction.get(key)
        if payload is None:
            raise KeyError(f"missing LMDB record {key.decode()} in {self.split_path}")

        imgs = []
        wraps = []
        with np.load(io.BytesIO(payload), allow_pickle=False) as record:
            for freq in SUPPORTED_FREQUENCIES:
                img_f, wrap_f = FREQUENCY_FIELDS[freq]
                imgs.append(np.ascontiguousarray(self._array(record, img_f), dtype=np.float32) * (1.0 / 255.0))
                wraps.append(np.ascontiguousarray(self._array(record, wrap_f), dtype=np.float32))
            absolute = np.ascontiguousarray(self._array(record, "abs"), dtype=np.float32)

        image = torch.from_numpy(np.stack(imgs, axis=0))              # (3, H, W)
        wrap_t = torch.from_numpy(np.stack(wraps, axis=0))            # (3, H, W)
        abs_gt = torch.from_numpy(absolute).unsqueeze(0)              # (1, H, W)
        valid_mask = abs_gt.abs().gt(0.0).to(torch.float32)           # (1, H, W)
        md_gt = wrapped_phase_to_md(wrap_t)                           # (3, 2, H, W)

        fy_sign = 1.0
        if self.geometric_augment:
            image, md_gt, abs_gt, valid_mask, fy_sign = self.geo_augment(image, md_gt, abs_gt, valid_mask)

        if self.photometric_augment:
            image = self.augment(image)

        image = image * valid_mask
        bg_md = torch.stack((torch.zeros_like(valid_mask[0]), torch.ones_like(valid_mask[0])), dim=0).unsqueeze(0)
        md_gt = torch.where(valid_mask.unsqueeze(1).bool().expand_as(md_gt), md_gt, bg_md.expand_as(md_gt))

        return {
            "image": image,
            "md_gt": md_gt,
            "abs_gt": abs_gt,
            "valid_mask": valid_mask,
            "fy_sign": torch.tensor(fy_sign, dtype=torch.float32),
            "name": f"{self.split_name}:{index:08d}",
        }
