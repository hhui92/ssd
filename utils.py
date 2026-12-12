from __future__ import annotations

import argparse
import copy
import logging
import os
import random
import sys
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn


class ModelEMA:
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
        s_params = list(self.shadow.parameters())
        m_params = [p.detach() for p in model.parameters()]
        if s_params:
            torch._foreach_lerp_(s_params, m_params, one_minus)
        for s_buf, m_buf in zip(self.shadow.buffers(), model.buffers()):
            if s_buf.shape == m_buf.shape:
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
    """Create console logging plus an append-only file log."""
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
    best_wrap_mae: float | None = None,
) -> None:
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "best_wrap_mae": best_wrap_mae,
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
