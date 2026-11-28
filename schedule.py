"""Learning-rate scheduler factory used by :mod:`train`.

All schedulers advance once after a completed training epoch.  The cosine
option includes a linear warmup stage before cosine decay.
"""

from __future__ import annotations

import math
from typing import Final, Sequence

import torch


SCHEDULER_CHOICES: Final[tuple[str, ...]] = (
    "multistep",
    "cosine",
    "exp",
    "cycle",
)


def _validate_common(epochs: int, min_lr: float) -> None:
    if epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if min_lr < 0.0:
        raise ValueError("--min-lr must be non-negative")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    name: str,
    epochs: int,
    min_lr: float,
    warmup_epochs: int,
    warmup_start_factor: float,
    multistep_milestones: Sequence[int],
    multistep_gamma: float,
    exp_gamma: float,
    cycle_up_epochs: int,
    cycle_down_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build an epoch-based scheduler selected by ``name``."""
    _validate_common(epochs, min_lr)
    if name not in SCHEDULER_CHOICES:
        raise ValueError(f"scheduler must be one of {SCHEDULER_CHOICES}, got {name!r}")

    base_lr = float(optimizer.param_groups[0]["lr"])
    if any(float(group["lr"]) != base_lr for group in optimizer.param_groups):
        raise ValueError("all optimizer parameter groups must use the same initial learning rate")
    if min_lr > base_lr:
        raise ValueError("--min-lr must not exceed --lr")

    if name == "multistep":
        milestones = tuple(int(epoch) for epoch in multistep_milestones)
        if not milestones or any(epoch < 1 for epoch in milestones):
            raise ValueError("--multistep-milestones must contain positive epoch numbers")
        if tuple(sorted(set(milestones))) != milestones:
            raise ValueError("--multistep-milestones must be strictly increasing")
        if not 0.0 < multistep_gamma <= 1.0:
            raise ValueError("--multistep-gamma must be in (0, 1]")
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=multistep_gamma,
        )

    if name == "cosine":
        if warmup_epochs < 1:
            raise ValueError("the cosine scheduler requires --warmup-epochs >= 1")
        if warmup_epochs >= epochs:
            raise ValueError("--warmup-epochs must be smaller than --epochs")
        if not 0.0 < warmup_start_factor <= 1.0:
            raise ValueError("--warmup-start-factor must be in (0, 1]")
        min_factor = min_lr / base_lr

        def cosine_with_warmup(epoch: int) -> float:
            if epoch < warmup_epochs:
                progress = epoch / warmup_epochs
                return warmup_start_factor + (1.0 - warmup_start_factor) * progress
            progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
            progress = min(max(progress, 0.0), 1.0)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_factor + (1.0 - min_factor) * cosine_factor

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_with_warmup)

    if name == "exp":
        if not 0.0 < exp_gamma <= 1.0:
            raise ValueError("--exp-gamma must be in (0, 1]")
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=exp_gamma)

    if cycle_up_epochs < 1 or cycle_down_epochs < 1:
        raise ValueError("--cycle-up-epochs and --cycle-down-epochs must be at least 1")
    if min_lr == base_lr:
        raise ValueError("the cycle scheduler requires --min-lr to be smaller than --lr")
    return torch.optim.lr_scheduler.CyclicLR(
        optimizer,
        base_lr=min_lr,
        max_lr=base_lr,
        step_size_up=cycle_up_epochs,
        step_size_down=cycle_down_epochs,
        cycle_momentum=False,
    )
