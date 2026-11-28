"""Train v5 tri-frequency detached FourierPhaseNet on the structured-light LMDB dataset.

Default configuration runs end-to-end ``.detach()`` training across all three
stored frequencies ``(70, 64, 59)`` with foreground-aware ``768x768`` crops,
phase-consistent flips, ``ModelEMA(0.999)``, and ``grad_clip=2.0``, while
evaluating validation on full ``1024x1024`` ``f=70`` samples so all metrics stay
100% comparable with ``four`` through ``v4``.

Example:
    python train.py --lmdb-root /mnt/data/John/data/lmdb_render/lmdb --output out_v5
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch
from torch.utils.data import DataLoader
from data import LmdbFringeDataset, SUPPORTED_FREQUENCIES
from metrics import FringePhaseLoss
from model import FourierPhaseNet
from schedule import SCHEDULER_CHOICES, build_scheduler
from utils import (
    ModelEMA,
    format_metrics,
    init_logger,
    move_batch,
    peak_allocated_gib,
    sample_and_pixel_phase_errors,
    save_checkpoint,
    save_validation_visualizations,
    seed_everything,
    seed_worker,
    wrapped_phase_mae,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lmdb-root", default=r"/mnt/data/John/data/lmdb_render/lmdb/")
    parser.add_argument(
        "--train-frequencies",
        type=int,
        nargs="+",
        default=list(SUPPORTED_FREQUENCIES),
        choices=SUPPORTED_FREQUENCIES,
        help="frequencies used jointly for training (default: 70 64 59 -> 3x samples)",
    )
    parser.add_argument(
        "--fringe-frequency",
        type=int,
        default=SUPPORTED_FREQUENCIES[0],
        choices=SUPPORTED_FREQUENCIES,
        help="primary validation & reference frequency (default: 70)",
    )
    parser.add_argument(
        "--stage",
        choices=("joint", "frontend", "unet"),
        default="joint",
        help="joint: detached end-to-end training (default); frontend: train pre-UNet only; unet: freeze frontend & train PhaseUNet",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="out_v5")
    parser.add_argument("--val-interval", type=int, default=5)
    parser.add_argument("--vis-samples", type=int, default=12, help="max validation visualizations per val epoch (0 disables, <0 saves all)")
    parser.add_argument("--enhancer-channels", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--mask-grid-size", type=int, default=32)
    parser.add_argument("--boundary-fill-iters", type=int, default=2)
    parser.add_argument("--frequency-mode", choices=("core", "full"), default="core")
    parser.add_argument("--crop-size", type=int, default=768, help="foreground-bbox-aware training crop size (0 keeps 1024)")
    parser.add_argument("--hflip-prob", type=float, default=0.50)
    parser.add_argument("--vflip-prob", type=float, default=0.50)
    parser.add_argument("--augmentation-probability", type=float, default=0.50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay for frontend conv weights")
    parser.add_argument("--unet-weight-decay", type=float, default=3e-4, help="AdamW weight decay for PhaseUNet conv weights")
    parser.add_argument("--unet-dropout", type=float, default=0.05, help="deep-layer Dropout2d rate in PhaseUNet")
    parser.add_argument("--grad-clip", type=float, default=0, help="gradient L2 norm clip (<=0 disables)")
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA shadow weight decay (<=0 disables)")
    parser.add_argument("--scheduler", choices=SCHEDULER_CHOICES, default="cosine")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument("--warmup-start-factor", type=float, default=0.1)
    parser.add_argument("--multistep-milestones", type=int, nargs="+", default=(90, 125))
    parser.add_argument("--multistep-gamma", type=float, default=0.1)
    parser.add_argument("--exp-gamma", type=float, default=0.98)
    parser.add_argument("--cycle-up-epochs", type=int, default=10)
    parser.add_argument("--cycle-down-epochs", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=20, help="打印训练日志的间隔步数")
    parser.add_argument("--resume", default="")
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def configure_stage_requires_grad(model: FourierPhaseNet, stage: str) -> None:
    for name, param in model.named_parameters():
        is_unet = name.startswith("phase_unet.")
        if stage == "frontend":
            param.requires_grad_(not is_unet)
        elif stage == "unet":
            param.requires_grad_(is_unet)
        else:
            param.requires_grad_(True)


def run_epoch(
    model: FourierPhaseNet,
    loader: DataLoader,
    criterion: FringePhaseLoss,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
    ema: Optional[ModelEMA],
    global_step: int,
    logger: logging.Logger,
    epoch: int,
    stage: str = "joint",
    log_interval: int = 20,
    vis_dir: Optional[Path] = None,
    vis_samples: int = 12,
    grad_clip: float = 2.0,
) -> Tuple[Dict[str, float], int]:
    training = optimizer is not None
    model.train(training)
    if training and stage == "unet":
        model.fringe_enhancer.eval()
        model.phase_extractor.eval()

    totals: Dict[str, float] = defaultdict(float)
    sample_count = 0
    optimizer_steps = 0
    visualized_samples = 0

    pixel_err_sum_md = 0.0
    pixel_err_sum_md0 = 0.0
    pixel_valid_sum = 0.0
    sample_err_sum_md = 0.0
    sample_err_sum_md0 = 0.0

    frontend_only = stage == "frontend" and training

    for step, raw_batch in enumerate(loader, start=1):
        batch = move_batch(raw_batch, device)
        image = batch["image"]
        assert torch.is_tensor(image)

        can_vis = (
            not training
            and vis_dir is not None
            and (vis_samples < 0 or visualized_samples < vis_samples)
        )
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            output = model(
                image,
                batch["valid_mask"],
                return_masks=can_vis,
                fringe_frequency=batch.get("fringe_frequency"),  # type: ignore[arg-type]
                fy_sign=batch.get("fy_sign"),  # type: ignore[arg-type]
                frontend_only=frontend_only,
            )
            losses = criterion(output, batch, stage=stage if training else "joint")  # type: ignore[arg-type]
            if training:
                losses["total"].backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        grad_clip,
                    )
                optimizer.step()
                optimizer_steps += 1
                global_step += 1
                if ema is not None:
                    ema.update(model, global_step)

        with torch.no_grad():
            valid_mask = batch["valid_mask"].float()
            mask_sum = valid_mask.sum().clamp_min(1.0)
            hard_mask = losses.pop("_hard_mask")
            evaluation_md = {
                "wrap_mae": output["md"],
                "fourier_phase_mae": output["md0"],
                "fused_fft_mae": output["md0_fft"],
                "raw_fourier_phase_mae": output["md0_raw"],
                "enhanced_fourier_phase_mae": output["md0_enhanced"],
            }
            evaluation_metrics = {
                name: wrapped_phase_mae(prediction, batch["md_gt"], valid_mask)
                for name, prediction in evaluation_md.items()
            }

            s_md, p_err_md, p_cnt = sample_and_pixel_phase_errors(output["md"], batch["md_gt"], valid_mask)
            s_md0, p_err_md0, _ = sample_and_pixel_phase_errors(output["md0"], batch["md_gt"], valid_mask)
            sample_err_sum_md += float(s_md.sum().item())
            sample_err_sum_md0 += float(s_md0.sum().item())
            pixel_err_sum_md += p_err_md
            pixel_err_sum_md0 += p_err_md0
            pixel_valid_sum += p_cnt

            evaluation_metrics["sample_wrap_mae"] = s_md.mean()
            evaluation_metrics["sample_init_mae"] = s_md0.mean()
            evaluation_metrics["pixel_wrap_mae"] = torch.tensor(p_err_md / max(p_cnt, 1.0))
            evaluation_metrics["pixel_init_mae"] = torch.tensor(p_err_md0 / max(p_cnt, 1.0))

            if float(hard_mask.sum().item()) > 0.0:
                evaluation_metrics["hard_wrap_mae"] = wrapped_phase_mae(output["md"], batch["md_gt"], hard_mask)
                evaluation_metrics["hard_init_mae"] = wrapped_phase_mae(output["md0"], batch["md_gt"], hard_mask)
            else:
                evaluation_metrics["hard_wrap_mae"] = evaluation_metrics["wrap_mae"]
                evaluation_metrics["hard_init_mae"] = evaluation_metrics["fourier_phase_mae"]

            evaluation_metrics["fusion_enh_mean"] = (output["fusion_enh_weight"] * valid_mask).sum() / mask_sum
            evaluation_metrics["refiner_delta_mean"] = (output["refiner_delta_mag"] * valid_mask).sum() / mask_sum
            evaluation_metrics["unet_delta_mean"] = (output["unet_delta_mag"] * valid_mask).sum() / mask_sum
            evaluation_metrics["enhancer_strength"] = output["enhancer_strength"]

        batch_size = int(image.shape[0])
        sample_count += batch_size
        step_stats: Dict[str, float] = {}
        for name, value in losses.items():
            scalar = float(value.detach().item())
            step_stats[name] = scalar
            totals[name] += scalar * batch_size
        for name, value in evaluation_metrics.items():
            scalar = float(value.item() if torch.is_tensor(value) else value)
            step_stats[name] = scalar
            totals[name] += scalar * batch_size

        if can_vis and vis_dir is not None:
            remaining = None if vis_samples < 0 else (vis_samples - visualized_samples)
            saved = save_validation_visualizations(
                batch, output, vis_dir, index_base=visualized_samples, max_samples=remaining
            )
            visualized_samples += saved

        if training and log_interval > 0 and (step % log_interval == 0 or step == len(loader)):
            logger.info(
                f"Step(train) [{epoch}][{step}/{len(loader)}] "
                f"lr:{optimizer.param_groups[0]['lr']:.6f} "
                f"{format_metrics(step_stats)} "
                f"PeakAllocated:{peak_allocated_gib(device):.2f} GB"
            )

    denom = max(sample_count, 1)
    stats = {name: value / denom for name, value in totals.items()}
    stats["sample_wrap_mae"] = sample_err_sum_md / denom
    stats["sample_init_mae"] = sample_err_sum_md0 / denom
    stats["pixel_wrap_mae"] = pixel_err_sum_md / max(pixel_valid_sum, 1.0)
    stats["pixel_init_mae"] = pixel_err_sum_md0 / max(pixel_valid_sum, 1.0)
    stats["optimizer_steps"] = float(optimizer_steps)
    return stats, global_step


def make_loader(
    lmdb_split: Path,
    args: argparse.Namespace,
    training: bool,
    device: torch.device,
) -> DataLoader:
    dataset = LmdbFringeDataset(
        lmdb_split,
        fringe_frequency=args.fringe_frequency,
        frequencies=tuple(dict.fromkeys(args.train_frequencies)) if training else (args.fringe_frequency,),
        photometric_augment=training,
        augmentation_probability=args.augmentation_probability,
        geometric_augment=training,
        crop_size=args.crop_size if training else 0,
        hflip_prob=args.hflip_prob if training else 0.0,
        vflip_prob=args.vflip_prob if training else 0.0,
    )
    generator = torch.Generator().manual_seed(args.seed + (0 if training else 1))
    use_workers = args.workers > 0
    return DataLoader(
        dataset,
        batch_size=args.batch_size if training else (args.val_batch_size or args.batch_size),
        shuffle=training,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=use_workers,
        multiprocessing_context="spawn" if use_workers else None,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def build_optimizer_param_groups(
    model: FourierPhaseNet,
    frontend_weight_decay: float,
    unet_weight_decay: float,
) -> list[dict[str, object]]:
    frontend_decay: list[torch.nn.Parameter] = []
    unet_decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower_name = name.lower()
        is_no_decay = (
            param.ndim < 2
            or name.endswith(".bias")
            or not name.endswith(".weight")
            or "norm" in lower_name
            or "mask_delta" in lower_name
            or "carrier_delta" in lower_name
        )
        if is_no_decay:
            no_decay.append(param)
        elif name.startswith("phase_unet."):
            unet_decay.append(param)
        else:
            frontend_decay.append(param)

    groups: list[dict[str, object]] = []
    if frontend_decay:
        groups.append({"params": frontend_decay, "weight_decay": frontend_weight_decay, "group_name": "frontend_decay"})
    if unet_decay:
        groups.append({"params": unet_decay, "weight_decay": unet_weight_decay, "group_name": "unet_decay"})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "group_name": "no_decay"})
    return groups


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.augmentation_probability <= 1.0:
        raise ValueError("--augmentation-probability must be in [0, 1]")
    seed_everything(args.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = init_logger(output_dir)

    lmdb_root = Path(args.lmdb_root).resolve()
    train_loader = make_loader(lmdb_root / "train", args, True, device)
    val_loader = make_loader(lmdb_root / "val", args, False, device)

    raw_centers = train_loader.dataset.metadata.get("carrier_centers_normalized", {})
    calibrated_centers = dict(raw_centers) if isinstance(raw_centers, dict) and raw_centers else None

    model = FourierPhaseNet(
        fringe_frequency=args.fringe_frequency,
        enhancer_channels=args.enhancer_channels,
        base_channels=args.base_channels,
        mask_grid_size=args.mask_grid_size,
        frequency_mode=args.frequency_mode,
        carrier_centers_normalized=calibrated_centers,
        unet_dropout=args.unet_dropout,
        boundary_fill_iters=args.boundary_fill_iters,
        detach_frontend=True,
    ).to(device)
    configure_stage_requires_grad(model, args.stage)

    criterion = FringePhaseLoss()
    param_groups = build_optimizer_param_groups(
        model,
        frontend_weight_decay=args.weight_decay,
        unet_weight_decay=args.unet_weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    scheduler = build_scheduler(
        optimizer,
        name=args.scheduler,
        epochs=args.epochs,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        warmup_start_factor=args.warmup_start_factor,
        multistep_milestones=args.multistep_milestones,
        multistep_gamma=args.multistep_gamma,
        exp_gamma=args.exp_gamma,
        cycle_up_epochs=args.cycle_up_epochs,
        cycle_down_epochs=args.cycle_down_epochs,
    )

    start_epoch, global_step = 0, 0
    best_metric, best_initializer = float("inf"), float("inf")
    ema: Optional[ModelEMA] = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        checkpoint_scheduler = checkpoint.get("args", {}).get("scheduler")
        if checkpoint_scheduler and checkpoint_scheduler != args.scheduler:
            raise ValueError(
                f"the checkpoint and current run must use the same --scheduler; "
                f"checkpoint={checkpoint_scheduler!r}, current={args.scheduler!r}"
            )
        raw_state = checkpoint.get("raw_model", checkpoint["model"])
        model.load_state_dict(raw_state)
        if ema is not None:
            ema.shadow.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint and checkpoint.get("args", {}).get("stage", "joint") == args.stage:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = int(checkpoint["epoch"]) + 1
            global_step = int(checkpoint.get("global_step", start_epoch * len(train_loader)))
            best_metric = float(checkpoint.get("best_metric", best_metric))
            best_initializer = float(checkpoint.get("best_initializer") or best_initializer)
        logger.info(
            f"Resumed checkpoint:{Path(args.resume).resolve()} "
            f"start_epoch:{start_epoch} global_step:{global_step} best_wrap_mae:{best_metric:.5f}"
        )

    total_params = sum(p.numel() for p in model.parameters())
    front_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("phase_unet."))
    unet_params = total_params - front_params
    logger.info(
        f"Runtime device:{device} stage:{args.stage} "
        f"train_freqs:{list(dict.fromkeys(args.train_frequencies))} val_freq:{args.fringe_frequency} "
        f"carrier_centers:{calibrated_centers} "
        f"params_total:{total_params:,} (front:{front_params:,} unet:{unet_params:,}) "
        f"crop:{args.crop_size} hflip:{args.hflip_prob:.2f} vflip:{args.vflip_prob:.2f} "
        f"aug_prob:{args.augmentation_probability:.2f} "
        f"unet_dropout:{args.unet_dropout:.2f} wd_front:{args.weight_decay:.1e} wd_unet:{args.unet_weight_decay:.1e} "
        f"grad_clip:{args.grad_clip:.2f} ema_decay:{args.ema_decay:.4f} "
        f"batch_size:{args.batch_size} val_batch_size:{val_loader.batch_size} workers:{args.workers} "
        f"train_samples:{len(train_loader.dataset)} val_samples:{len(val_loader.dataset)} "
        f"val_interval:{args.val_interval} output:{output_dir}"
    )

    config_path = output_dir / "config.json"
    config = {**vars(args), "carrier_centers_normalized": calibrated_centers}
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    history_path = output_dir / "history.jsonl"
    vis_root = output_dir / "vis"

    for epoch in range(start_epoch, args.epochs):
        epoch_number = epoch + 1
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_stats, global_step = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            ema=ema,
            global_step=global_step,
            logger=logger,
            epoch=epoch_number,
            stage=args.stage,
            log_interval=args.log_interval,
            grad_clip=args.grad_clip,
        )
        logger.info(
            f"Epoch(train)[{epoch_number}] "
            f"lr:{optimizer.param_groups[0]['lr']:.6f} "
            f"{format_metrics(train_stats)} "
            f"PeakAllocated:{peak_allocated_gib(device):.2f} GB"
        )

        run_validation = (args.val_interval > 0 and epoch_number % args.val_interval == 0) or epoch_number == args.epochs
        val_stats = None
        eval_model = ema.shadow if ema is not None else model
        if run_validation:
            epoch_vis_dir = None if args.vis_samples == 0 else (vis_root / f"epoch_{epoch_number:04d}")
            val_stats, _ = run_epoch(
                model=eval_model,  # type: ignore[arg-type]
                loader=val_loader,
                criterion=criterion,
                device=device,
                optimizer=None,
                ema=None,
                global_step=global_step,
                logger=logger,
                epoch=epoch_number,
                stage="joint",
                log_interval=0,
                vis_dir=epoch_vis_dir,
                vis_samples=args.vis_samples,
            )
            logger.info(
                f"Epoch(val)[{epoch_number}] {format_metrics(val_stats)} "
                f"VisDir:{epoch_vis_dir} "
                f"PeakAllocated:{peak_allocated_gib(device):.2f} GB"
            )

        if train_stats["optimizer_steps"] > 0:
            scheduler.step()

        record = {"epoch": epoch_number, "lr": optimizer.param_groups[0]["lr"], "train": train_stats, "val": val_stats}
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

        is_best = val_stats is not None and val_stats["wrap_mae"] < best_metric
        if is_best and val_stats is not None:
            best_metric = val_stats["wrap_mae"]
        is_best_initializer = val_stats is not None and val_stats["fourier_phase_mae"] < best_initializer
        if is_best_initializer and val_stats is not None:
            best_initializer = val_stats["fourier_phase_mae"]

        if val_stats is not None:
            epoch_checkpoint = output_dir / f"epoch_{epoch_number}.pth"
            save_checkpoint(
                epoch_checkpoint, eval_model, model, optimizer, scheduler,
                epoch, global_step, best_metric, args, best_initializer,
            )
            logger.info(f"Validation checkpoint saved:{epoch_checkpoint}")
        if is_best:
            best_checkpoint = output_dir / "best.pth"
            save_checkpoint(
                best_checkpoint, eval_model, model, optimizer, scheduler,
                epoch, global_step, best_metric, args, best_initializer,
            )
            logger.info(
                f"Best model saved:{best_checkpoint} epoch:{epoch_number} "
                f"WrapMAE:{best_metric:.5f} SampWrapMAE:{val_stats['sample_wrap_mae']:.5f} "  # type: ignore[index]
                f"PixWrapMAE:{val_stats['pixel_wrap_mae']:.5f}"  # type: ignore[index]
            )
        if is_best_initializer:
            initializer_checkpoint = output_dir / "best_pre_unet.pth"
            save_checkpoint(
                initializer_checkpoint, eval_model, model, optimizer, scheduler,
                epoch, global_step, best_metric, args, best_initializer,
            )
            logger.info(
                f"Best pre-U-Net model saved:{initializer_checkpoint} epoch:{epoch_number} "
                f"InitFFTMAE:{best_initializer:.5f} PixInitMAE:{val_stats['pixel_init_mae']:.5f}"  # type: ignore[index]
            )

        latest_checkpoint = output_dir / "latest.pt"
        save_checkpoint(
            latest_checkpoint, eval_model, model, optimizer, scheduler,
            epoch, global_step, best_metric, args, best_initializer,
        )
        logger.info(f"Checkpoint saved:{latest_checkpoint}")


if __name__ == "__main__":
    main()
