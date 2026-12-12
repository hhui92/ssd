#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional
import torch
from torch.utils.data import DataLoader
from data import LmdbFringeDataset, SUPPORTED_FREQUENCIES
from metrics import FringePhaseLoss
from model import FourierPhaseNet, wrapped_phase
from schedule import SCHEDULER_CHOICES, build_scheduler
from utils import (
    ModelEMA,
    init_logger,
    move_batch,
    peak_allocated_gib,
    save_checkpoint,
    seed_everything,
    seed_worker,
)


PROJECTOR_WIDTH = 1920.0


def unwrap_three_frequency_torch(
    phi70: torch.Tensor,
    phi64: torch.Tensor,
    phi59: torch.Tensor,
) -> torch.Tensor:
    """Exact 3-frequency heterodyne unwrapping in float64 on GPU/CPU."""
    two_pi = 2.0 * math.pi
    p1 = torch.remainder(phi70.to(torch.float64), two_pi)
    p2 = torch.remainder(phi64.to(torch.float64), two_pi)
    p3 = torch.remainder(phi59.to(torch.float64), two_pi)

    phi12 = torch.remainder(p1 - p2, two_pi)
    phi23 = torch.remainder(p2 - p3, two_pi)
    phi123 = torch.remainder(phi12 - phi23, two_pi)

    l1, l2, l3 = PROJECTOR_WIDTH / 70.0, PROJECTOR_WIDTH / 64.0, PROJECTOR_WIDTH / 59.0
    l12 = l1 * l2 / (l2 - l1)
    l23 = l2 * l3 / (l3 - l2)
    leq = l23 * l12 / (l23 - l12)

    k2 = torch.round(((leq / l12) * phi123 - phi12) / two_pi)
    phase12 = phi12 + k2 * two_pi
    k = torch.round(((leq / l1) * phase12 / (leq / l12) - p1) / two_pi)
    return p1 + k * two_pi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmdb-root", default="/mnt/data/John/data/lmdb_render/lmdb")
    parser.add_argument("--output", default="out_joint_b64")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--val-batch-size", type=int, default=2)
    parser.add_argument("--front-chunk-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-interval", type=int, default=5)
    parser.add_argument("--enhancer-channels", type=int, default=64)
    parser.add_argument("--extractor-channels", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--mask-grid-size", type=int, default=32)
    parser.add_argument("--boundary-fill-iters", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=768)
    parser.add_argument("--hflip-prob", type=float, default=0.50)
    parser.add_argument("--vflip-prob", type=float, default=0.50)
    parser.add_argument("--augmentation-probability", type=float, default=0.50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--unet-weight-decay", type=float, default=3e-4)
    parser.add_argument("--unet-dropout", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", action="store_false", dest="amp")
    parser.add_argument("--channels-last", action="store_true", default=True)
    parser.add_argument("--no-channels-last", action="store_false", dest="channels_last")
    parser.add_argument("--compile", action="store_true", default=True)
    parser.add_argument("--no-compile", action="store_false", dest="compile")
    parser.add_argument("--scheduler", choices=SCHEDULER_CHOICES, default="cosine")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--warmup-start-factor", type=float, default=0.1)
    parser.add_argument("--multistep-milestones", type=int, nargs="+", default=(100, 135))
    parser.add_argument("--multistep-gamma", type=float, default=0.1)
    parser.add_argument("--exp-gamma", type=float, default=0.98)
    parser.add_argument("--cycle-up-epochs", type=int, default=10)
    parser.add_argument("--cycle-down-epochs", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=40)
    parser.add_argument("--resume", default="")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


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
        groups.append({"params": frontend_decay, "weight_decay": frontend_weight_decay})
    if unet_decay:
        groups.append({"params": unet_decay, "weight_decay": unet_weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


@torch.inference_mode()
def validate_joint_tri(
    model: FourierPhaseNet,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Dict[str, float]:
    model.eval()
    wrap_px_sum = {70: 0.0, 64: 0.0, 59: 0.0}
    init_px_sum = {70: 0.0, 64: 0.0, 59: 0.0}
    wrap_smp_sum = {70: 0.0, 64: 0.0, 59: 0.0}
    abs_px_sum = 0.0
    abs_smp_sum = 0.0
    order_exact_px = 0.0
    valid_px_total = 0.0
    sample_total = 0

    for raw_batch in val_loader:
        batch = move_batch(raw_batch, device)
        image = batch["image"]
        mask = batch["valid_mask"].float()
        md_gt = batch["md_gt"].float()
        abs_gt = batch["abs_gt"].to(torch.float64)[:, 0]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_amp and device.type == "cuda")):
            out = model(image, mask, fy_sign=batch["fy_sign"])

        pred_phi = wrapped_phase(out["md"].float())
        init_phi = wrapped_phase(out["md0"].float())
        gt_phi = wrapped_phase(md_gt)

        m_bool = mask[:, 0] > 0.5
        b_sz = int(image.shape[0])
        sample_total += b_sz
        per_sample_cnt = m_bool.flatten(1).sum(dim=1).clamp_min(1).to(torch.float64)
        valid_px_total += float(m_bool.sum().item())

        for fi, f in enumerate(SUPPORTED_FREQUENCIES):
            d_w = torch.atan2(torch.sin(pred_phi[:, fi] - gt_phi[:, fi]), torch.cos(pred_phi[:, fi] - gt_phi[:, fi])).abs()
            d_0 = torch.atan2(torch.sin(init_phi[:, fi] - gt_phi[:, fi]), torch.cos(init_phi[:, fi] - gt_phi[:, fi])).abs()
            d_w_m = (d_w * m_bool).to(torch.float64)
            d_0_m = (d_0 * m_bool).to(torch.float64)
            wrap_px_sum[f] += float(d_w_m.sum().item())
            init_px_sum[f] += float(d_0_m.sum().item())
            wrap_smp_sum[f] += float((d_w_m.flatten(1).sum(dim=1) / per_sample_cnt).sum().item())

        abs_pred = unwrap_three_frequency_torch(pred_phi[:, 0], pred_phi[:, 1], pred_phi[:, 2])
        abs_err = (abs_pred - abs_gt).abs() * m_bool
        abs_px_sum += float(abs_err.sum().item())
        abs_smp_sum += float((abs_err.flatten(1).sum(dim=1) / per_sample_cnt).sum().item())

        k_gt = torch.round((abs_gt - gt_phi[:, 0].to(torch.float64)) / (2.0 * math.pi))
        k_pr = torch.round((abs_pred - pred_phi[:, 0].to(torch.float64)) / (2.0 * math.pi))
        order_exact_px += float(((k_pr == k_gt) & m_bool).sum().item())

    px_den = max(valid_px_total, 1.0)
    s_den = max(sample_total, 1)
    return {
        "pix_wrap_70": wrap_px_sum[70] / px_den,
        "pix_wrap_64": wrap_px_sum[64] / px_den,
        "pix_wrap_59": wrap_px_sum[59] / px_den,
        "smp_wrap_70": wrap_smp_sum[70] / s_den,
        "smp_wrap_64": wrap_smp_sum[64] / s_den,
        "smp_wrap_59": wrap_smp_sum[59] / s_den,
        "pix_init_mean": (init_px_sum[70] + init_px_sum[64] + init_px_sum[59]) / (3.0 * px_den),
        "pix_wrap_mean": (wrap_px_sum[70] + wrap_px_sum[64] + wrap_px_sum[59]) / (3.0 * px_den),
        "pix_abs_mae": abs_px_sum / px_den,
        "smp_abs_mae": abs_smp_sum / s_den,
        "order_exact_pct": 100.0 * order_exact_px / px_den,
    }


def run_decoupled_train_step(
    model: FourierPhaseNet,
    front_crit_fn,
    unet_crit_fn,
    batch: Dict[str, torch.Tensor],
    front_chunk_size: int,
    amp_enabled: bool,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    image = batch["image"]
    mask = batch["valid_mask"]
    bs = int(image.shape[0])
    fchunk = front_chunk_size if front_chunk_size > 0 else bs

    if fchunk >= bs:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            front_out, unet_pack = model.forward_frontend(image, mask, fy_sign=batch["fy_sign"])
        f_losses = front_crit_fn(front_out, batch)
        f_losses["front_total"].backward()
        gt_beats = (f_losses["z12_gt"], f_losses["z23_gt"], f_losses["z123_gt"])
        f_tot_d = f_losses["front_total"].detach()
        p0_d = f_losses["phase0"].detach()
        p0f_d = f_losses["phase0_fft"].detach()
        del front_out, f_losses
    else:
        up_rf, up_anc, up_vm, up_bg, z12s, z23s, z123s = [], [], [], [], [], [], []
        f_tot_d = torch.zeros((), device=device)
        p0_d = torch.zeros((), device=device)
        p0f_d = torch.zeros((), device=device)
        for s0 in range(0, bs, fchunk):
            s1 = min(s0 + fchunk, bs)
            w_c = float(s1 - s0) / float(bs)
            bc = {k: (v[s0:s1] if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                fo_c, up_c = model.forward_frontend(bc["image"], bc["valid_mask"], fy_sign=bc["fy_sign"])
            fl_c = front_crit_fn(fo_c, bc)
            (fl_c["front_total"] * w_c).backward()
            f_tot_d = f_tot_d + fl_c["front_total"].detach() * w_c
            p0_d = p0_d + fl_c["phase0"].detach() * w_c
            p0f_d = p0f_d + fl_c["phase0_fft"].detach() * w_c
            up_rf.append(up_c[0]); up_anc.append(up_c[1]); up_vm.append(up_c[2]); up_bg.append(up_c[3])
            z12s.append(fl_c["z12_gt"]); z23s.append(fl_c["z23_gt"]); z123s.append(fl_c["z123_gt"])
            del fo_c, fl_c, up_c
        unet_pack = (torch.cat(up_rf, 0), torch.cat(up_anc, 0), torch.cat(up_vm, 0), torch.cat(up_bg, 0))
        gt_beats = (torch.cat(z12s, 0), torch.cat(z23s, 0), torch.cat(z123s, 0))

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        refined_md = model.forward_unet(unet_pack)
    u_losses = unet_crit_fn(refined_md, batch, gt_beats=gt_beats)
    u_losses["unet_total"].backward()
    del unet_pack, refined_md

    return {
        "phase": u_losses["phase"].detach(),
        "phase0": p0_d,
        "phase0_fft": p0f_d,
        "grad": u_losses["grad"].detach(),
        "beat": u_losses["beat"].detach(),
        "superbeat": u_losses["superbeat"].detach(),
        "total": f_tot_d + u_losses["unet_total"].detach(),
    }


def main() -> int:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = init_logger(output_dir)

    lmdb_root = Path(args.lmdb_root).resolve()
    train_ds = LmdbFringeDataset(
        lmdb_root / "train",
        photometric_augment=True,
        augmentation_probability=args.augmentation_probability,
        geometric_augment=True,
        crop_size=args.crop_size,
        hflip_prob=args.hflip_prob,
        vflip_prob=args.vflip_prob,
    )
    val_ds = LmdbFringeDataset(
        lmdb_root / "val",
        photometric_augment=False,
        geometric_augment=False,
        crop_size=0,
    )

    gen = torch.Generator().manual_seed(args.seed)
    use_workers = args.workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=use_workers,
        multiprocessing_context="spawn" if use_workers else None,
        prefetch_factor=2 if use_workers else None,
        worker_init_fn=seed_worker,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=max(2, args.workers // 2) if use_workers else 0,
        pin_memory=(device.type == "cuda"),
        persistent_workers=use_workers,
        multiprocessing_context="spawn" if use_workers else None,
        worker_init_fn=seed_worker,
    )

    raw_centers = train_ds.metadata.get("carrier_centers_normalized", {})
    calibrated_centers = dict(raw_centers) if isinstance(raw_centers, dict) and raw_centers else None

    model = FourierPhaseNet(
        enhancer_channels=args.enhancer_channels,
        extractor_channels=args.extractor_channels,
        base_channels=args.base_channels,
        mask_grid_size=args.mask_grid_size,
        carrier_centers_normalized=calibrated_centers,
        unet_dropout=args.unet_dropout,
        boundary_fill_iters=args.boundary_fill_iters,
    ).to(device)

    criterion = FringePhaseLoss().to(device)
    param_groups = build_optimizer_param_groups(model, args.weight_decay, args.unet_weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, fused=(device.type == "cuda"))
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
    ema: Optional[ModelEMA] = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Joint Tri-Frequency FourierPhaseNet | Params={n_params:,} | "
        f"BNFTP={FourierPhaseNet.BNFTP_WINDOW}x{FourierPhaseNet.BNFTP_WINDOW} (floor={FourierPhaseNet.BNFTP_STD_FLOOR}) | "
        f"train_scenes={len(train_ds)} val_scenes={len(val_ds)} | "
        f"batch_size={args.batch_size} crop={args.crop_size} amp={args.amp} epochs={args.epochs}"
    )

    if args.smoke_test:
        f_fn, u_fn = criterion.forward_frontend, criterion.forward_unet
        if device.type == "cuda":
            model.enable_optimizations(channels_last=args.channels_last, compile_model=args.compile)
            if ema is not None:
                ema.shadow.enable_optimizations(channels_last=args.channels_last, compile_model=False)
            if args.compile:
                f_fn = torch.compile(criterion.forward_frontend)
                u_fn = torch.compile(criterion.forward_unet)
        amp_on = args.amp and device.type == "cuda"
        model.train()
        sample = move_batch(next(iter(train_loader)), device)
        optimizer.zero_grad(set_to_none=True)
        smoke_losses = run_decoupled_train_step(
            model, f_fn, u_fn, sample, 1, amp_on, device
        )
        optimizer.step()
        model.eval()
        v_sample = move_batch(next(iter(val_loader)), device)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            _ = model(v_sample["image"], v_sample["valid_mask"], fy_sign=v_sample["fy_sign"])
        logger.info(
            f"Smoke train + 1024x1024 val step OK! loss={smoke_losses['total'].item():.4f}, "
            f"VRAM={peak_allocated_gib(device):.2f}GB"
        )
        return 0

    (output_dir / "config.json").write_text(
        json.dumps({**vars(args), "model_config": model.config, "num_params": n_params}, indent=2, default=str),
        encoding="utf-8",
    )

    start_epoch = 0
    global_step = 0
    best_abs_mae = float("inf")
    best_wrap_mae = float("inf")
    history_rows: List[Dict[str, object]] = []

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt.get("raw_model", ckpt["model"]), strict=True)
        if ema is not None:
            ema.shadow.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_abs_mae = float(ckpt.get("best_metric", float("inf")))
        best_wrap_mae = float(ckpt.get("best_wrap_mae", float("inf")))
        logger.info(f"Resumed from {args.resume} at epoch {start_epoch + 1} (best_abs_mae={best_abs_mae:.5f})")

    front_crit_fn = criterion.forward_frontend
    unet_crit_fn = criterion.forward_unet
    if device.type == "cuda":
        model.enable_optimizations(channels_last=args.channels_last, compile_model=args.compile)
        if ema is not None:
            ema.shadow.enable_optimizations(channels_last=args.channels_last, compile_model=False)
        if args.compile:
            front_crit_fn = torch.compile(criterion.forward_frontend)
            unet_crit_fn = torch.compile(criterion.forward_unet)
        if args.channels_last and optimizer.state:
            for p, st in optimizer.state.items():
                if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
                    for sk, sv in st.items():
                        if torch.is_tensor(sv) and sv.ndim == 4:
                            st[sk] = sv.to(memory_format=torch.channels_last)
        logger.info(
            f"Lossless optimizations: channels_last={args.channels_last}, compile={args.compile}, "
            f"front_chunk={args.front_chunk_size}"
        )

    amp_enabled = args.amp and device.type == "cuda"
    for epoch in range(start_epoch, args.epochs):
        ep_num = epoch + 1
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        totals_gpu: Dict[str, torch.Tensor] = {}
        n_scenes = 0

        for step, raw_batch in enumerate(train_loader, start=1):
            batch = move_batch(raw_batch, device)
            bs = int(batch["image"].shape[0])
            optimizer.zero_grad(set_to_none=True)
            step_losses = run_decoupled_train_step(
                model, front_crit_fn, unet_crit_fn, batch, args.front_chunk_size, amp_enabled, device
            )

            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            global_step += 1
            if ema is not None:
                ema.update(model, global_step)

            n_scenes += bs
            for k, v in step_losses.items():
                totals_gpu[k] = v * bs if k not in totals_gpu else (totals_gpu[k] + v * bs)

            if args.log_interval > 0 and (step % args.log_interval == 0 or step == len(train_loader)):
                dt = time.perf_counter() - t0
                sps = n_scenes / max(dt, 1e-6)
                t_tot = float(totals_gpu["total"].item()) / n_scenes
                t_ch = float(totals_gpu["phase"].item()) / n_scenes
                t_in = float(totals_gpu["phase0"].item()) / n_scenes
                t_bt = float(totals_gpu["beat"].item()) / n_scenes
                t_sb = float(totals_gpu["superbeat"].item()) / n_scenes
                logger.info(
                    f"[Ep {ep_num:03d}/{args.epochs}] step {step:3d}/{len(train_loader)} | "
                    f"lr={optimizer.param_groups[0]['lr']:.6f} | "
                    f"Total={t_tot:.4f} (Chord={t_ch:.4f}, Init={t_in:.4f}, "
                    f"Beat={t_bt:.4f}, SBeat={t_sb:.4f}) | "
                    f"{sps:.2f} scenes/s ({sps*3:.1f} img/s) | PeakVRAM={peak_allocated_gib(device):.2f}GB"
                )

        scheduler.step()
        eval_model = ema.shadow if ema is not None else model
        totals = {k: float(v.item()) for k, v in totals_gpu.items()}
        row: Dict[str, object] = {
            "epoch": ep_num,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"train_{k}": v / max(n_scenes, 1) for k, v in totals.items()},
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

        run_val = (ep_num == 1) or (ep_num % args.val_interval == 0) or (ep_num == args.epochs)
        if run_val:
            val_stats = validate_joint_tri(eval_model, val_loader, device, use_amp=args.amp)
            row.update(val_stats)
            logger.info(
                f"  >> [Val Ep {ep_num:03d}] PixWrap(70/64/59)=({val_stats['pix_wrap_70']:.5f}, "
                f"{val_stats['pix_wrap_64']:.5f}, {val_stats['pix_wrap_59']:.5f}) | "
                f"MeanWrap={val_stats['pix_wrap_mean']:.5f} (Init={val_stats['pix_init_mean']:.5f}) | "
                f"ModeB PixAbsMAE={val_stats['pix_abs_mae']:.4f} rad (Smp={val_stats['smp_abs_mae']:.4f}) | "
                f"OrderExact={val_stats['order_exact_pct']:.2f}%"
            )

            if val_stats["pix_abs_mae"] < best_abs_mae:
                best_abs_mae = val_stats["pix_abs_mae"]
                save_checkpoint(
                    output_dir / "best.pth",
                    eval_model,
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    global_step,
                    best_abs_mae,
                    args,
                    best_wrap_mae=val_stats["pix_wrap_mean"],
                )
                logger.info(
                    f"  ** Updated best.pth (ModeB PixAbsMAE={best_abs_mae:.5f} rad, "
                    f"OrderExact={val_stats['order_exact_pct']:.2f}%)"
                )

            if val_stats["pix_wrap_mean"] < best_wrap_mae:
                best_wrap_mae = val_stats["pix_wrap_mean"]
                save_checkpoint(
                    output_dir / "best_wrap.pth",
                    eval_model,
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    global_step,
                    best_abs_mae,
                    args,
                    best_wrap_mae=best_wrap_mae,
                )

        save_checkpoint(
            output_dir / "latest.pt",
            eval_model,
            model,
            optimizer,
            scheduler,
            epoch,
            global_step,
            best_abs_mae,
            args,
            best_wrap_mae=best_wrap_mae,
        )
        history_rows.append(row)
        keys: List[str] = []
        for r in history_rows:
            for k in r.keys():
                if k not in keys:
                    keys.append(k)
        with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(history_rows)

    logger.info(f"Training complete! Best ModeB PixAbsMAE={best_abs_mae:.5f} rad (best_wrap={best_wrap_mae:.5f} rad)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
