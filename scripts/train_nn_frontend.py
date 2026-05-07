"""Train NN frontend for DOA spectrum denoising.

Supports:
- Model ablation: U-Net only vs U-Net + ConvLSTM
- Loss modes: plain vs physics-prior enhanced
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train NN frontend for DOA spectrum denoising.")
    p.add_argument("--root", type=str, default="paper_rebuild_framework")
    p.add_argument("--data_dir", type=str, default="data/nn_dataset")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=16)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--alpha", type=float, default=0.4, help="MSE loss weight")
    p.add_argument("--beta", type=float, default=1.0, help="BCE loss weight")
    p.add_argument("--gamma", type=float, default=0.2, help="Temporal consistency loss weight")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_dir", type=str, default="results/nn_frontend")
    p.add_argument(
        "--init_checkpoint",
        type=str,
        default="",
        help="Optional checkpoint to initialize model weights for finetuning.",
    )
    p.add_argument(
        "--model_name",
        type=str,
        default="unet_convlstm",
        choices=["unet_convlstm", "unet_only"],
        help="Model variant for E05/E06 ablation.",
    )
    p.add_argument(
        "--loss_mode",
        type=str,
        default="plain",
        choices=["plain", "physics_prior"],
        help="plain for E03, physics_prior for E04.",
    )
    p.add_argument(
        "--output_mode",
        type=str,
        default="residual",
        choices=["direct", "residual"],
        help="direct: model output is final spectrum; residual: output is delta added to input.",
    )
    p.add_argument(
        "--residual_scale",
        type=float,
        default=0.35,
        help="Residual delta bound for residual mode, delta in [-scale, scale].",
    )
    p.add_argument("--delta", type=float, default=0.15, help="Background sparsity weight.")
    p.add_argument("--eta", type=float, default=0.15, help="Peak-width prior weight.")
    p.add_argument("--zeta", type=float, default=0.12, help="Circular angle consistency weight.")
    p.add_argument(
        "--target_peak_width_deg",
        type=float,
        default=8.0,
        help="Target FWHM of dominant peak for geometry prior.",
    )
    p.add_argument(
        "--hard_neg_enable",
        action="store_true",
        default=False,
        help="Enable hard-negative peak mining loss.",
    )
    p.add_argument(
        "--hard_neg_topk",
        type=int,
        default=3,
        help="Top-K predicted peaks per frame for hard-negative mining.",
    )
    p.add_argument(
        "--hard_neg_deg",
        type=float,
        default=15.0,
        help="Predicted peak farther than this degree from GT is treated as hard negative.",
    )
    p.add_argument(
        "--hard_neg_weight",
        type=float,
        default=10.0,
        help="Weight for hard-negative loss term.",
    )
    p.add_argument(
        "--hard_neg_conf_thresh",
        type=float,
        default=0.85,
        help="Only penalize hard negatives with predicted confidence above this threshold.",
    )
    p.add_argument(
        "--hard_neg_warmup_epochs",
        type=int,
        default=5,
        help="Warmup epochs with zero hard-negative weight.",
    )
    p.add_argument(
        "--hard_neg_ramp_epochs",
        type=int,
        default=5,
        help="Linear ramp epochs from 0 to hard_neg_weight.",
    )
    p.add_argument(
        "--smooth_lambda",
        type=float,
        default=0.05,
        help="Temporal smoothness weight: MSE(y_t, y_{t-1}).",
    )
    p.add_argument("--specaug_enable", action="store_true", default=False)
    p.add_argument("--specaug_prob", type=float, default=0.30)
    p.add_argument("--specaug_mask_min_bins", type=int, default=10)
    p.add_argument("--specaug_mask_max_bins", type=int, default=20)
    p.add_argument("--false_peak_prob", type=float, default=0.30)
    p.add_argument("--false_peak_sigma_bins", type=float, default=3.0)
    p.add_argument("--false_peak_amp", type=float, default=0.60)
    return p


def import_project_modules(root: Path):
    import sys

    src_frontend = root / "src" / "frontend"
    if str(src_frontend) not in sys.path:
        sys.path.insert(0, str(src_frontend))
    from dataset import NNSpectrumChunkDataset  # pylint: disable=import-error
    from nn_models import UNet1D, UNetConvLSTM1D  # pylint: disable=import-error

    return NNSpectrumChunkDataset, {"unet_convlstm": UNetConvLSTM1D, "unet_only": UNet1D}


def build_loaders(
    dataset_cls, data_root: Path, seq_len: int, stride: int, batch_size: int, num_workers: int, args
):
    def _build_with_fallback(split_dir: Path, seq_len_init: int, stride_use: int):
        last_err = None
        for s in range(seq_len_init, 0, -1):
            try:
                is_train = split_dir.name.lower() == "train"
                ds = dataset_cls(
                    split_dir,
                    seq_len=s,
                    stride=stride_use,
                    cache_in_memory=True,
                    specaug_enable=bool(args.specaug_enable and is_train),
                    specaug_prob=float(args.specaug_prob),
                    specaug_mask_min_bins=int(args.specaug_mask_min_bins),
                    specaug_mask_max_bins=int(args.specaug_mask_max_bins),
                    false_peak_prob=float(args.false_peak_prob),
                    false_peak_sigma_bins=float(args.false_peak_sigma_bins),
                    false_peak_amp=float(args.false_peak_amp),
                )
                return ds, s
            except Exception as exc:  # pylint: disable=broad-except
                last_err = exc
        raise RuntimeError(f"Failed to build dataset for {split_dir}: {last_err}") from last_err

    train_ds, train_seq_len = _build_with_fallback(data_root / "train", seq_len, stride)
    val_ds, val_seq_len = _build_with_fallback(data_root / "val", seq_len, max(1, stride))
    if train_seq_len != seq_len or val_seq_len != seq_len:
        print(
            f"[warn] Requested seq_len={seq_len}, adjusted to train={train_seq_len}, "
            f"val={val_seq_len} due to split length limits."
        )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader


def _circular_diff_index(idx_a: torch.Tensor, idx_b: torch.Tensor, n_bins: int) -> torch.Tensor:
    d = (idx_a - idx_b).abs()
    return torch.minimum(d, n_bins - d)


def _peak_width_fwhm_deg(y: torch.Tensor, angle_step_deg: float = 1.0) -> torch.Tensor:
    """
    Approximate dominant peak width (FWHM) from [B, T, 1, L] spectrum.
    Uses contiguous neighbors around argmax above half-peak threshold.
    """
    b, t, _, l = y.shape
    y2 = y[:, :, 0, :]  # [B, T, L]
    peak_idx = torch.argmax(y2, dim=-1)  # [B, T]
    peak_val = torch.gather(y2, dim=-1, index=peak_idx.unsqueeze(-1)).squeeze(-1)  # [B, T]
    thr = 0.5 * peak_val
    widths = []
    for bi in range(b):
        for ti in range(t):
            s = y2[bi, ti]
            p = int(peak_idx[bi, ti].item())
            th = float(thr[bi, ti].item())
            # march left/right on a circular axis
            left = p
            right = p
            for _ in range(l):
                nxt = (left - 1) % l
                if float(s[nxt].item()) >= th:
                    left = nxt
                else:
                    break
            for _ in range(l):
                nxt = (right + 1) % l
                if float(s[nxt].item()) >= th:
                    right = nxt
                else:
                    break
            if right >= left:
                w_bins = right - left + 1
            else:
                w_bins = (l - left) + (right + 1)
            widths.append(float(w_bins) * angle_step_deg)
    return torch.tensor(widths, dtype=y.dtype, device=y.device).mean()


def _circular_mean_angle_rad(y: torch.Tensor) -> torch.Tensor:
    """
    y: [B, T, 1, L] in [0,1]
    returns: [B, T] circular mean angle in radians
    """
    b, t, _, l = y.shape
    yy = y[:, :, 0, :]
    w = yy / torch.clamp(yy.sum(dim=-1, keepdim=True), min=1e-8)
    theta = torch.linspace(-np.pi, np.pi, steps=l, device=y.device, dtype=y.dtype, requires_grad=False)
    c = torch.sum(w * torch.cos(theta), dim=-1)
    s = torch.sum(w * torch.sin(theta), dim=-1)
    return torch.atan2(s, c)


def apply_output_mode(y_raw: torch.Tensor, x_in: torch.Tensor, output_mode: str, residual_scale: float) -> torch.Tensor:
    if output_mode == "residual":
        # y_raw is sigmoid output in [0,1], map to signed delta then add to input.
        delta = (2.0 * y_raw - 1.0) * residual_scale
        y_hat = torch.clamp(x_in + delta, 0.0, 1.0)
        return y_hat
    return y_raw


def compute_losses(
    y_hat: torch.Tensor,
    y_gt: torch.Tensor,
    mse_loss: nn.Module,
    bce_loss: nn.Module,
    temporal_loss: nn.Module,
    alpha: float,
    beta: float,
    gamma: float,
    loss_mode: str,
    delta: float,
    eta: float,
    target_peak_width_deg: float,
    zeta: float,
    hard_neg_enable: bool,
    hard_neg_topk: int,
    hard_neg_deg: float,
    hard_neg_weight: float,
    hard_neg_conf_thresh: float,
    smooth_lambda: float,
) -> Dict[str, torch.Tensor]:
    mse = mse_loss(y_hat, y_gt)
    bce = bce_loss(y_hat, y_gt)

    if y_hat.shape[1] > 1:
        dy_hat = y_hat[:, 1:, :, :] - y_hat[:, :-1, :, :]
        dy_gt = y_gt[:, 1:, :, :] - y_gt[:, :-1, :, :]
        temporal = temporal_loss(dy_hat, dy_gt)
    else:
        temporal = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)

    loss = alpha * mse + beta * bce + gamma * temporal
    sparse_bg = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)
    peak_width = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)
    circular_consistency = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)
    hard_negative = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)
    temporal_smooth = torch.zeros((), device=y_hat.device, dtype=y_hat.dtype)

    if loss_mode == "physics_prior":
        # Background sparsity: penalize non-target bins with gt<0.1
        bg_mask = (y_gt < 0.1).float()
        sparse_bg = torch.sum(torch.abs(y_hat) * bg_mask) / torch.maximum(bg_mask.sum(), torch.tensor(1.0, device=y_hat.device))

        # Peak-width prior: keep dominant peak around target width.
        width_hat = _peak_width_fwhm_deg(y_hat, angle_step_deg=360.0 / y_hat.shape[-1])
        peak_width = torch.abs(width_hat - target_peak_width_deg)
        # Circular mean consistency against target spectrum center.
        ang_hat = _circular_mean_angle_rad(y_hat)
        ang_gt = _circular_mean_angle_rad(y_gt)
        d = torch.atan2(torch.sin(ang_hat - ang_gt), torch.cos(ang_hat - ang_gt)).abs()
        circular_consistency = d.mean()
        loss = loss + delta * sparse_bg + eta * peak_width + zeta * circular_consistency

    if hard_neg_enable:
        b, t, _, l = y_hat.shape
        yy = y_hat[:, :, 0, :]  # [B, T, L]
        gt_spec = y_gt[:, :, 0, :]
        gt_idx = torch.argmax(gt_spec, dim=-1)  # [B, T]
        k = max(1, min(int(hard_neg_topk), l))
        pred_topk = torch.topk(yy, k=k, dim=-1).indices  # [B, T, K]
        gt_idx_expand = gt_idx.unsqueeze(-1).expand_as(pred_topk)
        d_idx = _circular_diff_index(pred_topk, gt_idx_expand, l).to(y_hat.dtype)
        d_deg = d_idx * (360.0 / float(l))
        pred_vals = torch.gather(yy, dim=-1, index=pred_topk)
        gt_vals = torch.gather(gt_spec, dim=-1, index=pred_topk)
        conf_mask = pred_vals > float(hard_neg_conf_thresh)
        hard_mask = (d_deg > float(hard_neg_deg)) & conf_mask
        if torch.any(hard_mask):
            # Penalize only confident false peaks (avoid suppressing all peaks).
            hard_w = hard_mask.to(y_hat.dtype)
            hard_negative = torch.sum(((pred_vals - gt_vals) ** 2) * hard_w) / torch.clamp(torch.sum(hard_w), min=1.0)
            loss = loss + float(hard_neg_weight) * hard_negative

    if y_hat.shape[1] > 1 and smooth_lambda > 0:
        temporal_smooth = torch.mean((y_hat[:, 1:, :, :] - y_hat[:, :-1, :, :]) ** 2)
        loss = loss + float(smooth_lambda) * temporal_smooth

    return {
        "loss": loss,
        "mse": mse,
        "bce": bce,
        "temporal": temporal,
        "sparse_bg": sparse_bg,
        "peak_width": peak_width,
        "circular_consistency": circular_consistency,
        "hard_negative": hard_negative,
        "temporal_smooth": temporal_smooth,
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    mse_loss: nn.Module,
    bce_loss: nn.Module,
    temporal_loss: nn.Module,
    args,
    hard_neg_weight_eff: float,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals = {
        "loss": 0.0,
        "mse": 0.0,
        "bce": 0.0,
        "temporal": 0.0,
        "sparse_bg": 0.0,
        "peak_width": 0.0,
        "circular_consistency": 0.0,
        "hard_negative": 0.0,
        "temporal_smooth": 0.0,
    }
    n_samples = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)  # [B, T, 1, 360]
        y = y.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
        y_raw, _ = model(x)
        y_hat = apply_output_mode(
            y_raw=y_raw,
            x_in=x,
            output_mode=args.output_mode,
            residual_scale=args.residual_scale,
        )
        ls = compute_losses(
            y_hat=y_hat,
            y_gt=y,
            mse_loss=mse_loss,
            bce_loss=bce_loss,
            temporal_loss=temporal_loss,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            loss_mode=args.loss_mode,
            delta=args.delta,
            eta=args.eta,
            target_peak_width_deg=args.target_peak_width_deg,
            zeta=args.zeta,
            hard_neg_enable=bool(args.hard_neg_enable),
            hard_neg_topk=args.hard_neg_topk,
            hard_neg_deg=args.hard_neg_deg,
            hard_neg_weight=hard_neg_weight_eff,
            hard_neg_conf_thresh=args.hard_neg_conf_thresh,
            smooth_lambda=args.smooth_lambda,
        )
        if is_train:
            ls["loss"].backward()
            optimizer.step()

        bs = x.shape[0]
        for k in totals:
            totals[k] += float(ls[k].item()) * bs
        n_samples += bs

    if n_samples == 0:
        return {k: float("nan") for k in totals}
    return {k: totals[k] / n_samples for k in totals}


def main() -> None:
    args = build_argparser().parse_args()
    root = Path(args.root).resolve()
    data_root = (root / args.data_dir).resolve()
    out_root = (root / args.out_dir).resolve()
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dataset_cls, model_registry = import_project_modules(root)
    train_loader, val_loader = build_loaders(
        dataset_cls,
        data_root=data_root,
        seq_len=args.seq_len,
        stride=args.stride,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        args=args,
    )

    device = torch.device(args.device)
    model = model_registry[args.model_name]().to(device)
    if args.init_checkpoint:
        init_ckpt = (root / args.init_checkpoint).resolve() if not Path(args.init_checkpoint).is_absolute() else Path(args.init_checkpoint)
        ck = torch.load(init_ckpt, map_location=device)
        msd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        model.load_state_dict(msd, strict=False)
        print(f"[info] initialized model from checkpoint: {init_ckpt}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6
    )

    mse_loss = nn.MSELoss()
    bce_loss = nn.BCELoss()
    temporal_loss = nn.L1Loss()

    best_val = float("inf")
    bad_epochs = 0
    log_rows = []

    for epoch in range(1, args.epochs + 1):
        if not args.hard_neg_enable:
            hard_neg_weight_eff = 0.0
        else:
            warm = max(0, int(args.hard_neg_warmup_epochs))
            ramp = max(1, int(args.hard_neg_ramp_epochs))
            if epoch <= warm:
                hard_neg_weight_eff = 0.0
            else:
                t = min(1.0, (epoch - warm) / float(ramp))
                hard_neg_weight_eff = float(args.hard_neg_weight) * t

        train_stat = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            mse_loss=mse_loss,
            bce_loss=bce_loss,
            temporal_loss=temporal_loss,
            args=args,
            hard_neg_weight_eff=hard_neg_weight_eff,
        )
        val_stat = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            optimizer=None,
            mse_loss=mse_loss,
            bce_loss=bce_loss,
            temporal_loss=temporal_loss,
            args=args,
            hard_neg_weight_eff=hard_neg_weight_eff,
        )
        scheduler.step(val_stat["loss"])
        lr_now = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_stat["loss"],
            "train_mse": train_stat["mse"],
            "train_bce": train_stat["bce"],
            "train_temporal": train_stat["temporal"],
            "train_sparse_bg": train_stat["sparse_bg"],
            "train_peak_width": train_stat["peak_width"],
            "train_circular_consistency": train_stat["circular_consistency"],
            "train_hard_negative": train_stat["hard_negative"],
            "train_temporal_smooth": train_stat["temporal_smooth"],
            "val_loss": val_stat["loss"],
            "val_mse": val_stat["mse"],
            "val_bce": val_stat["bce"],
            "val_temporal": val_stat["temporal"],
            "val_sparse_bg": val_stat["sparse_bg"],
            "val_peak_width": val_stat["peak_width"],
            "val_circular_consistency": val_stat["circular_consistency"],
            "val_hard_negative": val_stat["hard_negative"],
            "val_temporal_smooth": val_stat["temporal_smooth"],
            "lr": lr_now,
            "hard_neg_weight_eff": hard_neg_weight_eff,
            "model_name": args.model_name,
            "loss_mode": args.loss_mode,
            "output_mode": args.output_mode,
        }
        log_rows.append(row)
        print(
            f"Epoch {epoch:03d} | train={train_stat['loss']:.6f} | "
            f"val={val_stat['loss']:.6f} | lr={lr_now:.2e} | "
            f"model={args.model_name} | loss_mode={args.loss_mode}"
        )

        ckpt_last = ckpt_dir / "last.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_stat["loss"],
                "args": vars(args),
                "model_name": args.model_name,
                "loss_mode": args.loss_mode,
            },
            ckpt_last,
        )

        if val_stat["loss"] < best_val:
            best_val = val_stat["loss"]
            bad_epochs = 0
            ckpt_best = ckpt_dir / "best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_stat["loss"],
                    "args": vars(args),
                    "model_name": args.model_name,
                    "loss_mode": args.loss_mode,
                },
                ckpt_best,
            )
            print(f"  New best model saved: {ckpt_best}")
        else:
            bad_epochs += 1

        if bad_epochs >= args.patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    log_csv = out_root / "train_log.csv"
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    with log_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"Training log saved: {log_csv}")
    print(f"Best validation loss: {best_val:.6f}")


if __name__ == "__main__":
    main()
