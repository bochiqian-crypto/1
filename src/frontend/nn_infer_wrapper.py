"""Inference wrapper for NN-based DOA frontend."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

try:
    from .nn_models import UNet1D, UNetConvLSTM1D
except ImportError:
    from nn_models import UNet1D, UNetConvLSTM1D


def normalize_framewise(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Frame-wise min-max normalization to [0, 1].
    x: [T, 1, L]
    """
    xmin = x.min(axis=2, keepdims=True)
    xmax = x.max(axis=2, keepdims=True)
    return (x - xmin) / np.maximum(xmax - xmin, eps)


def extract_peak_angles_deg(clean_spectrum: np.ndarray) -> np.ndarray:
    """
    clean_spectrum: [T, 1, 360]
    returns: [T] peak angle indices in [0, 359]
    """
    return np.argmax(clean_spectrum[:, 0, :], axis=1).astype(np.float32)


def wrap_deg180(x: np.ndarray | float) -> np.ndarray:
    x_np = np.asarray(x, dtype=np.float64)
    return (x_np + 180.0) % 360.0 - 180.0


def circular_diff_deg(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    return np.abs(wrap_deg180(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def circular_mean_deg(a_deg: float, b_deg: float) -> float:
    ar = np.deg2rad(a_deg)
    br = np.deg2rad(b_deg)
    c = np.cos(ar) + np.cos(br)
    s = np.sin(ar) + np.sin(br)
    return float(wrap_deg180(np.rad2deg(np.arctan2(s, c))))


def soft_decode_circular_deg(
    clean_spectrum: np.ndarray,
    angle_grid_deg: np.ndarray,
    temperature: float,
    local_window_bins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decode angle by circular soft-argmax.
    returns:
      soft_angle_deg: [T]
      conf_peak: [T] max probability
      conf_margin: [T] top1-top2 margin
    """
    spec = np.asarray(clean_spectrum[:, 0, :], dtype=np.float64)
    t, l = spec.shape
    temp = max(float(temperature), 1e-4)
    half = max(1, int(local_window_bins) // 2)
    peak_idx = np.argmax(spec, axis=1)
    ang = np.deg2rad(angle_grid_deg.astype(np.float64))
    soft_angle_deg = np.zeros((t,), dtype=np.float32)
    for k in range(t):
        center = int(peak_idx[k])
        idx = (center + np.arange(-half, half + 1)) % l
        v = spec[k, idx]
        logits = v / temp
        logits = logits - np.max(logits)
        w = np.exp(logits)
        w = w / np.maximum(np.sum(w), 1e-12)
        a = ang[idx]
        mean_c = np.sum(w * np.cos(a))
        mean_s = np.sum(w * np.sin(a))
        soft_angle_deg[k] = float(wrap_deg180(np.rad2deg(np.arctan2(mean_s, mean_c))))

    sorted_spec = np.sort(spec, axis=1)
    conf_peak = sorted_spec[:, -1].astype(np.float32)
    conf_margin = (sorted_spec[:, -1] - sorted_spec[:, -2]).astype(np.float32)
    return soft_angle_deg, conf_peak, conf_margin


def apply_jump_gate(
    angle_deg: np.ndarray,
    conf_peak: np.ndarray,
    conf_margin: np.ndarray,
    jump_threshold_deg: float,
    conf_peak_low: float,
    conf_margin_low: float,
) -> np.ndarray:
    """
    Suppress one-frame spikes when jump is large and confidence is low.
    Strategy:
    - if suspicious and next frame reconnects, replace by circular interpolation(prev, next)
    - otherwise hold previous angle
    """
    out = angle_deg.astype(np.float32).copy()
    n = out.shape[0]
    if n <= 1:
        return out

    jump_thr = float(jump_threshold_deg)
    for k in range(1, n):
        jump = float(circular_diff_deg(out[k], out[k - 1]))
        low_conf = (float(conf_peak[k]) < float(conf_peak_low)) or (
            float(conf_margin[k]) < float(conf_margin_low)
        )
        if jump <= jump_thr or not low_conf:
            continue
        if k < n - 1:
            jump_next_prev = float(circular_diff_deg(out[k + 1], out[k - 1]))
            next_strong = (float(conf_peak[k + 1]) >= float(conf_peak_low)) and (
                float(conf_margin[k + 1]) >= float(conf_margin_low)
            )
            if jump_next_prev <= jump_thr and next_strong:
                out[k] = circular_mean_deg(float(out[k - 1]), float(out[k + 1]))
                continue
        out[k] = out[k - 1]
    return out


@dataclass
class InferenceConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seq_len: int = 16
    decode_mode: str = "soft_local"  # soft_local | hard
    use_gate: bool = True
    decode_temperature: float = 0.15
    decode_local_window_bins: int = 11
    jump_threshold_deg: float = 35.0
    conf_peak_low: float = 0.35
    conf_margin_low: float = 0.03


class NNFrontendInferencer:
    """Loads a trained checkpoint and denoises SRP spectra."""

    def __init__(self, checkpoint: str | Path, cfg: Optional[InferenceConfig] = None) -> None:
        self.cfg = cfg or InferenceConfig()
        self.device = torch.device(self.cfg.device)
        ckpt = torch.load(str(checkpoint), map_location=self.device)
        model_name = str(ckpt.get("model_name", "unet_convlstm")).lower()
        if model_name == "unet_only":
            self.model = UNet1D()
        else:
            self.model = UNetConvLSTM1D()
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.angle_grid_deg = np.linspace(-180.0, 180.0, 360, endpoint=False, dtype=np.float32)
        ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
        self.output_mode = str(ckpt_args.get("output_mode", "direct")).lower()
        self.residual_scale = float(ckpt_args.get("residual_scale", 0.35))

    @torch.no_grad()
    def infer_sequence_with_meta(
        self, dirty_spectrum: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        dirty_spectrum: [T, 1, 360]
        returns:
          clean_spectrum: [T, 1, 360]
          angle_deg: [T] soft-decoded + gate-smoothed
          meta: confidence and pre-gate angles
        """
        x = normalize_framewise(dirty_spectrum.astype(np.float32))
        t = x.shape[0]
        chunk = max(1, int(self.cfg.seq_len))
        state = None
        y_chunks = []
        for s in range(0, t, chunk):
            e = min(t, s + chunk)
            x_tensor = torch.from_numpy(x[s:e]).unsqueeze(0).to(self.device)  # [1, Tc, 1, 360]
            y_raw, state = self.model(x_tensor, state=state)
            if self.output_mode == "residual":
                delta = (2.0 * y_raw - 1.0) * self.residual_scale
                y_hat = torch.clamp(x_tensor + delta, 0.0, 1.0)
            else:
                y_hat = y_raw
            y_chunks.append(y_hat.squeeze(0).cpu().numpy())
        y = np.concatenate(y_chunks, axis=0)

        spec = np.asarray(y[:, 0, :], dtype=np.float64)
        sorted_spec = np.sort(spec, axis=1)
        conf_peak = sorted_spec[:, -1].astype(np.float32)
        conf_margin = (sorted_spec[:, -1] - sorted_spec[:, -2]).astype(np.float32)
        peak_deg = extract_peak_angles_deg(y)

        mode = str(self.cfg.decode_mode).lower()
        if mode == "hard":
            angle_pre = self.angle_grid_deg[peak_deg.astype(np.int64)].astype(np.float32)
        else:
            angle_pre, _, _ = soft_decode_circular_deg(
                clean_spectrum=y,
                angle_grid_deg=self.angle_grid_deg,
                temperature=self.cfg.decode_temperature,
                local_window_bins=self.cfg.decode_local_window_bins,
            )

        if bool(self.cfg.use_gate):
            angle_out = apply_jump_gate(
                angle_deg=angle_pre,
                conf_peak=conf_peak,
                conf_margin=conf_margin,
                jump_threshold_deg=self.cfg.jump_threshold_deg,
                conf_peak_low=self.cfg.conf_peak_low,
                conf_margin_low=self.cfg.conf_margin_low,
            )
        else:
            angle_out = angle_pre

        # Circular local variance estimate around decoded angle.
        angle_var_deg2 = np.zeros_like(conf_peak, dtype=np.float32)
        l = spec.shape[1]
        half = max(1, int(self.cfg.decode_local_window_bins) // 2)
        ang_grid = self.angle_grid_deg.astype(np.float64)
        for k in range(spec.shape[0]):
            p = int(np.argmax(spec[k]))
            idx = (p + np.arange(-half, half + 1)) % l
            v = spec[k, idx]
            v = v - np.max(v)
            w = np.exp(v / max(self.cfg.decode_temperature, 1e-4))
            w = w / np.maximum(np.sum(w), 1e-12)
            dif = circular_diff_deg(ang_grid[idx], angle_out[k])
            angle_var_deg2[k] = float(np.sum(w * (dif ** 2)))

        meta = {
            "angle_pre_deg": angle_pre.astype(np.float32),
            "angle_gated_deg": angle_out.astype(np.float32),
            "conf_peak": conf_peak.astype(np.float32),
            "conf_margin": conf_margin.astype(np.float32),
            "peak_deg": peak_deg.astype(np.float32),
            "angle_var_deg2": angle_var_deg2.astype(np.float32),
        }
        return y, angle_out.astype(np.float32), meta

    @torch.no_grad()
    def infer_sequence(self, dirty_spectrum: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        dirty_spectrum: [T, 1, 360]
        returns:
          clean_spectrum: [T, 1, 360]
          angle_deg: [T] (soft-decoded + gate-smoothed)
        """
        y, angle_deg, _ = self.infer_sequence_with_meta(dirty_spectrum)
        return y, angle_deg


def _cli() -> None:
    parser = argparse.ArgumentParser(description="NN frontend inference wrapper.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained .pt checkpoint.")
    parser.add_argument("--input_npz", required=True, help="NPZ with key X: [T,1,360].")
    parser.add_argument("--output_npz", required=True, help="Output NPZ path.")
    parser.add_argument("--device", default=None, help="cpu or cuda.")
    parser.add_argument("--decode_mode", type=str, default="soft_local", help="soft_local or hard")
    parser.add_argument("--use_gate", action="store_true", default=False)
    parser.add_argument("--decode_temperature", type=float, default=0.15)
    parser.add_argument("--decode_local_window_bins", type=int, default=11)
    parser.add_argument("--jump_threshold_deg", type=float, default=35.0)
    parser.add_argument("--conf_peak_low", type=float, default=0.35)
    parser.add_argument("--conf_margin_low", type=float, default=0.03)
    args = parser.parse_args()

    data = np.load(args.input_npz)
    if "X" not in data:
        raise KeyError("input_npz must contain key 'X' with shape [T,1,360].")
    x = data["X"]
    cfg = InferenceConfig(
        device=args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"),
        decode_mode=args.decode_mode,
        use_gate=bool(args.use_gate),
        decode_temperature=args.decode_temperature,
        decode_local_window_bins=args.decode_local_window_bins,
        jump_threshold_deg=args.jump_threshold_deg,
        conf_peak_low=args.conf_peak_low,
        conf_margin_low=args.conf_margin_low,
    )
    inferencer = NNFrontendInferencer(checkpoint=args.checkpoint, cfg=cfg)
    clean, angle_deg, meta = inferencer.infer_sequence_with_meta(x)

    out_path = Path(args.output_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=x.astype(np.float32),
        Y_pred=clean.astype(np.float32),
        angle_deg=angle_deg.astype(np.float32),
        angle_pre_deg=meta["angle_pre_deg"].astype(np.float32),
        peak_deg=meta["peak_deg"].astype(np.float32),
        conf_peak=meta["conf_peak"].astype(np.float32),
        conf_margin=meta["conf_margin"].astype(np.float32),
    )
    print(f"Saved inference output: {out_path}")


if __name__ == "__main__":
    _cli()
