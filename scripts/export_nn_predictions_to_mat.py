"""Run NN inference on split NPZ files and export MATLAB prediction structs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy.io import savemat
from scipy.signal import find_peaks
import torch


def decode_matlab_char(ds: h5py.Dataset) -> str:
    arr = np.array(ds).astype(np.uint16).reshape(-1)
    return "".join(chr(int(c)) for c in arr if c != 0)


def load_index(index_csv: Path) -> List[Dict[str, str]]:
    with index_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_rank(name: str) -> int:
    n = name.lower()
    if "_train" in n:
        return 0
    if "_val" in n:
        return 1
    if "_test" in n:
        return 2
    return 99


def split_start_idx(name: str) -> int:
    n = name.lower()
    if "_train" in n:
        return 0
    if "_val" in n:
        return 1
    if "_test" in n:
        return 2
    return 3


def load_sequence_meta_from_prepared(
    prepared_file: Path,
) -> Tuple[np.ndarray, np.ndarray, int, str, str, str]:
    with h5py.File(prepared_file, "r") as f:
        seq = f["seq"]
        timestamps = np.array(seq["timestamps"]).reshape(-1).astype(np.float64)
        timestamps_audio = np.array(seq["timestamps_audio"]).reshape(-1).astype(np.float64)
        fs = int(np.array(seq["fs"])[0, 0])
        seq_id = decode_matlab_char(seq["meta"]["sequence_id"])
        array_path = decode_matlab_char(seq["meta"]["array_path"])
        source_name = decode_matlab_char(seq["meta"]["source_name"])
    return timestamps, timestamps_audio, fs, seq_id, array_path, source_name


def load_vad_curve(vad_file: Path) -> Optional[np.ndarray]:
    if not vad_file.exists():
        return None
    vals = []
    with vad_file.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i == 0:
                continue  # header
            s = line.strip()
            if not s:
                continue
            try:
                vals.append(float(s))
            except ValueError:
                continue
    if not vals:
        return None
    return np.asarray(vals, dtype=np.float64)


def apply_vad_mask(
    az_rad: np.ndarray, score: np.ndarray, timestamps_audio: np.ndarray, fs: int, vad: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    if vad is None or vad.size == 0:
        return az_rad, score
    out_az = az_rad.copy()
    out_score = score.copy()
    for k in range(out_az.shape[0]):
        sample_idx = int(round(float(timestamps_audio[k]) * fs))
        sample_idx = max(0, min(int(vad.shape[0]) - 1, sample_idx))
        if vad[sample_idx] <= 0:
            out_az[k] = np.nan
            out_score[k] = np.nan
    return out_az, out_score


def wrap_deg180(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return (arr + 180.0) % 360.0 - 180.0


def circ_diff_deg(a_deg: np.ndarray | float, b_deg: np.ndarray | float) -> np.ndarray:
    return np.abs(wrap_deg180(np.asarray(a_deg, dtype=np.float64) - np.asarray(b_deg, dtype=np.float64)))


def _candidate_peak_features(row_spec: np.ndarray, idx: int, bg_hw: int = 12) -> tuple[float, float, float]:
    """
    Compute local peak features on a circular spectrum:
      - height: normalized amplitude at idx
      - prominence: peak minus local median background
      - sharpness: normalized negative second derivative proxy
    Returns each feature in [0, 1].
    """
    l = int(row_spec.shape[0])
    if l <= 2:
        v = float(np.clip(row_spec[idx], 0.0, 1.0))
        return v, v, v
    i = int(idx) % l
    h = float(np.clip(row_spec[i], 0.0, None))
    # local circular neighborhood
    offs = np.arange(-bg_hw, bg_hw + 1, dtype=np.int32)
    ids = (i + offs) % l
    local = np.asarray(row_spec[ids], dtype=np.float64)
    bg = float(np.median(local))
    prom = max(0.0, h - bg)
    # discrete curvature-like sharpness
    im1 = (i - 1) % l
    ip1 = (i + 1) % l
    curv = max(0.0, 2.0 * h - float(row_spec[im1]) - float(row_spec[ip1]))

    # normalize by local dynamic range for robustness
    loc_min = float(np.min(local))
    loc_max = float(np.max(local))
    rng = max(1e-8, loc_max - loc_min)
    h_n = float(np.clip((h - loc_min) / rng, 0.0, 1.0))
    p_n = float(np.clip(prom / rng, 0.0, 1.0))
    c_n = float(np.clip(curv / (2.0 * rng), 0.0, 1.0))
    return h_n, p_n, c_n

def decide_sequence_flip180_to_raw(nn_deg: np.ndarray, raw_spec: np.ndarray, angle_grid_deg: np.ndarray) -> tuple[bool, float, float]:
    if raw_spec.ndim != 2 or raw_spec.shape[0] == 0:
        return False, float("nan"), float("nan")
    raw_idx = np.argmax(raw_spec, axis=1)
    raw_deg = np.asarray(angle_grid_deg[raw_idx], dtype=np.float64)
    n = min(nn_deg.shape[0], raw_deg.shape[0])
    if n <= 0:
        return False, float("nan"), float("nan")
    nn_use = np.asarray(nn_deg[:n], dtype=np.float64)
    raw_use = np.asarray(raw_deg[:n], dtype=np.float64)
    m = np.isfinite(nn_use) & np.isfinite(raw_use)
    if np.sum(m) < 5:
        return False, float("nan"), float("nan")
    d_raw = float(np.mean(circ_diff_deg(nn_use[m], raw_use[m])))
    d_flip = float(np.mean(circ_diff_deg(wrap_deg180(nn_use[m] + 180.0), raw_use[m])))
    return (d_flip < d_raw), d_raw, d_flip


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NN predictions to MATLAB .mat format.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--index_csv", type=str, default="data/index/sequence_index.csv")
    parser.add_argument("--npz_dir", type=str, default="data/nn_dataset")
    parser.add_argument("--checkpoint", type=str, default="results/nn_frontend/checkpoints/best.pt")
    parser.add_argument("--tag", type=str, default="nn_srp")
    parser.add_argument("--subset", type=str, default="dev")
    parser.add_argument("--array_filter", type=str, default="dicit")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--apply_vad", action="store_true", default=False)
    parser.add_argument("--decode_mode", type=str, default="soft_local", help="soft_local or hard")
    parser.add_argument("--use_gate", action="store_true", default=False)
    parser.add_argument("--decode_temperature", type=float, default=0.15)
    parser.add_argument("--decode_local_window_bins", type=int, default=11)
    parser.add_argument("--jump_threshold_deg", type=float, default=35.0)
    parser.add_argument("--conf_peak_low", type=float, default=0.35)
    parser.add_argument("--conf_margin_low", type=float, default=0.03)
    parser.add_argument("--topk_candidates", type=int, default=3)
    parser.add_argument(
        "--hybrid_mode",
        type=str,
        default="raw_top1",
        choices=["off", "raw_top1", "raw_top2"],
        help="Hybrid candidate pool mode: NN-only or NN + injected raw SRP peaks.",
    )
    parser.add_argument(
        "--raw_inject_tolerance_deg",
        type=float,
        default=5.0,
        help="If raw peak is within this circular distance to existing NN candidate, skip injection.",
    )
    parser.add_argument(
        "--raw_inject_score",
        type=float,
        default=0.60,
        help="Fixed confidence score assigned to injected raw candidates.",
    )
    parser.add_argument(
        "--nn_peak_min_distance_bins",
        type=int,
        default=10,
        help="Peak separation (bins) for NN local maxima extraction.",
    )
    parser.add_argument(
        "--physics_sigma_deg",
        type=float,
        default=20.0,
        help="Sigma (deg) for physics agreement score against raw top1 peak.",
    )
    parser.add_argument(
        "--raw_sharp_gamma",
        type=float,
        default=1.0,
        help="Nonlinear sharpening power for raw spectrum before raw-peak injection (e.g., 3~8).",
    )
    parser.add_argument(
        "--canonical_align_to_raw",
        action="store_true",
        default=False,
        help="Unify angle convention by sequence-level 180deg alignment to raw SRP top1.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    index_csv = (root / args.index_csv).resolve()
    npz_dir = (root / args.npz_dir).resolve()
    ckpt = (root / args.checkpoint).resolve()

    import sys

    src_frontend = root / "src" / "frontend"
    if str(src_frontend) not in sys.path:
        sys.path.insert(0, str(src_frontend))
    from nn_infer_wrapper import InferenceConfig, NNFrontendInferencer  # pylint: disable=import-error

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
    inferencer = NNFrontendInferencer(checkpoint=ckpt, cfg=cfg)

    pred_dir = root / "results" / "predictions" / args.tag
    pred_dir.mkdir(parents=True, exist_ok=True)

    rows = load_index(index_csv)
    rows = [r for r in rows if r["split"].lower() == args.subset.lower()]
    if args.array_filter:
        rows = [r for r in rows if args.array_filter.lower() in r["sequence_id"].lower()]

    for row in rows:
        seq_id = row["sequence_id"]
        prepared_file = Path(row["prepared_file"])
        (
            timestamps,
            timestamps_audio,
            fs,
            seq_id_check,
            array_path,
            source_name,
        ) = load_sequence_meta_from_prepared(prepared_file)
        if seq_id != seq_id_check:
            raise ValueError(f"sequence id mismatch: index={seq_id}, prepared={seq_id_check}")

        # Support both canonical naming:
        #   <seq_id>_train.npz
        # and prefixed naming:
        #   train_0000_<seq_id>_train.npz
        parts = list(npz_dir.glob(f"*/{seq_id}_*.npz"))
        if not parts:
            parts = list(npz_dir.glob(f"*/*{seq_id}_*.npz"))
        if not parts:
            parts = list(npz_dir.glob(f"*/*{seq_id}*.npz"))
        parts = sorted(parts, key=lambda p: (split_rank(p.name), p.name))
        if not parts:
            raise FileNotFoundError(f"No split NPZ found for sequence: {seq_id}")

        x_chunks = []
        for part in parts:
            data = np.load(part, allow_pickle=False)
            x = data["X"].astype(np.float32)
            x_chunks.append(x)
        x_full = np.concatenate(x_chunks, axis=0)
        y_pred, az_deg_full, meta = inferencer.infer_sequence_with_meta(x_full)
        spec = np.asarray(y_pred[:, 0, :], dtype=np.float64)  # [T, 360]
        raw_spec = np.asarray(x_full[:, 0, :], dtype=np.float64)  # [T, 360]
        seq_flip180 = False
        seq_raw_deg = float("nan")
        seq_flip_deg = float("nan")
        if args.canonical_align_to_raw:
            seq_flip180, seq_raw_deg, seq_flip_deg = decide_sequence_flip180_to_raw(
                np.asarray(az_deg_full, dtype=np.float64),
                raw_spec,
                np.asarray(inferencer.angle_grid_deg, dtype=np.float64),
            )
            if seq_flip180:
                az_deg_full = wrap_deg180(np.asarray(az_deg_full, dtype=np.float64) + 180.0)
        score_full = meta["conf_peak"].astype(np.float64)
        conf_margin_full = meta["conf_margin"].astype(np.float64)
        var_deg2_full = meta["angle_var_deg2"].astype(np.float64)

        total_frames = az_deg_full.shape[0]
        if total_frames > timestamps.shape[0]:
            raise ValueError(
                f"{seq_id}: frame mismatch, pred={total_frames} > timestamps={timestamps.shape[0]}"
            )
        az_rad_full = np.full((timestamps.shape[0],), np.nan, dtype=np.float64)
        score_pad = np.full((timestamps.shape[0],), np.nan, dtype=np.float64)
        margin_pad = np.full((timestamps.shape[0],), np.nan, dtype=np.float64)
        var_pad = np.full((timestamps.shape[0],), np.nan, dtype=np.float64)
        az_rad_full[:total_frames] = np.deg2rad(az_deg_full.astype(np.float64))
        score_pad[:total_frames] = score_full
        margin_pad[:total_frames] = conf_margin_full
        var_pad[:total_frames] = var_deg2_full
        az_rad = az_rad_full
        score_full = score_pad
        conf_margin_full = margin_pad
        var_deg2_full = var_pad
        if args.apply_vad:
            vad_file = Path(array_path) / f"VAD_source_{source_name}.txt"
            vad = load_vad_curve(vad_file)
            az_rad, score_full = apply_vad_mask(az_rad, score_full, timestamps_audio, fs, vad)
            # Keep companion uncertainty fields consistent with masked frames.
            bad = ~np.isfinite(score_full)
            conf_margin_full = conf_margin_full.copy()
            var_deg2_full = var_deg2_full.copy()
            conf_margin_full[bad] = np.nan
            var_deg2_full[bad] = np.nan

        # Build Top-K candidates from cleaned spectrum (for tracker-side selection).
        k = max(1, int(args.topk_candidates))
        extra = 0
        if args.hybrid_mode == "raw_top1":
            extra = 1
        elif args.hybrid_mode == "raw_top2":
            extra = 2
        cand_w = k + extra
        cand_az = np.full((timestamps.shape[0], cand_w), np.nan, dtype=np.float64)
        cand_score = np.full((timestamps.shape[0], cand_w), np.nan, dtype=np.float64)
        cand_phys = np.full((timestamps.shape[0], cand_w), np.nan, dtype=np.float64)
        raw_top1_az = np.full((timestamps.shape[0], 1), np.nan, dtype=np.float64)
        nn_peak_min_dist = max(1, int(args.nn_peak_min_distance_bins))
        raw_score_fixed = float(np.clip(args.raw_inject_score, 0.0, 1.0))
        tol = max(0.0, float(args.raw_inject_tolerance_deg))
        gamma = max(1.0, float(args.raw_sharp_gamma))

        for t in range(min(total_frames, spec.shape[0])):
            row_nn = spec[t]
            row_raw = raw_spec[t]
            # Fast pseudo-denoising on raw spectrum: suppress sub-peak ratios.
            if gamma > 1.0:
                row_raw = np.power(np.clip(row_raw, 0.0, None), gamma)
            if not np.any(np.isfinite(row_nn)):
                continue

            # 1) NN Top-K (local peaks first, fallback to global sort)
            nn_peaks, _ = find_peaks(row_nn, distance=nn_peak_min_dist)
            if nn_peaks.size > 0:
                peak_scores = row_nn[nn_peaks]
                order = np.argsort(peak_scores)[::-1][:k]
                idx_nn = nn_peaks[order]
            else:
                idx_nn = np.argsort(row_nn)[::-1][:k]
            az_deg_nn = inferencer.angle_grid_deg[idx_nn].astype(np.float64)
            if seq_flip180:
                az_deg_nn = wrap_deg180(az_deg_nn + 180.0)
            sc_nn = row_nn[idx_nn].astype(np.float64)
            sc_nn = sc_nn - np.min(sc_nn)
            if np.max(sc_nn) > 0:
                sc_nn = sc_nn / np.max(sc_nn)

            final_az_deg = list(az_deg_nn.tolist())
            final_sc = list(sc_nn.tolist())

            # 2) Raw peak injection for physical fallback
            if args.hybrid_mode != "off" and np.any(np.isfinite(row_raw)):
                n_raw = 1 if args.hybrid_mode == "raw_top1" else 2
                idx_raw = np.argsort(row_raw)[::-1][:n_raw]
                raw_top1_az[t, 0] = float(np.deg2rad(inferencer.angle_grid_deg[int(idx_raw[0])]))
                for ir in idx_raw:
                    raw_az_deg = float(inferencer.angle_grid_deg[int(ir)])
                    if len(final_az_deg) > 0:
                        dif = circ_diff_deg(np.asarray(final_az_deg), raw_az_deg)
                        is_in = bool(np.any(dif <= tol))
                    else:
                        is_in = False
                    if not is_in:
                        final_az_deg.append(raw_az_deg)
                        final_sc.append(raw_score_fixed)

            # 3) write with bounded width
            if len(final_az_deg) > cand_w:
                final_az_deg = final_az_deg[:cand_w]
                final_sc = final_sc[:cand_w]
            if len(final_az_deg) > 0:
                faz = np.asarray(final_az_deg, dtype=np.float64)
                cand_az[t, : len(final_az_deg)] = np.deg2rad(faz)
                cand_score[t, : len(final_sc)] = np.asarray(final_sc, dtype=np.float64)
                # Physics confidence from peak morphology (no raw-top1 anchoring).
                phys_vals = np.zeros((len(final_az_deg),), dtype=np.float64)
                for j, azd in enumerate(final_az_deg):
                    idx = int(np.argmin(circ_diff_deg(np.asarray(inferencer.angle_grid_deg, dtype=np.float64), float(azd))))
                    h_n, p_n, c_n = _candidate_peak_features(row_nn, idx)
                    # Weighted fusion: prominence + sharpness dominate.
                    phys_vals[j] = float(np.clip(0.25 * h_n + 0.45 * p_n + 0.30 * c_n, 0.0, 1.0))
                cand_phys[t, : len(final_az_deg)] = phys_vals
        pred = {
            "azimuth": az_rad.reshape(-1, 1),
            "elevation": np.zeros((az_rad.shape[0], 1), dtype=np.float64),
            "score": score_full.reshape(-1, 1),
            "conf_peak": score_full.reshape(-1, 1),
            "conf_margin": conf_margin_full.reshape(-1, 1),
            "angle_var_deg2": var_deg2_full.reshape(-1, 1),
            "cand_az": cand_az,
            "cand_score": cand_score,
            "cand_phys": cand_phys,
            "raw_top1_az": raw_top1_az,
            "chosen_cand_idx": np.ones((az_rad.shape[0], 1), dtype=np.float64),
        }
        result = {
            "sequence_id": seq_id,
            "method_name": args.tag,
            "timestamps": timestamps.reshape(-1, 1),
            "pred": pred,
            "config": {
                "frontend": {"source": "nn_frontend", "checkpoint": str(ckpt)},
                "candidate_pool": {
                    "mode": args.hybrid_mode,
                    "topk_nn": int(args.topk_candidates),
                    "raw_inject_tolerance_deg": float(args.raw_inject_tolerance_deg),
                    "raw_inject_score": float(args.raw_inject_score),
                    "nn_peak_min_distance_bins": int(args.nn_peak_min_distance_bins),
                    "raw_sharp_gamma": float(args.raw_sharp_gamma),
                    "canonical_align_to_raw": bool(args.canonical_align_to_raw),
                    "seq_flip180_applied": bool(seq_flip180),
                    "seq_mean_raw_diff_deg": float(seq_raw_deg),
                    "seq_mean_flip_diff_deg": float(seq_flip_deg),
                },
            },
        }

        out_file = pred_dir / f"{seq_id}_{args.tag}.mat"
        savemat(out_file, {"result": result})
        print(f"Saved: {out_file}")

    print(f"Done. Exported tag={args.tag} to {pred_dir}")


if __name__ == "__main__":
    main()
