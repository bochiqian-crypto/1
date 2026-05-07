from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, stft


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mn, mx = float(np.min(x)), float(np.max(x))
    if mx <= mn:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)


def circ_diff(est: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.abs(((est - gt + 180.0) % 360.0) - 180.0)


def eval_metrics(gt: list[float], est: list[float]) -> dict:
    g = np.asarray(gt, dtype=np.float64)
    e = np.asarray(est, dtype=np.float64)
    err = circ_diff(e, g)
    return {
        "MAE": float(np.mean(err)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Acc@5": float(np.mean(err <= 5.0)),
        "GrossErr@20": float(np.mean(err > 20.0)),
    }


def stft_multich(audio_mn: np.ndarray, fs: int, nperseg: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    noverlap = nperseg - hop
    Zm = []
    f = None
    for m in range(audio_mn.shape[0]):
        f, _, Z = stft(audio_mn[m], fs=fs, nperseg=nperseg, noverlap=noverlap, nfft=nperseg, boundary=None, padded=False)
        Zm.append(Z)
    return f, np.stack(Zm, axis=0)  # [M,F,T]


def all_pairs_and_dists(mic_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = mic_xyz.shape[0]
    pairs = []
    dists = []
    for i in range(m):
        for j in range(i + 1, m):
            pairs.append((i, j))
            dists.append(float(np.linalg.norm(mic_xyz[i] - mic_xyz[j])))
    return np.asarray(pairs, dtype=np.int32), np.asarray(dists, dtype=np.float64)


def balanced_pick(indices: np.ndarray, dists: np.ndarray, per_group: int) -> np.ndarray:
    if indices.size == 0:
        return indices
    ds = dists[indices]
    q1, q2 = np.quantile(ds, [1.0 / 3.0, 2.0 / 3.0])
    s = indices[ds <= q1]
    m = indices[(ds > q1) & (ds <= q2)]
    l = indices[ds > q2]

    def pick(x: np.ndarray) -> np.ndarray:
        if x.size <= per_group:
            return x
        step = max(1, x.size // per_group)
        return x[::step][:per_group]

    out = np.concatenate([pick(s), pick(m), pick(l)])
    return np.unique(out)


def build_subband_pair_sets(
    mic_xyz: np.ndarray,
    subbands: list[tuple[float, float]],
    c: float,
    eta: float,
    per_group: int,
) -> tuple[dict[int, np.ndarray], pd.DataFrame, int]:
    pairs, dists = all_pairs_and_dists(mic_xyz)
    total = pairs.shape[0]
    pair_sets = {}
    stats = []

    for bi, (flo, fhi) in enumerate(subbands):
        dmax = eta * c / (2.0 * max(fhi, 1.0))
        valid = np.where(dists < dmax)[0]
        sel = balanced_pick(valid, dists, per_group)
        if sel.size == 0 and valid.size > 0:
            sel = valid[: min(valid.size, per_group)]
        pair_sets[bi] = pairs[sel]

        if sel.size > 0:
            sd = dists[sel]
            stats.append({
                "band": bi,
                "f_low": flo,
                "f_high": fhi,
                "pair_count": int(sel.size),
                "mean_baseline_m": float(np.mean(sd)),
                "max_baseline_m": float(np.max(sd)),
                "min_baseline_m": float(np.min(sd)),
                "dmax_m": float(dmax),
            })
        else:
            stats.append({
                "band": bi,
                "f_low": flo,
                "f_high": fhi,
                "pair_count": 0,
                "mean_baseline_m": np.nan,
                "max_baseline_m": np.nan,
                "min_baseline_m": np.nan,
                "dmax_m": float(dmax),
            })

    return pair_sets, pd.DataFrame(stats), total


def steering_tau_pairs(mic_xyz: np.ndarray, pairs: np.ndarray, az_deg: float, c: float) -> np.ndarray:
    u = np.array([math.cos(math.radians(az_deg)), math.sin(math.radians(az_deg)), 0.0], dtype=np.float64)
    out = np.zeros((pairs.shape[0],), dtype=np.float64)
    for k, (i, j) in enumerate(pairs):
        out[k] = -float(np.dot(mic_xyz[i] - mic_xyz[j], u)) / c
    return out


def compute_coherence_msc(X: np.ndarray, pairs: np.ndarray, win_t: int = 1) -> np.ndarray:
    # X [M,F,T] -> [F,T]
    _, F, T = X.shape
    out = np.zeros((F, T), dtype=np.float64)
    if pairs.shape[0] == 0:
        return out

    for t in range(T):
        t0, t1 = max(0, t - win_t), min(T, t + win_t + 1)
        Xw = X[:, :, t0:t1]  # [M,F,Tw]
        g = np.zeros((F,), dtype=np.float64)
        for (i, j) in pairs:
            Xi = Xw[i]
            Xj = Xw[j]
            num = np.abs(np.sum(Xi * np.conj(Xj), axis=1))
            den = np.sqrt(np.sum(np.abs(Xi) ** 2, axis=1) * np.sum(np.abs(Xj) ** 2, axis=1)) + 1e-9
            g += num / den
        out[:, t] = g / pairs.shape[0]
    return normalize01(out)


def compute_rank1_ratio(X: np.ndarray, rep_channels: np.ndarray, win_t: int = 1) -> np.ndarray:
    # X [M,F,T] -> [F,T], using representative channels
    Xs = X[rep_channels, :, :]  # [Mr,F,T]
    Mr, F, T = Xs.shape
    out = np.zeros((F, T), dtype=np.float64)
    for t in range(T):
        t0, t1 = max(0, t - win_t), min(T, t + win_t + 1)
        for f in range(F):
            A = Xs[:, f, t0:t1]  # [Mr,Tw]
            R = (A @ A.conj().T) / max(1, A.shape[1])
            lam = np.real(np.linalg.eigvalsh(R))
            lam = np.sort(lam)[::-1]
            denom = float(np.sum(lam)) + 1e-9
            out[f, t] = float(lam[0] / denom)
    return normalize01(out)


def compute_beta_components(X: np.ndarray, pairs_for_beta: np.ndarray, beta_min: float, rep_ch: np.ndarray) -> dict[str, np.ndarray]:
    e = normalize01(np.mean(np.abs(X) ** 2, axis=0))
    g = compute_coherence_msc(X, pairs_for_beta, win_t=1)
    d = compute_rank1_ratio(X, rep_ch, win_t=1)

    full = np.maximum(beta_min, e * g * d)
    return {
        "beta1": np.ones_like(full),
        "activity": np.maximum(beta_min, e),
        "coherence": np.maximum(beta_min, g),
        "rank1": np.maximum(beta_min, d),
        "full": full,
        "components": {"activity": e, "coherence": g, "rank1": d},
    }


def s_dpw_spectrum_band(
    X: np.ndarray,
    freqs: np.ndarray,
    az_grid: np.ndarray,
    mic_xyz: np.ndarray,
    pairs: np.ndarray,
    beta_ft: np.ndarray,
    f_low: float,
    f_high: float,
    c: float,
) -> np.ndarray:
    if pairs.shape[0] == 0:
        return np.zeros((az_grid.size,), dtype=np.float64)

    mk = (freqs >= f_low) & (freqs <= f_high)
    if np.count_nonzero(mk) == 0:
        return np.zeros((az_grid.size,), dtype=np.float64)
    fsel = freqs[mk]
    Xb = X[:, mk, :]  # [M,F,T]
    b = beta_ft[mk, :]

    cps = np.zeros((pairs.shape[0], Xb.shape[1], Xb.shape[2]), dtype=np.complex128)
    for p, (i, j) in enumerate(pairs):
        cij = Xb[i] * np.conj(Xb[j])
        cps[p] = cij / (np.abs(cij) + 1e-9)

    S = np.zeros((az_grid.size,), dtype=np.float64)
    for ai, az in enumerate(az_grid):
        tau = steering_tau_pairs(mic_xyz, pairs, float(az), c)[:, None, None]
        pred = np.exp(-1j * 2.0 * np.pi * fsel[None, :, None] * tau)
        ll = np.real(cps * np.conj(pred))
        S[ai] = float(np.sum(ll * b[None, :, :]) / (np.sum(b) * pairs.shape[0] + 1e-9))
    return normalize01(S)


def s_dpw_spectrum_subband_union(
    X: np.ndarray,
    freqs: np.ndarray,
    az_grid: np.ndarray,
    mic_xyz: np.ndarray,
    pair_sets: dict[int, np.ndarray],
    beta_ft: np.ndarray,
    subbands: list[tuple[float, float]],
    c: float,
) -> np.ndarray:
    ss = []
    for bi, (lo, hi) in enumerate(subbands):
        s = s_dpw_spectrum_band(X, freqs, az_grid, mic_xyz, pair_sets[bi], beta_ft, lo, hi, c)
        ss.append(s)
    return normalize01(np.mean(np.stack(ss, axis=0), axis=0))


def dp_cov_spectra(X: np.ndarray, freqs: np.ndarray, az_grid: np.ndarray, mic_xyz: np.ndarray, beta_ft: np.ndarray, f_low: float, f_high: float, c: float, freq_decim: int = 4) -> tuple[np.ndarray, np.ndarray]:
    mk = (freqs >= f_low) & (freqs <= f_high)
    if np.count_nonzero(mk) < 2:
        mk = freqs > 0
    fsel = freqs[mk][::max(1, freq_decim)]
    Xb = X[:, mk, :][:, ::max(1, freq_decim), :]
    b = beta_ft[mk, :][::max(1, freq_decim), :]

    M = Xb.shape[0]
    Pmvdr = np.zeros((az_grid.size,), dtype=np.float64)
    Pmusic = np.zeros((az_grid.size,), dtype=np.float64)

    for fi, f in enumerate(fsel):
        Xf = Xb[:, fi, :]
        w = b[fi, :]
        R = np.einsum("t,mt,nt->mn", w, Xf, np.conj(Xf)) / (float(np.sum(w)) + 1e-9)
        dl = 1e-3 * (np.trace(R).real / M + 1e-9)
        R = R + dl * np.eye(M)
        Rinv = np.linalg.pinv(R)
        evals, evecs = np.linalg.eigh(R)
        En = evecs[:, : max(1, M - 1)]
        ProjN = En @ En.conj().T

        for ai, az in enumerate(az_grid):
            u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
            tau = -(mic_xyz @ u) / c
            a = np.exp(-1j * 2.0 * np.pi * f * tau)[:, None]
            Pmvdr[ai] += 1.0 / max(float(np.real((a.conj().T @ Rinv @ a)[0, 0])), 1e-12)
            Pmusic[ai] += 1.0 / max(float(np.real((a.conj().T @ ProjN @ a)[0, 0])), 1e-12)

    return normalize01(Pmvdr), normalize01(Pmusic)


def topk_from_spec(spec: np.ndarray, k: int, dist: int = 4) -> np.ndarray:
    p, _ = find_peaks(spec, distance=dist)
    if p.size == 0:
        return np.array([int(np.argmax(spec))], dtype=np.int32)
    ord_idx = np.argsort(spec[p])[::-1]
    return p[ord_idx][: min(k, p.size)]


def dedup_idxs(idxs: list[int], az_grid: np.ndarray, merge_deg: float = 3.0) -> list[int]:
    keep = []
    for idx in idxs:
        az = float(az_grid[idx])
        ok = True
        for j in keep:
            d = abs(((az - float(az_grid[j]) + 180.0) % 360.0) - 180.0)
            if d <= merge_deg:
                ok = False
                break
        if ok:
            keep.append(int(idx))
    return keep


def local_refine(center_az: float, X: np.ndarray, freqs: np.ndarray, mic_xyz: np.ndarray, pairs: np.ndarray, beta_ft: np.ndarray, f_low: float, f_high: float, c: float) -> float:
    grid = np.arange(center_az - 4.0, center_az + 4.0 + 1e-6, 0.5, dtype=np.float64)
    grid = ((grid + 180.0) % 360.0) - 180.0
    s = s_dpw_spectrum_band(X, freqs, grid, mic_xyz, pairs, beta_ft, f_low, f_high, c)
    return float(grid[int(np.argmax(s))])


def infer_fs(data_dir: Path, cli_fs: int | None) -> int:
    if cli_fs is not None:
        return int(cli_fs)

    meta = data_dir / "metadata.csv"
    if meta.exists():
        m = pd.read_csv(meta)
        for col in ["fs", "sample_rate", "sample_rate_hz"]:
            if col in m.columns:
                vals = pd.to_numeric(m[col], errors="coerce").dropna().unique()
                if vals.size:
                    return int(vals[0])

    raise RuntimeError("Cannot determine fs from metadata/config; please pass --fs explicitly.")


def save_debug_plots(debug_dir: Path, az_grid: np.ndarray, s1: np.ndarray, sf: np.ndarray, dpmvdr: np.ndarray, gt: float, pred_full: float, beta_full: np.ndarray) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4))
    plt.plot(az_grid, s1, label="S_DPW(beta=1)")
    plt.axvline(gt, color="g", linestyle="--", label="gt")
    plt.legend(); plt.tight_layout(); plt.savefig(debug_dir / "s_dpw_beta1.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(az_grid, sf, label="S_DPW(beta=full)")
    plt.axvline(gt, color="g", linestyle="--", label="gt")
    plt.legend(); plt.tight_layout(); plt.savefig(debug_dir / "s_dpw_beta_full.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(az_grid, dpmvdr, label="DP-MVDR")
    plt.axvline(gt, color="g", linestyle="--", label="gt")
    plt.axvline(pred_full, color="r", linestyle=":", label="dpw_full")
    plt.legend(); plt.tight_layout(); plt.savefig(debug_dir / "dp_mvdr.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4))
    plt.imshow(beta_full, aspect="auto", origin="lower", cmap="viridis")
    plt.colorbar(); plt.title("beta full heatmap"); plt.tight_layout(); plt.savefig(debug_dir / "beta_heatmap.png", dpi=150); plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(beta_full.flatten(), bins=40)
    plt.title("beta full histogram"); plt.tight_layout(); plt.savefig(debug_dir / "beta_hist.png", dpi=150); plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous")
    ap.add_argument("--out_csv", type=str, default=r"D:/sim128_results/dpw_fs_doa_cont_rt60_metrics.csv")
    ap.add_argument("--out_beta_csv", type=str, default=r"D:/sim128_results/dpw_beta_ablation_cont_rt60.csv")
    ap.add_argument("--out_pair_csv", type=str, default=r"D:/sim128_results/dpw_pair_stats_by_band.csv")
    ap.add_argument("--out_debug_dir", type=str, default=r"D:/sim128_results/dpw_debug_gate")
    ap.add_argument("--fs", type=int, default=None)
    ap.add_argument("--nperseg", type=int, default=256)
    ap.add_argument("--hop", type=int, default=256)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--beta_min", type=float, default=0.05)
    ap.add_argument("--eta", type=float, default=0.8)
    ap.add_argument("--pair_per_group", type=int, default=24)
    ap.add_argument("--freq_decim", type=int, default=4)
    ap.add_argument("--az_step", type=int, default=6)
    ap.add_argument("--rt60_values", type=float, nargs="*", default=[0.6, 0.8, 1.0])
    ap.add_argument("--debug_rt60", type=float, default=1.0)
    ap.add_argument("--debug_gt_abs", type=float, default=60.0)
    ap.add_argument("--debug_only", action="store_true")
    args = ap.parse_args()

    ds = Path(args.data_dir)
    out_csv = Path(args.out_csv)
    out_beta_csv = Path(args.out_beta_csv)
    out_pair_csv = Path(args.out_pair_csv)
    debug_dir = Path(args.out_debug_dir)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fs = infer_fs(ds, args.fs)

    meta = pd.read_csv(ds / "metadata.csv")
    mic_xyz = np.load(ds / "array_geometry.npy")
    if mic_xyz.ndim != 2:
        raise RuntimeError(f"Invalid mic geometry ndim: {mic_xyz.ndim}")
    if mic_xyz.shape == (3, 128):
        mic_xyz = mic_xyz.T
    if mic_xyz.shape[1] != 3:
        raise RuntimeError(f"mic_xyz must be [M,3], got {mic_xyz.shape}")

    if mic_xyz.shape[0] != 128:
        raise RuntimeError(f"mic count must be 128, got {mic_xyz.shape[0]}")

    subbands = [(200.0, 500.0), (500.0, 900.0), (900.0, 1400.0), (1400.0, 2000.0), (2000.0, 3000.0)]
    c_ref = float(meta["sound_speed"].iloc[0])
    pair_sets, pair_stats_df, total_pairs = build_subband_pair_sets(mic_xyz, subbands, c_ref, args.eta, args.pair_per_group)
    pair_stats_df.to_csv(out_pair_csv, index=False)

    # debug sample selection
    rt_mask = np.isclose(meta["rt60"].astype(float).to_numpy(), float(args.debug_rt60))
    gt_mask = np.isclose(np.abs(meta["gt_az_deg"].astype(float).to_numpy()), float(args.debug_gt_abs))
    cand = meta[rt_mask & gt_mask]
    if cand.empty:
        cand = meta[rt_mask]
    if cand.empty:
        raise RuntimeError("No sample found for debug gate")
    dbg_row = cand.iloc[0]

    # common logs
    dbg = {
        "mic_xyz.shape": list(mic_xyz.shape),
        "fs": int(fs),
        "total_pairs": int(total_pairs),
        "pair_per_group": int(args.pair_per_group),
        "selected_pairs_by_band": pair_stats_df[["band", "pair_count"]].to_dict(orient="records"),
    }

    def run_one_sample(r: pd.Series) -> dict:
        sid = r.sample_id
        feat = np.load(ds / "features" / f"{sid}.npz", allow_pickle=False)
        az_grid_full = feat["az_grid_deg"].astype(np.float64)
        az_sel = np.arange(0, az_grid_full.size, max(1, args.az_step), dtype=np.int32)
        az_grid = az_grid_full[az_sel]
        valid = feat["valid_frame_mask"].astype(bool)
        pm_t = feat["P_MUSIC"]
        pv_t = feat["P_MVDR"]
        gt_t = feat["gt_az_deg"].astype(np.float64)

        audio = np.load(ds / "raw_audio" / f"{sid}.npy")
        if audio.shape[0] != 128:
            raise RuntimeError(f"audio must be [128,N], got {audio.shape}")

        freqs, X = stft_multich(audio, fs=fs, nperseg=args.nperseg, hop=args.hop)
        T = min(X.shape[2], pm_t.shape[0], pv_t.shape[0], valid.shape[0])
        v = np.where(valid[:T])[0]
        if v.size == 0:
            raise RuntimeError(f"No valid frames in sample {sid}")

        Xt = X[:, :, v]
        gt = float(np.median(gt_t[v]))
        c = float(r.sound_speed)
        f_low = float(r.f_low)
        f_high = float(r.f_high)

        rep_idx = np.linspace(0, 127, 16, dtype=np.int32)
        beta_pairs = pair_sets[2] if pair_sets[2].shape[0] > 0 else pair_sets[0]
        b_all = compute_beta_components(Xt, beta_pairs, args.beta_min, rep_idx)

        # spectra
        s1 = s_dpw_spectrum_subband_union(Xt, freqs, az_grid, mic_xyz, pair_sets, b_all["beta1"], subbands, c)
        sf = s_dpw_spectrum_subband_union(Xt, freqs, az_grid, mic_xyz, pair_sets, b_all["full"], subbands, c)
        dpmvdr, dpmusic = dp_cov_spectra(Xt, freqs, az_grid, mic_xyz, b_all["full"], f_low, f_high, c, freq_decim=args.freq_decim)

        # baseline from stored features (aggregated valid)
        pm = normalize01(np.mean(pm_t[v], axis=0)[az_sel])
        pv = normalize01(np.mean(pv_t[v], axis=0)[az_sel])

        # candidate union + normalized scoring
        idxs = []
        idxs += topk_from_spec(sf, args.k).tolist()
        idxs += topk_from_spec(dpmvdr, args.k).tolist()
        idxs += topk_from_spec(dpmusic, args.k).tolist()
        for bi, (lo, hi) in enumerate(subbands):
            lo2, hi2 = max(lo, f_low), min(hi, f_high)
            if hi2 - lo2 < 20:
                continue
            sb = s_dpw_spectrum_band(Xt, freqs, az_grid, mic_xyz, pair_sets[bi], b_all["full"], lo2, hi2, c)
            idxs += topk_from_spec(sb, max(2, args.k // 2)).tolist()
        idxs = dedup_idxs(idxs, az_grid)

        prom_peaks, _ = find_peaks(sf, distance=4)
        prom = np.zeros_like(sf)
        if prom_peaks.size > 0:
            pr = peak_prominences(sf, prom_peaks)[0]
            prom[prom_peaks] = normalize01(pr)

        dpmvdr_n = normalize01(dpmvdr)
        sf_n = normalize01(sf)
        prom_n = normalize01(prom)

        rows = []
        for idx in idxs:
            score = 0.5 * dpmvdr_n[idx] + 0.3 * sf_n[idx] + 0.2 * prom_n[idx]
            rows.append({
                "idx": int(idx),
                "az_deg": float(az_grid[idx]),
                "score_total": float(score),
                "score_dpmvdr": float(dpmvdr_n[idx]),
                "score_sdpw": float(sf_n[idx]),
                "score_prom": float(prom_n[idx]),
            })
        cand_df = pd.DataFrame(rows).sort_values("score_total", ascending=False)
        best_idx = int(cand_df.iloc[0]["idx"]) if not cand_df.empty else int(np.argmax(sf_n))
        est_union = float(az_grid[best_idx])

        # refine with mid-band pairs
        refine_pairs = pair_sets[2] if pair_sets[2].shape[0] > 0 else beta_pairs
        est_full = local_refine(est_union, Xt, freqs, mic_xyz, refine_pairs, b_all["full"], f_low, f_high, c)

        beta = b_all["full"]
        beta_stats = {
            "mean": float(np.mean(beta)),
            "std": float(np.std(beta)),
            "min": float(np.min(beta)),
            "max": float(np.max(beta)),
            "min_ratio": float(np.mean(beta <= args.beta_min + 1e-9)),
        }

        # gate conditions
        gate_beta_ok = beta_stats["min_ratio"] < 0.99 and beta_stats["max"] > args.beta_min + 1e-4
        gate_scoring_ok = not cand_df.empty and float(cand_df["score_dpmvdr"].max()) > 0.0
        gate_pass = gate_beta_ok and gate_scoring_ok

        save_debug_plots(debug_dir, az_grid, s1, sf, dpmvdr, gt, est_full, beta)
        cand_df.to_csv(debug_dir / "dpw_full_candidate_ranking.csv", index=False)
        pd.DataFrame([beta_stats]).to_csv(debug_dir / "beta_stats.csv", index=False)

        return {
            "sample_id": sid,
            "gt": gt,
            "est_sdpw_beta1": float(az_grid[int(np.argmax(s1))]),
            "est_sdpw_beta_full": float(az_grid[int(np.argmax(sf))]),
            "est_dp_mvdr": float(az_grid[int(np.argmax(dpmvdr))]),
            "est_dpw_full": est_full,
            "beta_stats": beta_stats,
            "gate_beta_ok": gate_beta_ok,
            "gate_scoring_ok": gate_scoring_ok,
            "gate_pass": gate_pass,
            "mic_audio_check": {
                "mic_xyz_shape": list(mic_xyz.shape),
                "audio_shape": list(audio.shape),
                "fs": fs,
                "total_pairs": total_pairs,
                "selected_pairs_total": int(pair_stats_df["pair_count"].sum()),
            },
        }

    debug_res = run_one_sample(dbg_row)
    debug_dir.mkdir(parents=True, exist_ok=True)
    with open(debug_dir / "debug_gate_summary.json", "w", encoding="utf-8") as f:
        json.dump({"global": dbg, "debug": debug_res}, f, ensure_ascii=False, indent=2)

    print("[debug_gate]", json.dumps(debug_res, ensure_ascii=False))
    if not debug_res["gate_pass"]:
        raise RuntimeError("Debug gate failed: beta collapsed or full scoring does not effectively use DP-MVDR")

    if args.debug_only:
        print("Debug-only mode done.")
        return

    # batch evaluation
    methods = [
        "mvdr_top1", "music_top1", "v0_hp",
        "S_DPW_beta1", "S_DPW_beta_full",
        "DP_MVDR", "DP_MUSIC",
        "DPW_candidate_union", "DPW_FS_DOA_full",
    ]

    rows = []
    beta_rows = []
    rt_set = {round(float(v), 6) for v in args.rt60_values}
    sub_meta = meta[meta["rt60"].round(6).isin(rt_set)].copy()

    for rt60, md in sub_meta.groupby("rt60"):
        gt_map = {k: [] for k in methods}
        est_map = {k: [] for k in methods}
        beta_stats_rows = []

        for _, r in md.iterrows():
            sid = r.sample_id
            feat = np.load(ds / "features" / f"{sid}.npz", allow_pickle=False)
            az_grid_full = feat["az_grid_deg"].astype(np.float64)
            az_sel = np.arange(0, az_grid_full.size, max(1, args.az_step), dtype=np.int32)
            az_grid = az_grid_full[az_sel]
            valid = feat["valid_frame_mask"].astype(bool)
            pm_t = feat["P_MUSIC"]
            pv_t = feat["P_MVDR"]
            gt_t = feat["gt_az_deg"].astype(np.float64)

            audio = np.load(ds / "raw_audio" / f"{sid}.npy")
            freqs, X = stft_multich(audio, fs=fs, nperseg=args.nperseg, hop=args.hop)
            T = min(X.shape[2], pm_t.shape[0], pv_t.shape[0], valid.shape[0])
            v = np.where(valid[:T])[0]
            if v.size == 0:
                continue

            Xt = X[:, :, v]
            gt = float(np.median(gt_t[v]))
            c = float(r.sound_speed)
            f_low = float(r.f_low)
            f_high = float(r.f_high)

            pm = normalize01(np.mean(pm_t[v], axis=0)[az_sel])
            pv = normalize01(np.mean(pv_t[v], axis=0)[az_sel])
            est_map["music_top1"].append(float(az_grid[int(np.argmax(pm))])); gt_map["music_top1"].append(gt)
            est_map["mvdr_top1"].append(float(az_grid[int(np.argmax(pv))])); gt_map["mvdr_top1"].append(gt)

            avg = normalize01(0.5 * pm + 0.5 * pv)
            pk, _ = find_peaks(avg, distance=4)
            if pk.size == 0:
                est_v0 = float(az_grid[int(np.argmax(avg))])
            else:
                pr = peak_prominences(avg, pk)[0]
                est_v0 = float(az_grid[int(pk[int(np.argmax(avg[pk] + normalize01(pr)))])])
            est_map["v0_hp"].append(est_v0); gt_map["v0_hp"].append(gt)

            rep_idx = np.linspace(0, 127, 16, dtype=np.int32)
            beta_pairs = pair_sets[2] if pair_sets[2].shape[0] > 0 else pair_sets[0]
            b_all = compute_beta_components(Xt, beta_pairs, args.beta_min, rep_idx)
            beta = b_all["full"]
            beta_stats_rows.append([np.mean(beta), np.std(beta), np.min(beta), np.max(beta), np.mean(beta <= args.beta_min + 1e-9)])

            s1 = s_dpw_spectrum_subband_union(Xt, freqs, az_grid, mic_xyz, pair_sets, b_all["beta1"], subbands, c)
            sf = s_dpw_spectrum_subband_union(Xt, freqs, az_grid, mic_xyz, pair_sets, b_all["full"], subbands, c)
            est_map["S_DPW_beta1"].append(float(az_grid[int(np.argmax(s1))])); gt_map["S_DPW_beta1"].append(gt)
            est_map["S_DPW_beta_full"].append(float(az_grid[int(np.argmax(sf))])); gt_map["S_DPW_beta_full"].append(gt)

            dpmvdr, dpmusic = dp_cov_spectra(Xt, freqs, az_grid, mic_xyz, b_all["full"], f_low, f_high, c, freq_decim=args.freq_decim)
            est_map["DP_MVDR"].append(float(az_grid[int(np.argmax(dpmvdr))])); gt_map["DP_MVDR"].append(gt)
            est_map["DP_MUSIC"].append(float(az_grid[int(np.argmax(dpmusic))])); gt_map["DP_MUSIC"].append(gt)

            idxs = []
            idxs += topk_from_spec(sf, args.k).tolist()
            idxs += topk_from_spec(dpmvdr, args.k).tolist()
            idxs += topk_from_spec(dpmusic, args.k).tolist()
            for bi, (lo, hi) in enumerate(subbands):
                lo2, hi2 = max(lo, f_low), min(hi, f_high)
                if hi2 - lo2 < 20:
                    continue
                sb = s_dpw_spectrum_band(Xt, freqs, az_grid, mic_xyz, pair_sets[bi], b_all["full"], lo2, hi2, c)
                idxs += topk_from_spec(sb, max(2, args.k // 2)).tolist()
            idxs = dedup_idxs(idxs, az_grid)
            if not idxs:
                idxs = [int(np.argmax(sf))]

            prom_peaks, _ = find_peaks(sf, distance=4)
            prom = np.zeros_like(sf)
            if prom_peaks.size > 0:
                pr = peak_prominences(sf, prom_peaks)[0]
                prom[prom_peaks] = normalize01(pr)

            dpmvdr_n = normalize01(dpmvdr)
            sf_n = normalize01(sf)
            prom_n = normalize01(prom)

            scores = [0.5 * dpmvdr_n[i] + 0.3 * sf_n[i] + 0.2 * prom_n[i] for i in idxs]
            best_idx = int(idxs[int(np.argmax(scores))])
            est_union = float(az_grid[best_idx])
            est_map["DPW_candidate_union"].append(est_union); gt_map["DPW_candidate_union"].append(gt)

            refine_pairs = pair_sets[2] if pair_sets[2].shape[0] > 0 else beta_pairs
            est_full = local_refine(est_union, Xt, freqs, mic_xyz, refine_pairs, b_all["full"], f_low, f_high, c)
            est_map["DPW_FS_DOA_full"].append(est_full); gt_map["DPW_FS_DOA_full"].append(gt)

            for bname in ["beta1", "activity", "coherence", "rank1", "full"]:
                s = s_dpw_spectrum_subband_union(Xt, freqs, az_grid, mic_xyz, pair_sets, b_all[bname], subbands, c)
                est = float(az_grid[int(np.argmax(s))])
                mm = eval_metrics([gt], [est])
                beta_rows.append({"rt60": float(rt60), "sample_id": sid, "beta_variant": bname, **mm})

        for mname in methods:
            if gt_map[mname]:
                rows.append({"rt60": float(rt60), "method": mname, **eval_metrics(gt_map[mname], est_map[mname])})

        if beta_stats_rows:
            arr = np.asarray(beta_stats_rows, dtype=np.float64)
            rows.append({
                "rt60": float(rt60),
                "method": "beta_full_stats",
                "MAE": float(np.mean(arr[:, 0])),
                "RMSE": float(np.mean(arr[:, 1])),
                "Acc@5": float(np.mean(arr[:, 3])),
                "GrossErr@20": float(np.mean(arr[:, 4])),
            })

    out_df = pd.DataFrame(rows).sort_values(["rt60", "method"])
    out_df.to_csv(out_csv, index=False)
    beta_df = pd.DataFrame(beta_rows)
    beta_agg = beta_df.groupby(["rt60", "beta_variant"], as_index=False).agg({"MAE": "mean", "RMSE": "mean", "Acc@5": "mean", "GrossErr@20": "mean"}) if not beta_df.empty else beta_df
    beta_agg.to_csv(out_beta_csv, index=False)

    print(out_csv)
    print(out_df.to_string(index=False))
    print(out_beta_csv)
    print(beta_agg.to_string(index=False))
    print(out_pair_csv)


if __name__ == "__main__":
    main()
