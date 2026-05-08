# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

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
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "Acc@5": float(np.mean(err <= 5.0)),
        "GrossErr@20": float(np.mean(err > 20.0)),
    }


def assert_metrics_consistency(method: str, rt60: float, m: dict) -> None:
    mae = float(m["MAE"])
    rmse = float(m["RMSE"])
    if mae > 0 and rmse == 0:
        raise RuntimeError(f"Invalid metrics for {method} @ rt60={rt60}: MAE>0 but RMSE=0")
    if rmse + 1e-9 < mae:
        raise RuntimeError(f"Invalid metrics for {method} @ rt60={rt60}: RMSE<MAE")


def stft_multich(audio_mn: np.ndarray, fs: int, nperseg: int = 256, hop: int = 256):
    noverlap = nperseg - hop
    Zm = []
    f = None
    for m in range(audio_mn.shape[0]):
        f, _, Z = stft(audio_mn[m], fs=fs, nperseg=nperseg, noverlap=noverlap, nfft=nperseg, boundary=None, padded=False)
        Zm.append(Z)
    return f, np.stack(Zm, axis=0)


def all_pairs_and_dists(mic_xyz: np.ndarray):
    pairs, dists = [], []
    m = mic_xyz.shape[0]
    for i in range(m):
        for j in range(i + 1, m):
            pairs.append((i, j))
            dists.append(float(np.linalg.norm(mic_xyz[i] - mic_xyz[j])))
    return np.asarray(pairs, dtype=np.int32), np.asarray(dists, dtype=np.float64)


def balanced_pick(indices: np.ndarray, dists: np.ndarray, per_group: int) -> np.ndarray:
    if indices.size == 0:
        return indices
    ds = dists[indices]
    q1, q2 = np.quantile(ds, [1 / 3, 2 / 3])
    g1 = indices[ds <= q1]
    g2 = indices[(ds > q1) & (ds <= q2)]
    g3 = indices[ds > q2]

    def pick(x):
        if x.size <= per_group:
            return x
        step = max(1, x.size // per_group)
        return x[::step][:per_group]

    return np.unique(np.concatenate([pick(g1), pick(g2), pick(g3)]))


def build_subband_pair_sets(mic_xyz: np.ndarray, subbands: list[tuple[float, float]], c: float, eta: float = 0.8, per_group: int = 24):
    pairs, dists = all_pairs_and_dists(mic_xyz)
    out = {}
    for bi, (_, fhi) in enumerate(subbands):
        dmax = eta * c / (2.0 * max(fhi, 1.0))
        valid = np.where(dists < dmax)[0]
        sel = balanced_pick(valid, dists, per_group)
        if sel.size == 0 and valid.size > 0:
            sel = valid[: min(valid.size, per_group)]
        out[bi] = pairs[sel]
    return out


def compute_coherence_msc(X: np.ndarray, pairs: np.ndarray, win_t: int = 1) -> np.ndarray:
    _, F, T = X.shape
    out = np.zeros((F, T), dtype=np.float64)
    if pairs.shape[0] == 0:
        return out
    for t in range(T):
        t0, t1 = max(0, t - win_t), min(T, t + win_t + 1)
        Xw = X[:, :, t0:t1]
        acc = np.zeros((F,), dtype=np.float64)
        for (i, j) in pairs:
            Xi, Xj = Xw[i], Xw[j]
            num = np.abs(np.sum(Xi * np.conj(Xj), axis=1))
            den = np.sqrt(np.sum(np.abs(Xi) ** 2, axis=1) * np.sum(np.abs(Xj) ** 2, axis=1)) + 1e-9
            acc += num / den
        out[:, t] = acc / pairs.shape[0]
    return normalize01(out)


def compute_rank1_ratio(X: np.ndarray, rep_idx: np.ndarray, win_t: int = 1) -> np.ndarray:
    Xs = X[rep_idx]
    _, F, T = Xs.shape
    out = np.zeros((F, T), dtype=np.float64)
    for t in range(T):
        t0, t1 = max(0, t - win_t), min(T, t + win_t + 1)
        for f in range(F):
            A = Xs[:, f, t0:t1]
            R = (A @ A.conj().T) / max(1, A.shape[1])
            lam = np.sort(np.real(np.linalg.eigvalsh(R)))[::-1]
            out[f, t] = float(lam[0] / (np.sum(lam) + 1e-9))
    return normalize01(out)


def make_beta(X: np.ndarray, pairs_for_beta: np.ndarray, beta_min: float, variant: str) -> np.ndarray:
    rep_idx = np.linspace(0, X.shape[0] - 1, 16, dtype=np.int32)
    act = normalize01(np.mean(np.abs(X) ** 2, axis=0))
    coh = compute_coherence_msc(X, pairs_for_beta, win_t=1)
    rk = compute_rank1_ratio(X, rep_idx, win_t=1)
    if variant == "mean":
        b = (act + coh + rk) / 3.0
    elif variant == "coherence":
        b = coh
    elif variant == "beta1":
        b = np.ones_like(act)
    else:
        raise ValueError(variant)
    return np.maximum(beta_min, normalize01(b) if variant != "beta1" else b)


def s_dpw_band(X: np.ndarray, freqs: np.ndarray, az_grid: np.ndarray, mic_xyz: np.ndarray, pairs: np.ndarray, beta: np.ndarray, flo: float, fhi: float, c: float) -> np.ndarray:
    if pairs.shape[0] == 0:
        return np.zeros((az_grid.size,), dtype=np.float64)
    mk = (freqs >= flo) & (freqs <= fhi)
    if np.count_nonzero(mk) == 0:
        return np.zeros((az_grid.size,), dtype=np.float64)
    f = freqs[mk]
    Xb = X[:, mk, :]
    b = beta[mk, :]

    cps = np.zeros((pairs.shape[0], Xb.shape[1], Xb.shape[2]), dtype=np.complex128)
    for p, (i, j) in enumerate(pairs):
        cpx = Xb[i] * np.conj(Xb[j])
        cps[p] = cpx / (np.abs(cpx) + 1e-9)

    d = mic_xyz[pairs[:, 0]] - mic_xyz[pairs[:, 1]]
    out = np.zeros((az_grid.size,), dtype=np.float64)
    for ai, az in enumerate(az_grid):
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
        tau = -(d @ u) / c
        phase = np.exp(-1j * 2.0 * np.pi * f[None, :, None] * tau[:, None, None])
        ll = np.real(cps * np.conj(phase))
        out[ai] = float(np.sum(ll * b[None, :, :]) / (np.sum(b) * pairs.shape[0] + 1e-9))
    return normalize01(out)


def dp_mvdr(X: np.ndarray, freqs: np.ndarray, az_grid: np.ndarray, mic_xyz: np.ndarray, beta: np.ndarray, flo: float, fhi: float, c: float, freq_decim: int = 8) -> np.ndarray:
    mk = (freqs >= flo) & (freqs <= fhi)
    if np.count_nonzero(mk) < 2:
        mk = freqs > 0
    f = freqs[mk][::max(1, freq_decim)]
    Xb = X[:, mk, :][:, ::max(1, freq_decim), :]
    b = beta[mk, :][::max(1, freq_decim), :]

    M = Xb.shape[0]
    out = np.zeros((az_grid.size,), dtype=np.float64)

    # steering per az,f
    tau_m = []
    for az in az_grid:
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
        tau_m.append(-(mic_xyz @ u) / c)
    tau_m = np.asarray(tau_m)

    for fi, fv in enumerate(f):
        Xf = Xb[:, fi, :]
        w = b[fi, :]
        R = np.einsum("t,mt,nt->mn", w, Xf, np.conj(Xf)) / (float(np.sum(w)) + 1e-9)
        dl = 1e-3 * (np.trace(R).real / M + 1e-9)
        R = R + dl * np.eye(M)
        Rinv = np.linalg.pinv(R)
        for ai in range(az_grid.size):
            a = np.exp(-1j * 2.0 * np.pi * fv * tau_m[ai])[:, None]
            out[ai] += 1.0 / max(float(np.real((a.conj().T @ Rinv @ a)[0, 0])), 1e-12)

    return normalize01(out)


def topk_from_spec(spec: np.ndarray, k: int = 12, dist: int = 2) -> np.ndarray:
    p, _ = find_peaks(spec, distance=dist)
    if p.size == 0:
        return np.array([int(np.argmax(spec))], dtype=np.int32)
    ord_idx = np.argsort(spec[p])[::-1]
    return p[ord_idx][: min(k, p.size)]


def dedup_idxs(idxs: list[int], az_grid: np.ndarray, merge_deg: float = 3.0) -> list[int]:
    keep = []
    for idx in idxs:
        a = float(az_grid[idx])
        ok = True
        for j in keep:
            d = abs(((a - float(az_grid[j]) + 180.0) % 360.0) - 180.0)
            if d <= merge_deg:
                ok = False
                break
        if ok:
            keep.append(int(idx))
    return keep


def infer_fs(ds: Path, cli_fs: int | None) -> int:
    if cli_fs is not None:
        return int(cli_fs)
    m = pd.read_csv(ds / "metadata.csv")
    for col in ["fs", "sample_rate", "sample_rate_hz"]:
        if col in m.columns:
            vals = pd.to_numeric(m[col], errors="coerce").dropna().unique()
            if vals.size:
                return int(vals[0])
    raise RuntimeError("Cannot infer fs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous")
    ap.add_argument("--out_main_csv", type=str, default=r"D:/sim128_results/dpmvdr_fs_final_main.csv")
    ap.add_argument("--out_appendix_csv", type=str, default=r"D:/sim128_results/dpmvdr_fs_final_appendix.csv")
    ap.add_argument("--out_config_json", type=str, default=r"D:/sim128_results/dpmvdr_fs_final_config.json")
    ap.add_argument("--out_per_sample_csv", type=str, default=r"D:/sim128_results/dpmvdr_fs_final_per_sample.csv")
    ap.add_argument("--out_per_angle_csv", type=str, default=r"D:/sim128_results/dpmvdr_fs_final_per_angle.csv")
    ap.add_argument("--out_per_seed_csv", type=str, default=r"D:/sim128_results/dpmvdr_fs_final_per_seed.csv")
    ap.add_argument("--out_summary_csv", type=str, default=r"D:/sim128_results/dpmvdr_fs_final_summary.csv")
    ap.add_argument("--fs", type=int, default=8000)
    ap.add_argument("--az_step", type=float, default=1.0)
    ap.add_argument("--freq_decim", type=int, default=8)
    ap.add_argument("--coarse_k", type=int, default=12)
    ap.add_argument("--rt60_values", type=float, nargs="*", default=[0.6, 0.8, 1.0])
    args = ap.parse_args()

    ds = Path(args.data_dir)
    fs = infer_fs(ds, args.fs)
    meta = pd.read_csv(ds / "metadata.csv")
    mic = np.load(ds / "array_geometry.npy")
    if mic.shape == (3, 128):
        mic = mic.T

    subbands = [(200.0, 500.0), (500.0, 900.0), (900.0, 1400.0), (1400.0, 2000.0), (2000.0, 3000.0)]
    pair_sets = build_subband_pair_sets(mic, subbands, float(meta["sound_speed"].iloc[0]), eta=0.8, per_group=24)
    az_grid = np.arange(-180.0, 180.0, args.az_step, dtype=np.float64)

    config = {
        "method_definitions": {
            "ordinary_mvdr": "baseline P_MVDR top1 from existing pipeline",
            "full_segment_mvdr_no_beta": "equal-weight full-segment covariance R_FS",
            "dp_mvdr_with_beta": "beta-weighted full-segment covariance R_DP",
            "dp_mvdr_first_full": "default DP-MVDR top1 (conservative, no forced switch)",
        },
        "fs": fs,
        "az_step": args.az_step,
        "freq_decim": args.freq_decim,
        "rt60_values": args.rt60_values,
    }
    Path(args.out_config_json).write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    main_rows = []
    app_rows = []
    per_sample_rows = []

    rt_set = {round(float(v), 6) for v in args.rt60_values}
    for rt60, md in meta[meta["rt60"].round(6).isin(rt_set)].groupby("rt60"):
        gt = []
        est_music = []
        est_mvdr_top1 = []
        est_v0 = []
        est_sdpw_mean = []
        est_ord_mvdr = []
        est_fs_no_beta = []
        est_dp_mean = []
        est_dp_coh = []
        est_dp_first = []
        est_dpw_current = []

        oracle_best = []

        for _, r in md.iterrows():
            feat = np.load(ds / "features" / f"{r.sample_id}.npz", allow_pickle=False)
            audio = np.load(ds / "raw_audio" / f"{r.sample_id}.npy")
            freqs, Xall = stft_multich(audio, fs=fs)
            valid = feat["valid_frame_mask"].astype(bool)
            gt_t = feat["gt_az_deg"].astype(np.float64)
            T = min(Xall.shape[2], valid.shape[0], gt_t.shape[0])
            v = np.where(valid[:T])[0]
            if v.size == 0:
                continue
            X = Xall[:, :, v]
            gt_az = float(np.median(gt_t[v]))
            c = float(r.sound_speed)

            # old baselines from feature tensors
            az_feat = feat["az_grid_deg"].astype(np.float64)
            pm = normalize01(np.mean(feat["P_MUSIC"][v], axis=0))
            pv = normalize01(np.mean(feat["P_MVDR"][v], axis=0))
            est_music.append(float(az_feat[int(np.argmax(pm))]))
            est_mvdr_top1.append(float(az_feat[int(np.argmax(pv))]))
            avg = normalize01(0.5 * pm + 0.5 * pv)
            pk, _ = find_peaks(avg, distance=4)
            if pk.size == 0:
                est_v0.append(float(az_feat[int(np.argmax(avg))]))
            else:
                pr = peak_prominences(avg, pk)[0]
                est_v0.append(float(az_feat[int(pk[int(np.argmax(avg[pk] + normalize01(pr)))])]))

            beta_pairs = pair_sets[2] if pair_sets[2].shape[0] > 0 else pair_sets[0]
            beta_mean = make_beta(X, beta_pairs, beta_min=0.05, variant="mean")
            beta_coh = make_beta(X, beta_pairs, beta_min=0.05, variant="coherence")
            beta1 = np.ones_like(beta_mean)

            # S_DPW beta_mean (aux)
            sb_specs = []
            for bi, (lo, hi) in enumerate(subbands):
                sb_specs.append(s_dpw_band(X, freqs, az_grid, mic, pair_sets[bi], beta_mean, lo, hi, c))
            sdpw = normalize01(np.mean(np.stack(sb_specs), axis=0))
            est_sdpw_mean.append(float(az_grid[int(np.argmax(sdpw))]))

            # ordinary mvdr (baseline flow proxy from feature top1)
            est_ord_mvdr.append(float(az_feat[int(np.argmax(pv))]))

            # full-segment no-beta and dp-mvdr
            fs_specs = []
            dp_mean_specs = []
            dp_coh_specs = []
            for (lo, hi) in subbands:
                fs_specs.append(dp_mvdr(X, freqs, az_grid, mic, beta1, lo, hi, c, freq_decim=args.freq_decim))
                dp_mean_specs.append(dp_mvdr(X, freqs, az_grid, mic, beta_mean, lo, hi, c, freq_decim=args.freq_decim))
                dp_coh_specs.append(dp_mvdr(X, freqs, az_grid, mic, beta_coh, lo, hi, c, freq_decim=args.freq_decim))

            fs_no_beta = normalize01(np.mean(np.stack(fs_specs), axis=0))
            dp_mean = normalize01(np.mean(np.stack(dp_mean_specs), axis=0))
            dp_coh = normalize01(np.mean(np.stack(dp_coh_specs), axis=0))

            est_fs_no_beta.append(float(az_grid[int(np.argmax(fs_no_beta))]))
            est_dp_mean.append(float(az_grid[int(np.argmax(dp_mean))]))
            est_dp_coh.append(float(az_grid[int(np.argmax(dp_coh))]))

            # DP-MVDR-first full (conservative: default DP-MVDR)
            est_dp_first.append(float(az_grid[int(np.argmax(dp_mean))]))

            # DPW-full current (legacy fused)
            idxs = []
            idxs += topk_from_spec(sdpw, args.coarse_k, dist=2).tolist()
            idxs += topk_from_spec(dp_mean, args.coarse_k, dist=2).tolist()
            idxs = dedup_idxs(idxs, az_grid, merge_deg=3.0)
            if not idxs:
                idxs = [int(np.argmax(dp_mean))]

            prom_peaks, _ = find_peaks(sdpw, distance=2)
            prom = np.zeros_like(sdpw)
            if prom_peaks.size > 0:
                pr = peak_prominences(sdpw, prom_peaks)[0]
                prom[prom_peaks] = normalize01(pr)
            s_n, m_n, p_n = normalize01(sdpw), normalize01(dp_mean), normalize01(prom)
            scores = [(0.5 * m_n[i] + 0.3 * s_n[i] + 0.2 * p_n[i], i) for i in idxs]
            scores.sort(key=lambda x: x[0], reverse=True)
            est_dpw_current.append(float(az_grid[int(scores[0][1])]))

            # oracle coarse (fixed proper stats)
            cand = np.array([float(az_grid[i]) for i in idxs], dtype=np.float64)
            e = circ_diff(cand, np.full_like(cand, gt_az))
            oracle_best.append(float(np.min(e)))

            gt.append(gt_az)
            per_sample_rows.append({
                "sample_id": str(r.sample_id),
                "rt60": float(rt60),
                "seed": int(r.seed) if "seed" in r.index else -1,
                "gt_az_deg": float(gt_az),
                "MUSIC top1": float(est_music[-1]),
                "ordinary MVDR": float(est_ord_mvdr[-1]),
                "v0_hp": float(est_v0[-1]),
                "S_DPW beta_mean": float(est_sdpw_mean[-1]),
                "full-segment MVDR without beta": float(est_fs_no_beta[-1]),
                "DP-MVDR with beta_mean": float(est_dp_mean[-1]),
                "DP-MVDR with beta_coherence": float(est_dp_coh[-1]),
                "DP-MVDR-first full": float(est_dp_first[-1]),
                "DPW-full current": float(est_dpw_current[-1]),
                "coarse-candidate oracle": float(oracle_best[-1]),
            })

        # aggregate rows
        row_defs = [
            ("MUSIC top1", est_music),
            ("MVDR top1", est_mvdr_top1),
            ("v0_hp", est_v0),
            ("S_DPW beta_mean", est_sdpw_mean),
            ("ordinary MVDR", est_ord_mvdr),
            ("full-segment MVDR without beta", est_fs_no_beta),
            ("DP-MVDR with beta_mean", est_dp_mean),
            ("DP-MVDR-first full", est_dp_first),
            ("DPW-full current", est_dpw_current),
        ]

        for name, est in row_defs:
            m = eval_metrics(gt, est)
            assert_metrics_consistency(name, float(rt60), m)
            main_rows.append({"rt60": float(rt60), "method": name, **m})

        # oracle coarse with proper rmse
        oerr = np.asarray(oracle_best, dtype=np.float64)
        m_oracle = {
            "MAE": float(np.mean(oerr)),
            "RMSE": float(np.sqrt(np.mean(oerr**2))),
            "Acc@5": float(np.mean(oerr <= 5.0)),
            "GrossErr@20": float(np.mean(oerr > 20.0)),
        }
        assert_metrics_consistency("oracle coarse", float(rt60), m_oracle)
        main_rows.append({"rt60": float(rt60), "method": "oracle coarse", **m_oracle})

        # appendix: beta_coherence
        m_coh = eval_metrics(gt, est_dp_coh)
        assert_metrics_consistency("DP-MVDR with beta_coherence", float(rt60), m_coh)
        app_rows.append({"rt60": float(rt60), "method": "DP-MVDR with beta_coherence", **m_coh})

    df_main = pd.DataFrame(main_rows).sort_values(["rt60", "method"])
    df_app = pd.DataFrame(app_rows).sort_values(["rt60", "method"])
    df_ps = pd.DataFrame(per_sample_rows)
    df_main.to_csv(args.out_main_csv, index=False)
    df_app.to_csv(args.out_appendix_csv, index=False)

    # Enhanced statistics: per-angle / per-seed / mean±std / median
    if not df_ps.empty:
        methods_for_stats = [
            "MUSIC top1",
            "ordinary MVDR",
            "v0_hp",
            "S_DPW beta_mean",
            "full-segment MVDR without beta",
            "DP-MVDR with beta_mean",
            "DP-MVDR with beta_coherence",
            "DP-MVDR-first full",
            "DPW-full current",
        ]
        long_rows = []
        for _, rr in df_ps.iterrows():
            gt_az = float(rr["gt_az_deg"])
            for mname in methods_for_stats:
                est = float(rr[mname])
                err = float(np.abs(((est - gt_az + 180.0) % 360.0) - 180.0))
                long_rows.append({
                    "sample_id": rr["sample_id"],
                    "rt60": float(rr["rt60"]),
                    "seed": int(rr["seed"]),
                    "gt_az_deg": gt_az,
                    "method": mname,
                    "abs_err_deg": err,
                })
        long_df = pd.DataFrame(long_rows)
        long_df.to_csv(args.out_per_sample_csv, index=False)

        per_angle = long_df.groupby(["rt60", "method", "gt_az_deg"], as_index=False)["abs_err_deg"].mean()
        per_angle = per_angle.rename(columns={"abs_err_deg": "mae_deg"})
        per_angle.to_csv(args.out_per_angle_csv, index=False)

        per_seed = long_df.groupby(["rt60", "method", "seed"], as_index=False)["abs_err_deg"].mean()
        per_seed = per_seed.rename(columns={"abs_err_deg": "mae_deg"})
        per_seed.to_csv(args.out_per_seed_csv, index=False)

        summary = long_df.groupby(["rt60", "method"], as_index=False).agg(
            mae_mean=("abs_err_deg", "mean"),
            mae_std=("abs_err_deg", "std"),
            mae_median=("abs_err_deg", "median"),
            n=("abs_err_deg", "size"),
        )
        summary.to_csv(args.out_summary_csv, index=False)

    print(args.out_main_csv)
    print(df_main.to_string(index=False))
    print(args.out_appendix_csv)
    print(df_app.to_string(index=False))
    if not df_ps.empty:
        print(args.out_per_sample_csv)
        print(args.out_per_angle_csv)
        print(args.out_per_seed_csv)
        print(args.out_summary_csv)
    print(args.out_config_json)


if __name__ == "__main__":
    main()




