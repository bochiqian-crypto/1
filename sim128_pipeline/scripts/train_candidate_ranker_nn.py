from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier


def normalize(v: np.ndarray) -> np.ndarray:
    mn, mx = float(np.min(v)), float(np.max(v))
    if mx <= mn:
        return np.zeros_like(v)
    return (v - mn) / (mx - mn)


def circ_err(est: float, gt: float) -> float:
    return float(abs(((est - gt + 180.0) % 360.0) - 180.0))


def topk_indices(spec: np.ndarray, k: int, min_dist: int = 4) -> np.ndarray:
    p, _ = find_peaks(spec, distance=min_dist)
    if p.size == 0:
        p = np.array([int(np.argmax(spec))], dtype=np.int64)
    p = p[np.argsort(spec[p])[::-1]]
    return p[: min(k, p.size)]


def hp_topk(pm: np.ndarray, pv: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    avg = normalize(0.5 * pm + 0.5 * pv)
    p, _ = find_peaks(avg, distance=4)
    if p.size == 0:
        p = np.array([int(np.argmax(avg))], dtype=np.int64)
        prom = np.array([0.0], dtype=np.float32)
    else:
        prom = normalize(peak_prominences(avg, p)[0])
    sc = avg[p] + prom
    ord_idx = np.argsort(sc)[::-1]
    p = p[ord_idx]
    prom = prom[ord_idx]
    return p[: min(k, p.size)], prom[: min(k, p.size)]


def agreement(idx: int, pm: np.ndarray, pv: np.ndarray) -> float:
    L = len(pm)
    im, iv = int(np.argmax(pm)), int(np.argmax(pv))
    d1 = min((idx - im) % L, (im - idx) % L)
    d2 = min((idx - iv) % L, (iv - idx) % L)
    return float(np.exp(-(d1 + d2) / 20.0))


def freq_cons(idx: int, pm: np.ndarray, pv: np.ndarray) -> float:
    def ls(p):
        L = len(p)
        vals = []
        for k in [1, 2, 4]:
            ids = [(idx + t) % L for t in range(-k, k + 1)]
            vals.append(float(np.mean(p[ids])))
        vals = np.array(vals)
        vals = vals / (np.max(p) + 1e-8)
        return float(np.mean(vals))
    return 0.5 * ls(pm) + 0.5 * ls(pv)


def band_cbf_from_frame(seg: np.ndarray, fs: int, mic_xy: np.ndarray, az_grid: np.ndarray, c: float, band: tuple[float, float]) -> np.ndarray:
    f1, f2 = band
    nfft = 1 << int(math.ceil(math.log2(max(256, seg.shape[0]))))
    X = np.fft.rfft(seg * np.hanning(seg.shape[0])[:, None], n=nfft, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mk = (freqs >= f1) & (freqs <= f2)
    if np.count_nonzero(mk) < 2:
        mk = freqs > 0
    Xf = X[mk, :]
    ff = freqs[mk]
    m = seg.shape[1]
    R = np.zeros((m, m), dtype=np.complex128)
    for k in range(Xf.shape[0]):
        v = Xf[k, :][:, None]
        R += v @ v.conj().T
    R /= max(1, Xf.shape[0])

    out = np.zeros((az_grid.size,), dtype=np.float64)
    fref = float(np.median(ff)) if ff.size else 1000.0
    for ai, az in enumerate(az_grid):
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0], dtype=np.float64)
        tau = -(mic_xy @ u) / c
        a = np.exp(-1j * 2.0 * np.pi * fref * tau)[:, None]
        out[ai] = np.real((a.conj().T @ R @ a)[0, 0])
    return normalize(out)


def dedup(idxs: list[int], az_grid: np.ndarray, merge_deg: float = 3.0) -> list[int]:
    out = []
    for i in idxs:
        az = float(az_grid[i])
        ok = True
        for j in out:
            d = abs(((az - float(az_grid[j]) + 180.0) % 360.0) - 180.0)
            if d <= merge_deg:
                ok = False
                break
        if ok:
            out.append(i)
    return out


def metrics(gt: np.ndarray, est: np.ndarray) -> dict:
    e = np.abs(((est - gt + 180.0) % 360.0) - 180.0)
    return {
        "MAE": float(np.mean(e)),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "Acc@5": float(np.mean((e <= 5).astype(np.float32))),
        "GrossErr@20": float(np.mean((e > 20).astype(np.float32))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous")
    ap.add_argument("--oracle_csv", type=str, default=r"D:/sim128_results/oracle_union_candidate_cont_rt60.csv")
    ap.add_argument("--out_metrics", type=str, default=r"D:/sim128_results/nn_candidate_ranker_cont_rt60_metrics.csv")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    # gate: only train if union oracle better than old oracle at high rt60
    old_oracle = pd.read_csv(r"D:/sim128_results/oracle_candidate_upper_bound_cont_rt60.csv")
    new_oracle = pd.read_csv(args.oracle_csv)
    gate_old = float(old_oracle[(old_oracle["rt60"] == 1.0) & (old_oracle["K"] == 5)]["oracle_MAE"].iloc[0])
    gate_new = float(new_oracle[(new_oracle["rt60"] == 1.0) & (new_oracle["K"] == 5)]["oracle_MAE"].iloc[0])
    if not (gate_new + 1e-6 < gate_old):
        print("union oracle not better, skip NN training")
        return

    ds = Path(args.data_dir)
    meta = pd.read_csv(ds / "metadata.csv")
    mic = np.load(ds / "array_geometry.npy")

    X_rows = []
    y_rows = []
    grp_rows = []
    rng = np.random.default_rng(args.seed)

    for _, r in meta.iterrows():
        sid = r.sample_id
        rt60 = float(r.rt60)
        feat = np.load(ds / "features" / f"{sid}.npz", allow_pickle=False)
        audio = np.load(ds / "raw_audio" / f"{sid}.npy").T
        az_grid = feat["az_grid_deg"]
        gt = feat["gt_az_deg"]
        valid = feat["valid_frame_mask"].astype(bool)

        centers = np.arange(128, audio.shape[0] - 128, 256, dtype=np.int64)
        fmin, fmax = 200.0, 3000.0
        bands = [(fmin, fmin + (fmax-fmin)/3), (fmin+(fmax-fmin)/3, fmin+2*(fmax-fmin)/3), (fmin+2*(fmax-fmin)/3, fmax)]

        for t in range(feat["P_MUSIC"].shape[0]):
            if not valid[t]:
                continue
            pm = normalize(feat["P_MUSIC"][t])
            pv = normalize(feat["P_MVDR"][t])
            pc = normalize(feat["P_CBF"][t])
            avg = normalize(0.5*pm + 0.5*pv)

            hp_idx, hp_prom = hp_topk(pm, pv, args.k)
            cand = []
            cand += topk_indices(pc, args.k).tolist()
            cand += topk_indices(pm, args.k).tolist()
            cand += topk_indices(pv, args.k).tolist()
            cand += hp_idx.tolist()

            c0 = int(centers[min(t, len(centers)-1)])
            seg = audio[c0-128:c0+128, :]
            for b in bands:
                sb = band_cbf_from_frame(seg, 8000, mic, az_grid, 343.0, b)
                cand += topk_indices(sb, args.k).tolist()

            cand = dedup(cand, az_grid, 3.0)
            if not cand:
                continue

            gt_t = float(gt[t])
            group_id = f"{sid}_{t}"

            for idx in cand:
                az = float(az_grid[idx])
                err = circ_err(az, gt_t)
                y = 1 if err <= 5.0 else 0

                # features: local windows + stats
                w = 2
                ids = [(idx + q) % len(az_grid) for q in range(-w, w+1)]
                feat_vec = []
                feat_vec += pm[ids].tolist()
                feat_vec += pv[ids].tolist()
                feat_vec += pc[ids].tolist()
                feat_vec += [float(avg[idx])]
                # prominence on avg
                pks, _ = find_peaks(avg, distance=4)
                if pks.size == 0:
                    prom_here = 0.0
                else:
                    pr = peak_prominences(avg, pks)[0]
                    prn = normalize(pr)
                    m = {int(p): float(prn[i]) for i, p in enumerate(pks)}
                    prom_here = m.get(int(idx), 0.0)
                feat_vec += [prom_here, agreement(int(idx), pm, pv), freq_cons(int(idx), pm, pv), rt60]

                X_rows.append(feat_vec)
                y_rows.append(y)
                grp_rows.append((group_id, sid, rt60, gt_t, az))

    X = np.asarray(X_rows, dtype=np.float32)
    y = np.asarray(y_rows, dtype=np.int32)
    grp = np.asarray(grp_rows, dtype=object)

    # split by sample id
    sids = np.unique(grp[:, 1])
    rng.shuffle(sids)
    ntr = int(0.8 * len(sids))
    train_sid = set(sids[:ntr])
    tr_mask = np.array([sid in train_sid for sid in grp[:,1]], dtype=bool)

    Xtr, ytr = X[tr_mask], y[tr_mask]
    Xte, yte = X[~tr_mask], y[~tr_mask]
    grp_te = grp[~tr_mask]

    clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', random_state=args.seed, max_iter=200)
    clf.fit(Xtr, ytr)
    pte = clf.predict_proba(Xte)[:,1]
    auc = roc_auc_score(yte, pte) if len(np.unique(yte))>1 else float('nan')

    # ranking eval per frame-group
    df_te = pd.DataFrame({
        'group': grp_te[:,0], 'sid': grp_te[:,1], 'rt60': grp_te[:,2].astype(float),
        'gt': grp_te[:,3].astype(float), 'cand_az': grp_te[:,4].astype(float), 'score': pte
    })
    picks=[]
    for g, dfg in df_te.groupby('group'):
        j=int(np.argmax(dfg['score'].values))
        row=dfg.iloc[j]
        picks.append((float(row['rt60']), float(row['gt']), float(row['cand_az'])))

    picks=np.asarray(picks, dtype=np.float32)
    rows=[]
    for rt in sorted(np.unique(picks[:,0])):
        m = picks[:,0]==rt
        gt_rt = picks[m,1]
        est_rt = picks[m,2]
        mt = metrics(gt_rt, est_rt)
        rows.append({'rt60':float(rt), 'method':'nn_candidate_ranker', **mt})
    rows.append({'rt60':-1.0, 'method':'nn_candidate_ranker', 'MAE':float(np.mean(np.abs(((picks[:,2]-picks[:,1]+180)%360)-180))),
                 'RMSE':float(np.sqrt(np.mean((((picks[:,2]-picks[:,1]+180)%360)-180)**2))),
                 'Acc@5':float(np.mean((np.abs(((picks[:,2]-picks[:,1]+180)%360)-180)<=5).astype(np.float32))),
                 'GrossErr@20':float(np.mean((np.abs(((picks[:,2]-picks[:,1]+180)%360)-180)>20).astype(np.float32)))})

    out = pd.DataFrame(rows)
    out.to_csv(args.out_metrics, index=False)
    print(args.out_metrics)
    print('AUC=',auc)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
