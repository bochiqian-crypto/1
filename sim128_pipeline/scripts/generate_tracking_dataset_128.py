from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parent
if str(THIS) not in sys.path:
    sys.path.insert(0, str(THIS))

from generate_sim_dataset_128 import (
    add_noise,
    build_pairs,
    compute_cps_ipd,
    compute_spatial,
    load_mic_geometry_128,
    make_von_mises_label,
    pink,
)


def gen_traj(n: int, rng: np.random.Generator, mode: str) -> np.ndarray:
    t = np.linspace(0, 1, n)
    if mode == "linear":
        a0 = rng.uniform(-140, 140); a1 = np.clip(a0 + rng.uniform(-100, 100), -179, 179)
        y = a0 + (a1 - a0) * t
    elif mode == "sine":
        c = rng.uniform(-90, 90); amp = rng.uniform(15, 60); f = rng.uniform(0.5, 2.0)
        y = c + amp * np.sin(2 * np.pi * f * t)
    else:
        a0 = rng.uniform(-150, 150); v1 = rng.uniform(-90, 90); v2 = rng.uniform(-90, 90)
        m = max(1, n // 2)
        y = np.zeros((n,)); y[:m] = a0 + v1 * t[:m]; y[m:] = y[m - 1] + v2 * (t[m:] - t[m])
    return np.clip(y, -179, 179).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="paper_rebuild_framework")
    ap.add_argument("--mic_mat", type=str, default=r"D:\shuju\组会汇报\资料\p_mic_new.mat")
    ap.add_argument("--mic_scale", type=float, default=0.001)
    ap.add_argument("--out_dir", type=str, default="data/tracking_dataset_128_v1")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--duration_sec", type=float, default=6.0)
    ap.add_argument("--frame_len", type=int, default=1024)
    ap.add_argument("--hop_len", type=int, default=256)
    ap.add_argument("--freq_low", type=float, default=200.0)
    ap.add_argument("--freq_high", type=float, default=3000.0)
    ap.add_argument("--nfft_feat", type=int, default=512)
    ap.add_argument("--az_bins", type=int, default=360)
    ap.add_argument("--kappa", type=float, default=25.0)
    ap.add_argument("--diagonal_loading", type=float, default=1e-3)
    ap.add_argument("--traj_mode", type=str, default="mixed", choices=["linear", "sine", "piecewise", "mixed"])
    ap.add_argument("--n_train", type=int, default=60)
    ap.add_argument("--n_val", type=int, default=10)
    ap.add_argument("--n_test", type=int, default=10)
    ap.add_argument("--export_legacy_xy", action="store_true", default=False)
    ap.add_argument("--overwrite", action="store_true", default=False)
    args = ap.parse_args()

    root = Path(args.root).resolve(); out = (root / args.out_dir).resolve(); rng = np.random.default_rng(args.seed)
    mic = load_mic_geometry_128(Path(args.mic_mat), scale=args.mic_scale)
    az_grid = np.linspace(-180.0, 180.0, args.az_bins, endpoint=False, dtype=np.float32)
    pairs = build_pairs(mic.shape[0])

    plan = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    manifest = {"config": vars(args), "splits": {}}

    for split, nseq in plan.items():
        sd = out / split; sd.mkdir(parents=True, exist_ok=True)
        if args.overwrite:
            for f in sd.glob("*.npz"):
                f.unlink()
        items = []
        for i in range(nseq):
            seq = f"trk128_{split}_{i:04d}"; rid = f"{split}_room_{i:04d}"
            ns = int(args.duration_sec * args.fs)
            centers = np.arange(args.frame_len // 2, ns - args.frame_len // 2, args.hop_len, dtype=np.int64)
            mode = args.traj_mode if args.traj_mode != "mixed" else str(rng.choice(["linear", "sine", "piecewise"]))
            gt = gen_traj(len(centers), rng, mode)

            # light dynamic proxy: apply per-frame steering delay to a shared source
            base = pink(ns, rng)
            audio = np.zeros((ns, mic.shape[0]), dtype=np.float32)
            c = 343.0
            for k, c0 in enumerate(centers):
                i1 = int(c0 - args.frame_len // 2); i2 = i1 + args.frame_len
                seg = base[i1:i2]
                if seg.shape[0] < args.frame_len:
                    continue
                u = np.array([math.cos(math.radians(float(gt[k]))), math.sin(math.radians(float(gt[k]))), 0.0], dtype=np.float64)
                idx = np.arange(args.frame_len, dtype=np.float64)
                for m in range(mic.shape[0]):
                    ds = float((mic[m] @ u) / c * args.fs)
                    src_idx = np.clip(idx - ds, 0.0, args.frame_len - 1)
                    audio[i1:i2, m] += 0.2 * np.interp(src_idx, idx, seg).astype(np.float32)
            audio = add_noise(audio, snr=float(rng.uniform(-5, 25)), kind="white", rng=rng)

            p_cbf = np.zeros((len(centers), az_grid.size), dtype=np.float32)
            p_mvdr = np.zeros_like(p_cbf); p_music = np.zeros_like(p_cbf)
            RE=[]; IM=[]; IP=[]; fsel=None
            for k, c0 in enumerate(centers):
                i1 = int(c0 - args.frame_len // 2)
                seg = audio[i1:i1 + args.frame_len, :]
                a,b,msp = compute_spatial(seg, args.fs, mic, az_grid, args.freq_low, args.freq_high, c=343.0, dl=args.diagonal_loading)
                p_cbf[k,:]=a; p_mvdr[k,:]=b; p_music[k,:]=msp
                re,im,ip,fb=compute_cps_ipd(seg,args.fs,pairs,args.nfft_feat,args.nfft_feat//2,args.freq_low,args.freq_high)
                RE.append(re); IM.append(im); IP.append(ip)
                if fsel is None: fsel=fb

            y = np.stack([make_von_mises_label(az_grid, float(a), args.kappa) for a in gt], axis=0).astype(np.float32)
            data={
                "P_CBF":p_cbf,"P_MVDR":p_mvdr,"P_MUSIC":p_music,
                "RE_CPS":np.stack(RE,axis=0).astype(np.float32),"IM_CPS":np.stack(IM,axis=0).astype(np.float32),"IPD":np.stack(IP,axis=0).astype(np.float32),
                "gt_az_deg":gt.astype(np.float32),"Y_vonmises":y,
                "az_grid_deg":az_grid.astype(np.float32),"freq_bins_hz":fsel.astype(np.float32),"pair_index":pairs.astype(np.int32),
                "sequence_id":np.array([seq]),"room_id":np.array([rid]),"meta_json":np.array([json.dumps({"traj_mode":mode},ensure_ascii=True)])
            }
            if args.export_legacy_xy:
                data["X"]=p_music[:,None,:].astype(np.float32); data["Y"]=y[:,None,:].astype(np.float32)
            np.savez_compressed(sd / f"{seq}.npz", **data)
            items.append({"sequence_id":seq,"room_id":rid,"frames":int(len(gt)),"traj_mode":mode})
            print(f"[{split}] {seq}: frames={len(gt)} mode={mode}")

        manifest["splits"][split]={"count":len(items),"items":items,"room_ids":[x["room_id"] for x in items]}

    with (out / "manifest.json").open("w",encoding="utf-8") as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
