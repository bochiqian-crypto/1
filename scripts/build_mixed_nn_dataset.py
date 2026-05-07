"""Build a mixed dataset from real and synthetic NPZ datasets.

This script creates split folders with selected/copy-linked npz files:
- train: real + synthetic (ratio controlled by frame budget)
- val/test: default keep real only (can include synthetic if requested)
"""

from __future__ import annotations

import argparse
import shutil
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np


def list_npz(split_dir: Path) -> List[Path]:
    return sorted(split_dir.glob("*.npz"))


def npz_frames(path: Path) -> int:
    d = np.load(path, allow_pickle=False)
    return int(d["X"].shape[0])


def pick_synth_by_frame_budget(files: List[Path], target_frames: int) -> List[Path]:
    chosen = []
    cur = 0
    for f in files:
        n = npz_frames(f)
        chosen.append(f)
        cur += n
        if cur >= target_frames:
            break
    return chosen


def safe_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        dst.hardlink_to(src)
    except Exception:
        shutil.copy2(src, dst)


def copy_split(files: List[Path], out_split: Path, prefix: str) -> int:
    out_split.mkdir(parents=True, exist_ok=True)
    for f in out_split.glob("*.npz"):
        f.unlink()
    for i, src in enumerate(files):
        dst = out_split / f"{prefix}_{i:04d}_{src.name}"
        safe_link_or_copy(src, dst)
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mix real and pyroom synthetic dataset splits.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--real_dir", type=str, default="data/nn_dataset_e03")
    parser.add_argument("--synth_dir", type=str, default="data/nn_dataset_pyroom")
    parser.add_argument("--out_dir", type=str, default="data/nn_dataset_mix")
    parser.add_argument(
        "--train_synth_ratio",
        type=float,
        default=0.7,
        help="Synthetic frame budget / real frame budget for train split.",
    )
    parser.add_argument("--include_synth_in_val", action="store_true", default=False)
    parser.add_argument("--include_synth_in_test", action="store_true", default=False)

    parser.add_argument("--room_manifest_json", type=str, default="", help="Optional manifest json to enforce room-domain filtering")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    real_dir = (root / args.real_dir).resolve()
    synth_dir = (root / args.synth_dir).resolve()
    out_dir = (root / args.out_dir).resolve()

    allowed_rooms_by_split = None
    if args.room_manifest_json:
        mj = (root / args.room_manifest_json).resolve()
        with mj.open("r", encoding="utf-8") as f:
            m = json.load(f)
        allowed_rooms_by_split = {}
        for sp in ("train", "val", "test"):
            allowed_rooms_by_split[sp] = set(m.get("splits", {}).get(sp, {}).get("room_ids", []))

    for split in ("train", "val", "test"):
        real_files = list_npz(real_dir / split)
        synth_files = list_npz(synth_dir / split)

        if allowed_rooms_by_split is not None:
            allow = allowed_rooms_by_split.get(split, set())
            if allow:
                def _keep_by_room(files):
                    kept=[]
                    for fp in files:
                        try:
                            d=np.load(fp, allow_pickle=False)
                            rid=str(d["room_id"][0]) if "room_id" in d else ""
                            if rid in allow:
                                kept.append(fp)
                        except Exception:
                            pass
                    return kept
                real_files = _keep_by_room(real_files)
                synth_files = _keep_by_room(synth_files)
        if not real_files:
            raise RuntimeError(f"No real npz files in split: {real_dir / split}")

        if split == "train":
            real_frames = sum(npz_frames(f) for f in real_files)
            target_synth = int(real_frames * max(args.train_synth_ratio, 0.0))
            synth_pick = pick_synth_by_frame_budget(synth_files, target_synth)
            files = real_files + synth_pick
            print(
                f"[train] real_files={len(real_files)}, synth_pick={len(synth_pick)}, "
                f"real_frames={real_frames}, target_synth_frames={target_synth}"
            )
        elif split == "val":
            if args.include_synth_in_val:
                files = real_files + synth_files
            else:
                files = real_files
            print(f"[val] real_files={len(real_files)}, synth_used={len(files)-len(real_files)}")
        else:
            if args.include_synth_in_test:
                files = real_files + synth_files
            else:
                files = real_files
            print(f"[test] real_files={len(real_files)}, synth_used={len(files)-len(real_files)}")

        n = copy_split(files, out_dir / split, prefix=split)
        print(f"  -> wrote {n} files to {out_dir / split}")

    print(f"Done. Mixed dataset root: {out_dir}")


if __name__ == "__main__":
    main()

