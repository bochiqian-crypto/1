"""Dataset utilities for NN frontend training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class ChunkSpec:
    file_path: Path
    start: int
    end: int


def _load_npz_file(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {"X": data["X"].astype(np.float32), "Y": data["Y"].astype(np.float32)}


class NNSpectrumChunkDataset(Dataset):
    """
    Reads sequence files in split folders and serves fixed-length chunks.

    Each `.npz` file is expected to provide:
    - X: [T_total, 1, 360]
    - Y: [T_total, 1, 360]
    """

    def __init__(
        self,
        split_root: str | Path,
        seq_len: int = 16,
        stride: int = 1,
        cache_in_memory: bool = True,
        specaug_enable: bool = False,
        specaug_prob: float = 0.3,
        specaug_mask_min_bins: int = 10,
        specaug_mask_max_bins: int = 20,
        false_peak_prob: float = 0.3,
        false_peak_sigma_bins: float = 3.0,
        false_peak_amp: float = 0.6,
    ) -> None:
        super().__init__()
        self.split_root = Path(split_root)
        self.seq_len = int(seq_len)
        self.stride = int(stride)
        self.cache_in_memory = bool(cache_in_memory)
        self.specaug_enable = bool(specaug_enable)
        self.specaug_prob = float(specaug_prob)
        self.specaug_mask_min_bins = int(specaug_mask_min_bins)
        self.specaug_mask_max_bins = int(specaug_mask_max_bins)
        self.false_peak_prob = float(false_peak_prob)
        self.false_peak_sigma_bins = float(false_peak_sigma_bins)
        self.false_peak_amp = float(false_peak_amp)

        self.files = sorted(self.split_root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found in: {self.split_root}")

        self.chunks: List[ChunkSpec] = []
        self.cache: Dict[Path, Dict[str, np.ndarray]] = {}
        self._build_index()

    def _maybe_load(self, file_path: Path) -> Dict[str, np.ndarray]:
        if self.cache_in_memory:
            if file_path not in self.cache:
                self.cache[file_path] = _load_npz_file(file_path)
            return self.cache[file_path]
        return _load_npz_file(file_path)

    def _build_index(self) -> None:
        for fpath in self.files:
            data = self._maybe_load(fpath)
            x = data["X"]
            y = data["Y"]
            if x.ndim != 3 or y.ndim != 3:
                raise ValueError(f"Invalid rank in {fpath}. X/Y must be rank-3 [T, C, L].")
            if x.shape != y.shape:
                raise ValueError(f"X/Y shape mismatch in {fpath}: {x.shape} vs {y.shape}")
            t_total = x.shape[0]
            if t_total < self.seq_len:
                continue
            for s in range(0, t_total - self.seq_len + 1, self.stride):
                self.chunks.append(ChunkSpec(file_path=fpath, start=s, end=s + self.seq_len))

        if not self.chunks:
            raise RuntimeError(
                f"No valid chunks built for {self.split_root}. "
                f"Check seq_len={self.seq_len} and dataset lengths."
            )

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int):
        spec = self.chunks[idx]
        data = self._maybe_load(spec.file_path)
        x = data["X"][spec.start : spec.end].copy()  # [T, 1, 360]
        y = data["Y"][spec.start : spec.end]
        if self.specaug_enable and np.random.rand() < self.specaug_prob:
            x = self._apply_specaugment(x, y)
        return torch.from_numpy(x), torch.from_numpy(y)

    def _apply_specaugment(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # x/y: [T, 1, L]
        l_bins = x.shape[2]
        out = x.copy()

        # (1) Random contiguous angular mask ("hole punching")
        wmin = max(1, min(self.specaug_mask_min_bins, l_bins))
        wmax = max(wmin, min(self.specaug_mask_max_bins, l_bins))
        width = np.random.randint(wmin, wmax + 1)
        start = np.random.randint(0, max(1, l_bins - width + 1))
        out[:, 0, start : start + width] = 0.0

        # (2) Random false peak injection at non-GT location
        if np.random.rand() < self.false_peak_prob:
            gt_idx = np.argmax(y[:, 0, :], axis=1)  # [T]
            # pick one center far from median GT to avoid writing on true peak
            gt_med = int(np.median(gt_idx))
            cand = np.arange(l_bins)
            d = np.minimum((cand - gt_med) % l_bins, (gt_med - cand) % l_bins)
            far = cand[d >= max(12, int(0.06 * l_bins))]
            if far.size > 0:
                c = int(np.random.choice(far))
                sigma = max(1.0, self.false_peak_sigma_bins)
                amp = float(np.clip(self.false_peak_amp, 0.0, 1.0))
                g = np.exp(-0.5 * ((np.arange(l_bins) - c) / sigma) ** 2).astype(np.float32)
                g = amp * g
                out[:, 0, :] = np.clip(out[:, 0, :] + g[None, :], 0.0, 1.0)

        return out
