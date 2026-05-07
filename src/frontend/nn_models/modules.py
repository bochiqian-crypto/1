"""Building blocks for 1D U-Net + ConvLSTM models."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    """Two-layer Conv-BN-LeakyReLU block."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        negative_slope: float = 0.1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=padding),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock1D(nn.Module):
    """Downsample then process."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.block = ConvBlock1D(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(self.pool(x))


class UpBlock1D(nn.Module):
    """Upsample and fuse with skip connection."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=2, stride=2)
        self.block = ConvBlock1D(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-1] != skip.shape[-1]:
            diff = skip.shape[-1] - x.shape[-1]
            if diff > 0:
                x = nn.functional.pad(x, (0, diff))
            else:
                x = x[..., : skip.shape[-1]]
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class ConvLSTMCell1D(nn.Module):
    """1D ConvLSTM cell preserving spatial structure."""

    def __init__(self, input_ch: int, hidden_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.hidden_ch = hidden_ch
        self.gates = nn.Conv1d(
            input_ch + hidden_ch,
            4 * hidden_ch,
            kernel_size=kernel_size,
            padding=padding,
        )

    def forward(
        self, x: torch.Tensor, h_prev: torch.Tensor, c_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([x, h_prev], dim=1)
        gates = self.gates(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c

    def init_hidden(
        self, batch_size: int, spatial_len: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(batch_size, self.hidden_ch, spatial_len, device=device, dtype=dtype)
        c = torch.zeros(batch_size, self.hidden_ch, spatial_len, device=device, dtype=dtype)
        return h, c


class ConvLSTM1D(nn.Module):
    """Unrolled single-layer ConvLSTM over sequence dimension."""

    def __init__(self, input_ch: int, hidden_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.cell = ConvLSTMCell1D(input_ch=input_ch, hidden_ch=hidden_ch, kernel_size=kernel_size)

    def forward(
        self, x: torch.Tensor, state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # x: [B, T, C, L]
        b, t, _, l = x.shape
        if state is None:
            h, c = self.cell.init_hidden(b, l, x.device, x.dtype)
        else:
            h, c = state

        outputs = []
        for i in range(t):
            h, c = self.cell(x[:, i], h, c)
            outputs.append(h)
        out = torch.stack(outputs, dim=1)
        return out, (h, c)
