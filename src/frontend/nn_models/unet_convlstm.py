"""U-Net + ConvLSTM model for denoising DOA spatial spectra."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .modules import ConvBlock1D, ConvLSTM1D, DownBlock1D, UpBlock1D


class UNetConvLSTM1D(nn.Module):
    """
    Input:  [B, T, 1, 360]
    Output: [B, T, 1, 360], in [0, 1] after sigmoid.
    """

    def __init__(
        self,
        in_ch: int = 1,
        base_ch: int = 16,
        bottleneck_ch: int = 64,
        convlstm_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.enc1 = ConvBlock1D(in_ch, base_ch)
        self.down1 = DownBlock1D(base_ch, base_ch * 2)
        self.down2 = DownBlock1D(base_ch * 2, bottleneck_ch)

        self.temporal = ConvLSTM1D(input_ch=bottleneck_ch, hidden_ch=convlstm_hidden, kernel_size=3)

        self.bottleneck_proj = nn.Conv1d(convlstm_hidden, bottleneck_ch, kernel_size=1)
        self.up1 = UpBlock1D(in_ch=bottleneck_ch, skip_ch=base_ch * 2, out_ch=base_ch * 2)
        self.up2 = UpBlock1D(in_ch=base_ch * 2, skip_ch=base_ch, out_ch=base_ch)
        self.out_head = nn.Conv1d(base_ch, 1, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def encode_frame(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        return e1, e2, e3

    def decode_frame(self, z: torch.Tensor, e2: torch.Tensor, e1: torch.Tensor) -> torch.Tensor:
        y = self.up1(z, e2)
        y = self.up2(y, e1)
        y = self.out_head(y)
        return self.out_act(y)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # x: [B, T, C, L]
        b, t, c, l = x.shape
        x_reshape = x.reshape(b * t, c, l)
        e1, e2, e3 = self.encode_frame(x_reshape)

        # reshape encoded features back to sequence
        e1_seq = e1.reshape(b, t, e1.shape[1], e1.shape[2])
        e2_seq = e2.reshape(b, t, e2.shape[1], e2.shape[2])
        e3_seq = e3.reshape(b, t, e3.shape[1], e3.shape[2])

        z_seq, new_state = self.temporal(e3_seq, state=state)
        z_flat = z_seq.reshape(b * t, z_seq.shape[2], z_seq.shape[3])
        z_flat = self.bottleneck_proj(z_flat)

        out = self.decode_frame(
            z_flat,
            e2_seq.reshape(b * t, e2_seq.shape[2], e2_seq.shape[3]),
            e1_seq.reshape(b * t, e1_seq.shape[2], e1_seq.shape[3]),
        )
        out = out.reshape(b, t, out.shape[1], out.shape[2])
        return out, new_state
