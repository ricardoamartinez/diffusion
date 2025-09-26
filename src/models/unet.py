"""Simple UNet for MNIST diffusion with digit text conditioning."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    device = timesteps.device
    half_dim = dim // 2
    emb = torch.exp(
        torch.arange(half_dim, device=device, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0)) / (half_dim - 1))
    )
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = nn.functional.pad(emb, (0, 1))
    return emb


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.activation = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        self.cond_mlp = nn.Linear(cond_dim, out_channels)
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.activation(self.norm1(x)))
        time_out = self.time_mlp(time_emb)[:, :, None, None]
        cond_out = self.cond_mlp(cond_emb)[:, :, None, None]
        h = h + time_out + cond_out
        h = self.conv2(self.activation(self.norm2(h)))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, base_channels: int = 64, time_emb_dim: int = 256, cond_dim: int = 10):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.initial = nn.Conv2d(1, base_channels, kernel_size=3, padding=1)

        self.down1 = ResidualBlock(base_channels, base_channels, time_emb_dim, time_emb_dim)
        self.down2 = ResidualBlock(base_channels, base_channels * 2, time_emb_dim, time_emb_dim)
        self.downsample1 = Downsample(base_channels * 2)

        self.mid = ResidualBlock(base_channels * 2, base_channels * 2, time_emb_dim, time_emb_dim)

        self.up1 = ResidualBlock(base_channels * 4, base_channels, time_emb_dim, time_emb_dim)
        self.upsample1 = Upsample(base_channels)
        self.up2 = ResidualBlock(base_channels * 2, base_channels, time_emb_dim, time_emb_dim)

        self.final = nn.Sequential(
            nn.BatchNorm2d(base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1),
        )

        self.time_embedding_dim = time_emb_dim

    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: Dict[str, torch.Tensor]) -> torch.Tensor:
        time_emb = sinusoidal_embedding(t, self.time_embedding_dim)
        time_emb = self.time_mlp(time_emb)

        cond_token = condition["token"].to(x.device)
        cond_emb = self.cond_mlp(cond_token)

        h = self.initial(x)
        h1 = self.down1(h, time_emb, cond_emb)
        h2 = self.down2(h1, time_emb, cond_emb)
        h3 = self.downsample1(h2)

        h_mid = self.mid(h3, time_emb, cond_emb)

        h_up = self.up1(torch.cat([h_mid, h3], dim=1), time_emb, cond_emb)
        h_up = self.upsample1(h_up)
        h_up = self.up2(torch.cat([h_up, h1], dim=1), time_emb, cond_emb)

        return self.final(h_up)

