"""Visualization utilities for logging diffusion progress."""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision.utils as vutils
import imageio


def save_digit_gif_grid(frames: torch.Tensor, output_path: Path) -> None:
    """Save a sequence of diffusion frames as a GIF grid.

    Args:
        frames: Tensor of shape (num_frames, batch, 1, 28, 28)
        output_path: Destination file path ending in .gif
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames = (frames.clamp(-1, 1) + 1) * 0.5
    frames = frames.mul(255).byte()

    images = []
    for frame in frames:
        grid = vutils.make_grid(frame, nrow=frame.size(0), padding=2, normalize=False)
        grid = grid.permute(1, 2, 0).cpu().numpy()
        if grid.shape[-1] == 1:
            grid = grid[..., 0]
        images.append(grid)

    imageio.mimsave(output_path, images, fps=10)

