"""Visualization utilities for logging diffusion progress."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import imageio
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import ConnectionPatch, FancyArrowPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA


plt.style.use("dark_background")

# Hex colors for dark theme
_BG_COLOR = "#000000"
_GRID_COLOR = "#222222"
_TEXT_COLOR = "#EAEAEA"
_ACCENT_COLOR = "#57B8FF"
_PATH_COLOR = "#8EECF5"
_POINT_COLOR = "#F25F5C"
_MANIFOLD_DOT_COLOR = "#7F7F7F"


@dataclass
class DigitManifold:
    coords: np.ndarray  # (num_samples, 2)
    mean: np.ndarray  # (latent_dim,)
    components: np.ndarray  # (2, latent_dim)
    density: np.ndarray  # 2D heatmap (ny, nx)
    extent: tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)


def build_digit_manifold(
    dataset: torch.utils.data.Dataset,
    digit: int,
    max_samples: int = 1024,
    seed: int | None = 42,
    bins: int = 150,
    smooth_sigma: float = 2.5,
) -> DigitManifold:
    """Construct a 2D manifold approximation for a target digit using PCA."""

    if hasattr(dataset, "dataset"):
        base_dataset = dataset.dataset
    else:
        base_dataset = dataset

    data = getattr(base_dataset, "data")
    targets = getattr(base_dataset, "targets")
    if data is None or targets is None:
        raise ValueError("Dataset does not expose 'data'/'targets' tensors for manifold building")

    mask = (targets == digit).nonzero(as_tuple=False).squeeze()
    if mask.numel() == 0:
        raise ValueError(f"No samples found for digit {digit}")

    if mask.dim() == 0:
        mask = mask.unsqueeze(0)

    if mask.numel() > max_samples:
        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)
        perm = torch.randperm(mask.numel(), generator=generator)[:max_samples]
        mask = mask[perm]

    images = data[mask].float().view(mask.numel(), -1) / 255.0
    images = images * 2.0 - 1.0
    images_np = images.numpy()

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(images_np).astype(np.float32)
    mean = pca.mean_.astype(np.float32)
    components = pca.components_.astype(np.float32)
    hist, x_edges, y_edges = np.histogram2d(
        coords[:, 0], coords[:, 1], bins=bins, density=True
    )
    density = gaussian_filter(hist.T, sigma=smooth_sigma)
    extent = (x_edges[0], x_edges[-1], y_edges[0], y_edges[-1])

    density = density / (density.max() + 1e-8)

    return DigitManifold(coords=coords, mean=mean, components=components, density=density, extent=extent)


def project_to_manifold(flat_images: torch.Tensor, manifold: DigitManifold) -> np.ndarray:
    """Project flattened images into the precomputed PCA manifold."""

    images_np = flat_images.numpy().astype(np.float32)
    centered = images_np - manifold.mean[None, :]
    coords = centered @ manifold.components.T
    return coords


def _apply_dark_theme(fig: matplotlib.figure.Figure, axes: Sequence[matplotlib.axes.Axes]) -> None:
    fig.patch.set_facecolor(_BG_COLOR)
    for ax in axes:
        ax.set_facecolor(_BG_COLOR)
        for spine in ax.spines.values():
            spine.set_color(_GRID_COLOR)
        ax.tick_params(colors=_TEXT_COLOR)
        ax.title.set_color(_TEXT_COLOR)
        ax.xaxis.label.set_color(_TEXT_COLOR)
        ax.yaxis.label.set_color(_TEXT_COLOR)


def render_diffusion_gif(
    frames: torch.Tensor,
    losses: Sequence[float],
    output_path: Path,
    digit: int | None = None,
    manifold: DigitManifold | None = None,
    fps: int = 10,
) -> None:
    """Render a GIF summarizing diffusion, losses, and manifold trajectory."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames = frames.detach().cpu().float()
    images = (frames + 1) * 0.5
    images = images.clamp(0, 1)

    flat = images.view(images.size(0), images.size(1), -1)[:, 0]

    if manifold is not None:
        coords_traj = project_to_manifold(flat, manifold)
        manifold_coords = manifold.coords
        density = manifold.density
        extent = manifold.extent
    else:
        flat_centered = flat - flat.mean(dim=0, keepdim=True)
        if flat.size(0) >= 2:
            _, _, v = torch.pca_lowrank(flat_centered, q=min(2, flat_centered.size(1)))
            coords_traj = (flat_centered @ v[:, :2]).cpu().numpy()
        else:
            coords_traj = np.zeros((flat.size(0), 2), dtype=np.float32)

        hist, x_edges, y_edges = np.histogram2d(
            coords_traj[:, 0], coords_traj[:, 1], bins=120, density=True
        )
        density = gaussian_filter(hist.T, sigma=2.5)
        density = density / (density.max() + 1e-8)
        extent = (x_edges[0], x_edges[-1], y_edges[0], y_edges[-1])
        manifold_coords = None

    losses_np = np.asarray(list(losses), dtype=np.float32)
    min_loss = float(losses_np.min()) if losses_np.size else 0.0
    max_loss = float(losses_np.max()) if losses_np.size else 1.0
    if max_loss == min_loss:
        max_loss = min_loss + 1e-6

    gif_frames: list[np.ndarray] = []
    num_frames = images.size(0)

    for idx in range(num_frames):
        fig = plt.figure(figsize=(10, 5.5))
        gs = fig.add_gridspec(1, 2, width_ratios=[3.3, 1.2], wspace=0.32)

        ax_traj = fig.add_subplot(gs[0, 0])
        ax_loss = fig.add_subplot(gs[0, 1])
        _apply_dark_theme(fig, [ax_traj, ax_loss])

        im = ax_traj.imshow(
            density,
            extent=extent,
            origin="lower",
            cmap="viridis",
            alpha=0.92,
        )
        cbar = fig.colorbar(im, ax=ax_traj, fraction=0.046, pad=0.02)
        cbar.set_label("image likelihood", color=_TEXT_COLOR)
        cbar.ax.yaxis.set_tick_params(color=_TEXT_COLOR)
        cbar.outline.set_edgecolor(_GRID_COLOR)
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color=_TEXT_COLOR)

        ax_traj.set_xlim(extent[0], extent[1])
        ax_traj.set_ylim(extent[2], extent[3])
        ax_traj.set_xlabel("image space", labelpad=12)
        ax_traj.set_ylabel("")

        if manifold_coords is not None:
            ax_traj.scatter(
                manifold_coords[:, 0],
                manifold_coords[:, 1],
                s=10,
                color=_MANIFOLD_DOT_COLOR,
                alpha=0.15,
                linewidths=0,
            )

        for start, end in zip(coords_traj[:idx], coords_traj[1 : idx + 1]):
            arrow = FancyArrowPatch(
                posA=(start[0], start[1]),
                posB=(end[0], end[1]),
                arrowstyle="-|>",
                mutation_scale=12,
                color="white",
                linewidth=1.2,
                alpha=0.9,
            )
            ax_traj.add_patch(arrow)

        ax_traj.scatter(
            coords_traj[: idx + 1, 0],
            coords_traj[: idx + 1, 1],
            color="white",
            s=6,
            alpha=0.9,
        )
        ax_traj.scatter(
            coords_traj[idx, 0],
            coords_traj[idx, 1],
            color=_POINT_COLOR,
            s=60,
            linewidths=0.8,
            edgecolors="white",
        )
        ax_traj.scatter(
            coords_traj[0, 0],
            coords_traj[0, 1],
            color=_ACCENT_COLOR,
            s=60,
            linewidths=0.8,
            edgecolors="white",
        )

        end_inset = inset_axes(ax_traj, width="28%", height="28%", loc="upper left", borderpad=1.1)
        end_inset.imshow(images[idx, 0, 0].numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        end_inset.axis("off")
        start_inset = inset_axes(ax_traj, width="24%", height="24%", loc="lower right", borderpad=1.1)
        start_inset.imshow(images[0, 0, 0].numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        start_inset.axis("off")

        fig.add_artist(
            ConnectionPatch(
                xyA=(0.5, 0.5),
                coordsA=start_inset.transAxes,
                xyB=(coords_traj[0, 0], coords_traj[0, 1]),
                coordsB=ax_traj.transData,
                color=_ACCENT_COLOR,
                linewidth=1.2,
                alpha=0.8,
            )
        )
        fig.add_artist(
            ConnectionPatch(
                xyA=(0.5, 0.5),
                coordsA=end_inset.transAxes,
                xyB=(coords_traj[idx, 0], coords_traj[idx, 1]),
                coordsB=ax_traj.transData,
                color=_POINT_COLOR,
                linewidth=1.2,
                alpha=0.8,
            )
        )

        title = f"Digit {digit}" if digit is not None else "Trajectory"
        ax_traj.set_title(title, pad=18)

        ax_loss.plot(losses_np, color=_ACCENT_COLOR, linewidth=1.5)
        ax_loss.set_title("Training Loss (MSE)")
        ax_loss.set_xlabel("Batch")
        ax_loss.set_ylabel("Loss")
        ax_loss.set_ylim(min_loss, max_loss)
        ax_loss.grid(True, color=_GRID_COLOR, alpha=0.3, linestyle="--")
        if losses_np.size:
            ax_loss.set_xlim(0, len(losses_np) - 1)
            highlight_idx = int(round(idx / max(1, num_frames - 1) * (len(losses_np) - 1)))
            ax_loss.axvline(highlight_idx, color=_POINT_COLOR, linestyle="--", alpha=0.6)

        fig.tight_layout()
        fig.canvas.draw()
        buffer = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        image = buffer.reshape(h, w, 4)[..., :3]
        gif_frames.append(image)
        plt.close(fig)

    imageio.mimsave(output_path, gif_frames, fps=fps)

