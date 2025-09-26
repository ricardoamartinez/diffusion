"""Training loop for MNIST diffusion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.models.diffusion import DDPM
from src.training.visualization import (
    DigitManifold,
    build_digit_manifold,
    render_diffusion_gif,
)


@dataclass
class TrainingConfig:
    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    device: str = "cuda"
    ema_decay: float = 0.995
    log_interval: int = 100
    log_dir: str = "logs"
    gif_stride: int = 50


class ExponentialMovingAverage:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.model = model
        self.shadow = [param.detach().clone() for param in model.parameters() if param.requires_grad]

    @torch.no_grad()
    def update(self) -> None:
        for shadow_param, param in zip(self.shadow, self.model.parameters()):
            if not param.requires_grad:
                continue
            shadow_param.mul_(self.decay).add_(param.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def apply_to(self, target_model: torch.nn.Module) -> None:
        idx = 0
        for param in target_model.parameters():
            if not param.requires_grad:
                continue
            param.data.copy_(self.shadow[idx])
            idx += 1


def train(
    model: DDPM,
    train_loader: DataLoader,
    cfg: TrainingConfig,
    eval_loader: DataLoader | None = None,
) -> Dict[str, float]:
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = ExponentialMovingAverage(model, cfg.ema_decay)

    global_step = 0
    best_loss = math.inf
    history: Dict[str, float] = {}

    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    digits = list(range(10))
    dataset = getattr(train_loader, "dataset", None)
    manifolds: Dict[int, DigitManifold | None] = {}
    if dataset is not None:
        for digit in digits:
            try:
                manifolds[digit] = build_digit_manifold(dataset, digit)
            except Exception:
                manifolds[digit] = None
    else:
        manifolds = {digit: None for digit in digits}

    for epoch in range(cfg.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}")
        epoch_losses: list[float] = []
        for images, condition in pbar:
            images = images.to(device)
            condition = {k: v.to(device) for k, v in condition.items()}
            t = model.sample_timesteps(images.size(0), device)

            loss, metrics = model.training_losses(images, t, condition)
            epoch_losses.append(loss.item())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            ema.update()

            global_step += 1
            if global_step % cfg.log_interval == 0:
                history[f"train/mse_{global_step}"] = metrics["mse"].item()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Generate GIF logs per epoch
        model.eval()
        with torch.no_grad():
            epoch_dir = log_dir / f"epoch_{epoch+1:03d}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            for digit in digits:
                cond_token = torch.zeros_like(condition["token"][0])
                cond_token[digit] = 1.0
                cond = {
                    "token": cond_token.unsqueeze(0).to(device),
                    "label": torch.tensor([digit], device=device, dtype=torch.long),
                }
                frames = model.sample_trajectory(1, device, cond, store_every=cfg.gif_stride)
                render_diffusion_gif(
                    frames,
                    epoch_losses,
                    epoch_dir / f"digit_{digit}.gif",
                    digit=digit,
                    manifold=manifolds.get(digit),
                )

        if eval_loader is not None:
            model.eval()
            eval_loss = 0.0
            count = 0
            with torch.no_grad():
                for images, condition in eval_loader:
                    images = images.to(device)
                    condition = {k: v.to(device) for k, v in condition.items()}
                    t = model.sample_timesteps(images.size(0), device)
                    loss, _ = model.training_losses(images, t, condition)
                    eval_loss += loss.item() * images.size(0)
                    count += images.size(0)
            eval_loss /= count
            history[f"eval/loss_epoch_{epoch+1}"] = eval_loss
            if eval_loss < best_loss:
                best_loss = eval_loss

    ema.apply_to(model)
    return history

