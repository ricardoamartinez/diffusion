"""DDPM style diffusion process."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn


@dataclass
class DiffusionConfig:
    timesteps: int = 1000
    beta_schedule: str = "linear"
    beta_start: float = 1e-4
    beta_end: float = 2e-2


def make_beta_schedule(cfg: DiffusionConfig) -> torch.Tensor:
    if cfg.beta_schedule == "linear":
        return torch.linspace(cfg.beta_start, cfg.beta_end, cfg.timesteps)
    if cfg.beta_schedule == "cosine":
        steps = cfg.timesteps
        x = torch.linspace(0, steps, steps + 1, dtype=torch.float32)
        alphas_cumprod = torch.cos(((x / steps) + 0.008) / 1.008 * torch.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(0.0001, 0.999)
    raise ValueError(f"Unknown beta schedule {cfg.beta_schedule}")


class DDPM(nn.Module):
    def __init__(self, model: nn.Module, cfg: DiffusionConfig) -> None:
        super().__init__()
        self.model = model
        betas = make_beta_schedule(cfg)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        self.timesteps = cfg.timesteps

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.randint(0, self.timesteps, (batch_size,), device=device)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        sqrt_alphas_cumprod = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_alphas_cumprod * x_start + sqrt_one_minus_alphas_cumprod * noise

    def predict_noise(self, x_t: torch.Tensor, t: torch.Tensor, condition: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.model(x_t, t, condition)

    @torch.no_grad()
    def p_sample(self, x: torch.Tensor, t: torch.Tensor, condition: Dict[str, torch.Tensor]) -> torch.Tensor:
        betas_t = self.betas[t][:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        sqrt_recip_alphas_t = (1.0 / torch.sqrt(self.alphas[t]))[:, None, None, None]

        model_mean = sqrt_recip_alphas_t * (
            x - betas_t / sqrt_one_minus_alphas_cumprod_t * self.predict_noise(x, t, condition)
        )

        if (t == 0).all():
            return model_mean
        noise = torch.randn_like(x)
        posterior_variance = self.betas[t][:, None, None, None]
        return model_mean + torch.sqrt(posterior_variance) * noise

    @torch.no_grad()
    def sample(self, batch_size: int, device: torch.device, condition: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = torch.randn(batch_size, 1, 28, 28, device=device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t, condition)
        return x

    @torch.no_grad()
    def sample_trajectory(
        self,
        batch_size: int,
        device: torch.device,
        condition: Dict[str, torch.Tensor],
        store_every: int = 1,
    ) -> torch.Tensor:
        """Return intermediate samples along the reverse diffusion trajectory.

        Args:
            batch_size: Number of samples to generate.
            device: Torch device to run sampling on.
            condition: Conditioning dictionary passed to the model.
            store_every: Interval of steps to store (1 stores every step).

        Returns:
            Tensor of shape (num_frames, batch_size, 1, 28, 28) containing the
            trajectory starting from pure noise to the final denoised samples.
        """

        x = torch.randn(batch_size, 1, 28, 28, device=device)
        frames = [x.detach().cpu()]
        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t, condition)
            if store_every == 1 or i % store_every == 0 or i == 0:
                frames.append(x.detach().cpu())
        return torch.stack(frames)

    def training_losses(
        self, x_start: torch.Tensor, t: torch.Tensor, condition: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        predicted = self.predict_noise(x_noisy, t, condition)
        loss = nn.functional.mse_loss(predicted, noise)
        return loss, {"mse": loss.detach()}

