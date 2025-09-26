"""Entry point to train MNIST text-conditioned diffusion."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mnist import DataConfig, create_dataloaders
from src.models.diffusion import DDPM, DiffusionConfig
from src.models.unet import UNet
from src.training.loop import TrainingConfig, train


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MNIST text-conditioned diffusion")
    parser.add_argument("--config", type=str, default="configs/mnist_diffusion.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    data_cfg = DataConfig(**config["data"])
    diffusion_cfg = DiffusionConfig(**config["diffusion"])
    model_cfg = config["model"]
    training_cfg = TrainingConfig(**config["training"])

    train_loader, eval_loader = create_dataloaders(data_cfg)

    unet = UNet(
        base_channels=model_cfg.get("base_channels", 64),
        time_emb_dim=model_cfg.get("time_emb_dim", 256),
        cond_dim=model_cfg.get("cond_dim", 10),
    )
    diffusion_model = DDPM(unet, diffusion_cfg)

    history = train(diffusion_model, train_loader, training_cfg, eval_loader)
    print("Training complete. Metrics:")
    for key, value in history.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()

