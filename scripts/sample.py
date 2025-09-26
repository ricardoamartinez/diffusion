"""Sampling script for MNIST diffusion with text conditioning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.mnist import DigitTokenizer
from src.models.diffusion import DDPM, DiffusionConfig
from src.models.unet import UNet


def load_model(ckpt_path: str | None, device: torch.device) -> DDPM:
    model = UNet()
    diffusion = DDPM(model, DiffusionConfig())
    diffusion.to(device)
    if ckpt_path and Path(ckpt_path).is_file():
        state = torch.load(ckpt_path, map_location=device)
        diffusion.load_state_dict(state)
    diffusion.eval()
    return diffusion


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample digits from a trained MNIST diffusion model")
    parser.add_argument("text", type=str, help="Digit text (zero-nine)")
    parser.add_argument("--output", type=str, default="sample.png")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = DigitTokenizer()
    if args.text not in tokenizer.stoi:
        raise ValueError(f"Unknown digit text '{args.text}'")

    diffusion = load_model(args.checkpoint, device)
    token_idx = tokenizer.stoi[args.text]
    cond_token = tokenizer.encode(token_idx).to(device)
    condition = {
        "token": cond_token.repeat(args.num_samples, 1),
        "label": torch.full((args.num_samples,), token_idx, dtype=torch.long, device=device),
    }

    samples = diffusion.sample(args.num_samples, device, condition)
    samples = (samples.clamp(-1, 1) + 1) * 0.5

    grid = torch.cat([samples[i] for i in range(min(args.num_samples, 16))], dim=-1)
    save_path = Path(args.output)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    import torchvision.utils as vutils

    vutils.save_image(grid, str(save_path))
    print(f"Saved samples to {save_path}")


if __name__ == "__main__":
    main()

