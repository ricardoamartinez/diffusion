# Text-Conditioned MNIST Diffusion

This project implements a Denoising Diffusion Probabilistic Model (DDPM) for MNIST that can be conditioned on digit text prompts ("zero"-"nine").

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
python scripts/train.py --config configs/mnist_diffusion.yaml
```

During training the script logs GIFs of the reverse diffusion trajectory for every digit at each epoch into `logs/epoch_XXX/digit_Y.gif`.

## Sampling

```bash
python scripts/sample.py "three" --checkpoint path/to/checkpoint.pt --output samples/three.png
```

## Project Structure

```
src/
  data/
    mnist.py        # MNIST dataloaders and tokenizer
  models/
    unet.py         # Text-conditioned UNet
    diffusion.py    # DDPM wrapper
  training/
    loop.py         # Training loop
scripts/
  train.py          # Training entry point
  sample.py         # Sampling utility
configs/
  mnist_diffusion.yaml # Default configuration
```

