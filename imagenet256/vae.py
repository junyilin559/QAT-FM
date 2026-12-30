"""VA-VAE f16d32 for ImageNet-256."""

from pathlib import Path

import torch

WEIGHTS = Path("checkpoints/vavae-imagenet256-f16d32-dinov2.pt")


def load_vavae(weights, device):
    from tokenizer.autoencoder import AutoencoderKL

    model = AutoencoderKL(embed_dim=32, ch_mult=(1, 1, 2, 2, 4))
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    state = saved.get("state_dict", saved)
    model.load_state_dict({key: state[key] for key in model.state_dict()})
    return model.to(device).eval().requires_grad_(False)
