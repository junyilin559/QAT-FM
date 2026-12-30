"""Encode ImageNet-256 and its horizontal flips into VA-VAE shards."""

import argparse
from pathlib import Path

import torch

from qatfm.config import load_config, save_atomic

from .data import CONFIG
from .vae import WEIGHTS, load_vavae


def center_crop(image):
    """ADM center crop with staged box downsampling."""
    from PIL import Image

    while min(image.size) >= 512:
        image = image.resize(tuple(s // 2 for s in image.size), Image.Resampling.BOX)
    ratio = 256 / min(image.size)
    image = image.resize(tuple(round(s * ratio) for s in image.size), Image.Resampling.BICUBIC)
    x, y = (s // 2 - 128 for s in image.size)
    return image.crop((x, y, x + 256, y + 256))


def encode(loader, args, device):
    from safetensors.torch import save_file

    model = load_vavae(args.vae, device)
    count = 0
    total = torch.zeros(32, dtype=torch.double)
    squares = torch.zeros_like(total)
    accumulated = []
    first = 0
    for x, y in loader:
        x = x.to(device)
        plain, flip = [model.encode(image).sample().float().cpu() for image in (x, x.flip(-1))]
        count += len(x) * plain.shape[-2] * plain.shape[-1]
        total += plain.double().sum((0, 2, 3))
        squares += plain.double().square().sum((0, 2, 3))
        accumulated.append((plain, flip, y))
        first += len(x)
        if len(accumulated) * args.batch_size >= 1024 or first == len(loader.dataset):
            keys = ["latents", "latents_flip", "labels"]
            tensors = [torch.cat(group).contiguous() for group in zip(*accumulated, strict=True)]
            save_file(
                dict(zip(keys, tensors, strict=True)),
                args.output / f"shard_{first:09d}.safetensors",
            )
            accumulated.clear()
            print(f"{first}/{len(loader.dataset)} images", flush=True)
    mean = total / count
    std = (squares / count - mean.square()).clamp_min(1e-12).sqrt()
    stats = {"mean": mean.float().view(1, -1, 1, 1), "std": std.float().view(1, -1, 1, 1)}
    save_atomic(stats, args.output / "latents_stats.pt")


@torch.inference_mode()
def main():
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, default=Path("data/imagenet/train"))
    p.add_argument("--vae", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path, default=Path("data/imagenet256"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    data = load_config(CONFIG)["data"]
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Choose an empty destination for the encoded dataset")
    args.output.mkdir(exist_ok=True, parents=True)
    transform = transforms.Compose(
        [center_crop, transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    )
    dataset = datasets.ImageFolder(args.images, transform=transform)
    if len(dataset.classes) != data["num_classes"]:
        raise ValueError("Check the ImageFolder root and class count")
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    encode(loader, args, device)


if __name__ == "__main__":
    main()
