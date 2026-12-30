"""Two-pass PCA on VA-VAE shards and class-conditional QAT construction."""

import torch
from safetensors import safe_open

from qatfm.config import parser, resolve
from qatfm.prepare import prepare

from .data import CONFIG, Latents


def latent_batches(dataset, device):
    base = dataset.base
    keys = ("latents", "latents_flip")[: dataset.stride]
    for offset, path in zip(base.ends[:-1], base.paths, strict=True):
        with safe_open(path, framework="pt", device="cpu") as shard:
            labels = shard.get_tensor("labels").long().flatten()
            for i in range(0, len(labels), 256):
                y = labels[i : i + 256]
                rows = torch.arange(offset + i, offset + i + len(y)) * dataset.stride
                for flip, key in enumerate(keys):
                    z = shard.get_slice(key)[i : i + len(y)].float()
                    z = (z - base.mean) / base.std
                    yield z.flatten(1).to(device), y, rows + flip


def project_latents(dataset, cfg, args):
    device = args.device
    n, k = len(dataset), cfg["coupling"]["k"]
    d = torch.Size(cfg["data"]["shape"]).numel()
    total = torch.zeros(d, device=device)
    gram = torch.zeros(d, d, device=device)
    for x, _, _ in latent_batches(dataset, device):
        total += x.sum(0)
        gram += x.T @ x

    mean = total / n
    cov = gram / (n - 1) - (n / (n - 1)) * torch.outer(mean, mean)
    cov = 0.5 * (cov + cov.T)
    _, vectors = torch.linalg.eigh(cov.cpu())
    basis = vectors.T.flip(0).contiguous()
    rotation = basis[:k].to(device)
    projected = torch.empty(n, k)
    labels = torch.empty(n, dtype=torch.long)
    for x, y, rows in latent_batches(dataset, device):
        projected[rows] = (x @ rotation.T).cpu()
        labels[rows] = y
    return projected, basis, labels, None


def main():
    args = parser(__doc__, tree=True, workers=False, default_config=CONFIG).parse_args()
    cfg = resolve(args)
    prepare(Latents(cfg, args.data), cfg, args, project_latents)


if __name__ == "__main__":
    main()
