"""Normalized ImageNet-256 latents with a separate row for each horizontal flip."""

import hashlib
from bisect import bisect_right
from pathlib import Path

import torch
from torch.utils.data import Dataset

CONFIG = Path(__file__).with_name("imagenet256.yaml")


class VAVAEShards:
    """Read the original and encoded-flip tensors from LightningDiT shards."""

    def __init__(self, root):
        from safetensors import safe_open

        self.paths = sorted(root.glob("*.safetensors"))
        if not self.paths:
            raise FileNotFoundError(f"No VA-VAE shards in {root}")
        self.ends = [0]
        for path in self.paths:
            with safe_open(path, framework="pt", device="cpu") as f:
                n = f.get_slice("labels").get_shape()[0]
                for key in ("latents", "latents_flip"):
                    if f.get_slice(key).get_shape()[0] != n:
                        raise ValueError(f"Inconsistent shard length for {path}")
                self.ends.append(self.ends[-1] + n)
        stats = torch.load(root / "latents_stats.pt", weights_only=True, map_location="cpu")
        self.mean = stats["mean"].float().view(-1, 1, 1)
        self.std = stats["std"].float().view(-1, 1, 1).clamp_min(1e-6)

    def __len__(self):
        return self.ends[-1]

    def read(self, idx, flip):
        from safetensors import safe_open

        shard = bisect_right(self.ends, idx) - 1
        pos = idx - self.ends[shard]
        with safe_open(self.paths[shard], framework="pt", device="cpu") as f:
            key = "latents_flip" if flip else "latents"
            z = f.get_slice(key)[pos : pos + 1][0].float()
            label = f.get_slice("labels")[pos : pos + 1].item()
        return (z - self.mean) / self.std, int(label)


class Latents(Dataset):
    def __init__(self, cfg, root):
        self.root = Path(root)
        self.base = VAVAEShards(self.root)
        self.stride = 2 if cfg["data"]["flip"] else 1

    def __len__(self):
        return len(self.base) * self.stride

    def __getitem__(self, row):
        idx, flip = divmod(int(row), self.stride)
        z, label = self.base.read(idx, flip)
        return z, label, row

    def signature(self):
        h = hashlib.sha256(str(("imagenet256", len(self), self.stride)).encode())
        for path in [*self.base.paths, self.root / "latents_stats.pt"]:
            stat = path.stat()
            h.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return h.hexdigest()
