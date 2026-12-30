"""Deterministic target rows. A flip is a distinct training event."""

import hashlib
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CelebA(Dataset):
    def __init__(self, root, dim=None, split="train"):
        from torchvision import transforms

        self.root = root / "img_align_celeba"
        partition = {"train": "0", "test": "2"}[split]
        records = (root / "list_eval_partition.txt").read_text().splitlines()
        self.files = sorted(name for name, part in map(str.split, records) if part == partition)
        self.conditions = None
        if dim is not None:
            path = root / f"celeba_text_embeddings_{split}.pt"
            vecs = torch.load(path, weights_only=True, map_location="cpu")
            self.files = [name for name in self.files if name in vecs]
            self.conditions = torch.stack([vecs[f].flatten() for f in self.files]).float()
            if self.conditions.shape != (len(self.files), dim):
                raise ValueError("Text embeddings must match text_dim")
        self.transform = transforms.Compose(
            [
                transforms.Resize(64),
                transforms.CenterCrop(64),
                transforms.ToTensor(),
                transforms.Normalize((0.5,) * 3, (0.5,) * 3),
            ]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.root / self.files[i]) as img:
            y = self.conditions[i] if self.conditions is not None else i
            return self.transform(img.convert("RGB")), y


class ImageNet32(Dataset):
    """Official downsampled ImageNet batches. Only load trusted dataset files."""

    def __init__(self, root):
        arrays, targets = [], []
        for path in sorted(root.glob("train_data_batch_*")):
            with path.open("rb") as f:
                batch = pickle.load(f, encoding="latin1")
            arrays.append(batch["data"].reshape(-1, 3, 32, 32))
            targets.extend(batch.get("labels", batch.get("fine_labels")))
        if not arrays:
            raise FileNotFoundError(f"No train_data_batch_* or train/ in {root}")
        self.data = np.concatenate(arrays)
        self.targets = np.asarray(targets, dtype=np.int64) - 1
        if len(self.data) != len(self.targets) or not (
            0 <= self.targets.min() <= self.targets.max() < 1000
        ):
            raise ValueError("Expected one ImageNet label in 1..1000 per image")

    def __getitem__(self, i):
        return torch.from_numpy(self.data[i]).float().div_(127.5).sub_(1), int(self.targets[i])

    def __len__(self):
        return len(self.data)


def image_dataset(cfg, root):
    from torchvision import datasets, transforms

    name = cfg["name"]
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ]
    )
    if name == "cifar10":
        return datasets.CIFAR10(root, train=True, transform=transform, download=False)
    if name == "imagenet32":
        if (root / "train").is_dir():
            return datasets.ImageFolder(root / "train", transform=transform)
        return ImageNet32(root)
    if name == "celeba64":
        return CelebA(root, cfg["text_dim"])
    raise ValueError(f"Unknown dataset {name}")


class Targets(Dataset):
    """Keep the same row numbers when building the tree and training the U-Net."""

    def __init__(self, cfg, root):
        self.root = Path(root)
        self.name = cfg["data"]["name"]
        self.stride = 2 if cfg["data"]["flip"] else 1
        self.base = image_dataset(cfg["data"], self.root)

    def __len__(self):
        return len(self.base) * self.stride

    def __getitem__(self, row):
        idx, flip = divmod(int(row), self.stride)
        x, y = self.base[idx]
        return (x.flip(-1) if flip else x), y, row

    def signature(self):
        h = hashlib.sha256(str((self.name, len(self), self.stride)).encode())
        if self.name == "celeba64":
            h.update("\n".join(self.base.files).encode())
            h.update(memoryview(self.base.conditions.numpy()).cast("B"))
        elif hasattr(self.base, "samples"):
            for path, label in self.base.samples:
                h.update(f"{Path(path).relative_to(self.root)}:{label}\n".encode())
        else:
            h.update(memoryview(np.ascontiguousarray(self.base.data)).cast("B"))
            h.update(np.asarray(self.base.targets, dtype=np.int64).tobytes())
        return h.hexdigest()
