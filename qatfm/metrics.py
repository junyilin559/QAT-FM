"""Clean-FID with streaming reference and sample statistics."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import CelebA, image_dataset


class Images(Dataset):
    def __init__(self, directory, count):
        self.directory, self.count = directory, count
        if sum(1 for _ in directory.glob("*.png")) != count:
            raise ValueError("Generated image count disagrees with generation.json")

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.directory / f"{i:06d}.png") as image:
            return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)


@torch.inference_mode()
def statistics(loader, extract, device, real=False):
    """Accumulate unbiased covariance without storing a million feature rows."""
    count, total, moment = 0, None, None
    for batch in loader:
        if real:
            batch = (batch[0] * 127.5 + 128).clamp(0, 255).byte()
        features = extract(batch.to(device, dtype=torch.float32)).double()
        if moment is None:
            d = features.shape[1]
            total = features.new_zeros(d)
            moment = features.new_zeros(d, d)
        moment.addmm_(features.T, features)
        total.add_(features.sum(0))
        count += len(features)
    if count < 2:
        raise ValueError("FID requires at least two samples per distribution")
    cov = (moment - torch.outer(total, total) / count) / (count - 1)
    return (total / count).cpu().numpy(), cov.cpu().numpy()


def compute_fid(images, cfg, args, split):
    from cleanfid.features import build_feature_extractor, get_reference_statistics
    from cleanfid.fid import frechet_distance

    name = cfg["data"]["name"]
    mode = cfg["evaluation"]["fid_mode"]
    if args.inception:
        from cleanfid.inception_torchscript import InceptionV3W

        inception = InceptionV3W(str(args.inception), download=False, resize_inside=True)
        extract = inception.to(args.device).eval()
    else:
        extract = build_feature_extractor(mode, args.device, use_dataparallel=False)

    opts = dict(batch_size=args.batch_size, num_workers=args.workers)
    if args.reference:
        with np.load(args.reference) as ref:
            mu, cov = ref["mu"], ref["sigma"]
    elif name == "cifar10":
        mu, cov = get_reference_statistics("cifar10", 32, mode=mode, split="train")
    else:
        # Test FID uses the full image split, including images without captions.
        real = (
            CelebA(args.data, split="test")
            if name == "celeba64" and split == "test"
            else image_dataset(cfg["data"], args.data)
        )
        mu, cov = statistics(DataLoader(real, **opts), extract, args.device, real=True)
        path = args.work_dir / f"{name}_{split}_{mode}.npz"
        path.parent.mkdir(exist_ok=True, parents=True)
        np.savez(path, mu=mu, sigma=cov)
        print(f"Reuse these statistics with --reference {path}")
    gen_mu, gen_cov = statistics(DataLoader(images, **opts), extract, args.device)
    return float(frechet_distance(mu, cov, gen_mu, gen_cov))
