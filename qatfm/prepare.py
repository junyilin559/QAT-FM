"""Fit the shared PCA rotation and build the QAT cache."""

from time import perf_counter

import torch
from torch.utils.data import DataLoader

from .config import save_atomic
from .coupling import QATCoupling, pca_project, pool
from .tree import build_bounds, tree_device


def project_images(dataset, cfg, args):
    data, tree = cfg["data"], cfg["coupling"]
    loader = DataLoader(dataset.base, batch_size=2048, num_workers=args.workers)
    features, targets = [], []
    for images, y in loader:
        images = images.to(args.device)
        views = [pool(images, tree["patch_size"])]
        if data["flip"]:
            views.append(pool(images.flip(-1), tree["patch_size"]))

        # ImageNet-32 groups views by batch for PCA. Other datasets interleave them.
        if data["condition"] == "class":
            features.append(torch.cat(views).cpu())
        else:
            features.append(torch.stack(views, 1).flatten(0, 1).cpu())
        if data["condition"] != "none":
            targets.append(y.repeat_interleave(dataset.stride, dim=0))

    x, basis = pca_project(torch.cat(features), tree["k"])
    labels = conditions = None
    if data["condition"] == "class":
        labels = torch.cat(targets)
        # Restore the training index order: original, flipped, original, flipped, ...
        batches = x.split(loader.batch_size * dataset.stride)
        x = torch.cat([b.view(dataset.stride, -1, x.size(1)).transpose(0, 1) for b in batches])
        x = x.flatten(0, 1)
    if data["condition"] == "text":
        conditions, _ = pca_project(torch.cat(targets), tree["condition_k"])
    return x, basis, labels, conditions


def identity(cfg, dataset):
    return cfg["data"], cfg["coupling"], dataset.signature()


@torch.no_grad()
def prepare(dataset, cfg, args, project=project_images):
    tree = cfg["coupling"].copy()
    target = tree_device(args.device, tree["split"], args.tree_backend)
    if target.type == "cuda":
        from ._cuda import load_extension

        load_extension()
    print(f"Fitting PCA on {len(dataset):,} targets", flush=True)
    x, basis, labels, conditions = project(dataset, cfg, args)
    patch_size = tree.pop("patch_size")
    tree.pop("k")
    tree.pop("condition_k", None)
    start = perf_counter()
    lo, hi = build_bounds(
        x, labels=labels, conditions=conditions, device=target, seed=cfg["training"]["seed"], **tree
    )
    print(f"Built {len(x):,} KD-tree rows on {target} in {perf_counter() - start:.3f} s")
    prior = QATCoupling(
        torch.from_numpy(lo), torch.from_numpy(hi), tuple(cfg["data"]["shape"]), basis, patch_size
    )
    path = args.work_dir / "coupling.pt"
    save_atomic({"identity": identity(cfg, dataset), "prior": vars(prior)}, path)
    print(f"Saved {path}")


def load_coupling(dataset, cfg, args):
    path = args.work_dir / "coupling.pt"
    obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if obj["identity"] != identity(cfg, dataset):
        raise ValueError("Run prepare.py with the current dataset and config.")
    prior = QATCoupling(**obj["prior"])
    if cfg["data"]["name"] == "cifar10":
        prior.cdf_eps = 1e-6
    prior.basis = prior.basis.to(args.device)
    return prior
