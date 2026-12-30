"""Orthogonal preprocessing and batched QAT noise generation."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .tree import build_bounds


def pool(x: Tensor, patch_size: int) -> Tensor:
    """First normalized Hadamard coefficient per patch, in CHW order."""
    if patch_size == 1:
        return x.flatten(1)
    if x.ndim != 4 or patch_size < 1 or any(s % patch_size for s in x.shape[-2:]):
        raise ValueError("Expected NCHW with spatial sizes divisible by patch_size")
    b, c, h, w = x.shape
    p = patch_size
    blocks = x.reshape(b, c, h // p, p, w // p, p)
    return (blocks.mean(dim=(3, 5)) * p).flatten(1)


def pca_project(x, k):
    """Center only for the covariance. Keep the full rotation for sampling."""
    if not 1 <= k <= x.shape[1]:
        raise ValueError("k must be between 1 and the feature dimension")
    centered = x - x.mean(0)
    cov = (centered.T @ centered) / max(len(x) - 1, 1)
    _, vectors = torch.linalg.eigh(cov)
    basis = vectors.T.flip(0).contiguous()
    return x @ basis[:k].T, basis


@dataclass
class QATCoupling:
    """Source rectangles and optional orthonormal PCA rows, indexed by target."""

    lower: Tensor
    upper: Tensor
    shape: tuple[int, ...]
    basis: Tensor | None = None
    patch_size: int = 1
    cdf_eps: float | None = None

    @classmethod
    def fit(
        cls,
        x: Tensor,
        *,
        patch_size=1,
        k=None,
        labels=None,
        conditions=None,
        condition_k=None,
        device=None,
        tree_backend="auto",
        **kwargs,
    ):
        """In-memory API for points, images and latents. Inputs may be on any device."""
        device = torch.device(device or x.device)
        features = pool(x.detach().to(device=device, dtype=torch.float32), patch_size)
        basis = None
        if k is not None:
            features, basis = pca_project(features, k)
        if conditions is not None:
            conditions = torch.as_tensor(conditions, dtype=torch.float32, device=device).detach()
            if condition_k is not None:
                conditions, _ = pca_project(conditions, condition_k)
        lo, hi = build_bounds(
            features,
            labels=labels,
            conditions=conditions,
            device=device,
            tree_backend=tree_backend,
            **kwargs,
        )
        return cls(
            torch.as_tensor(lo, device=device),
            torch.as_tensor(hi, device=device),
            tuple(x.shape[1:]),
            basis,
            patch_size,
        )

    @torch.no_grad()
    def sample(self, indices, *, device=None, generator=None):
        """Draw fresh noise for each requested row, including repeated indices."""
        indices = torch.as_tensor(indices, device=self.lower.device)
        if indices.ndim != 1 or indices.dtype not in (torch.long, torch.int32):
            raise ValueError("Expected a vector of integer row indices")
        device = torch.device(device or self.lower.device)
        low = self.lower.index_select(0, indices).to(device)
        high = self.upper.index_select(0, indices).to(device)
        u = torch.rand(low.shape, dtype=low.dtype, device=device, generator=generator)
        eps = self.cdf_eps if self.cdf_eps is not None else torch.finfo(u.dtype).eps
        prob = (low + u * (high - low)).clamp_(eps, 1 - eps)
        z = 2**0.5 * torch.erfinv(2 * prob - 1)

        if self.basis is not None:
            basis = self.basis.to(device)
            k = z.shape[1]
            z = z @ basis[:k]
            if k < len(basis):
                tail = torch.randn(
                    len(z), len(basis) - k, device=device, dtype=z.dtype, generator=generator
                )
                z = z + tail @ basis[k:]

        if len(self.shape) != 3 or (self.patch_size == 1 and self.basis is None):
            return z.view(len(z), *self.shape)

        # Replace each patch's first Hadamard coefficient, preserving the residual.
        c, h, w = self.shape
        p = self.patch_size
        target = z.view(len(z), c, h // p, w // p, 1)
        patches = torch.randn(
            *target.shape[:-1], p * p, device=device, dtype=z.dtype, generator=generator
        )
        first = (patches / p).sum(-1, keepdim=True)
        patches = patches + (target - first) / p
        pixels = patches.view(len(z), c, h // p, w // p, p, p).transpose(3, 4)
        return pixels.reshape(len(z), c, h, w)
