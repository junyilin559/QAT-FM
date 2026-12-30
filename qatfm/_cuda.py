"""Lazy CUDA extension for the QAT mean-split KD-tree."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache(maxsize=1)
def load_extension():
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --tree-backend cpu for the NumPy tree.")

    if (
        CUDA_HOME is None
        or not (Path(CUDA_HOME) / "bin" / "nvcc").is_file()
        or not is_ninja_available()
    ):
        raise RuntimeError(
            "CUDA tree construction requires nvcc, Ninja and a C++ compiler. "
            "Install the cuda extra and set CUDA_HOME, or use --tree-backend cpu."
        )
    src = Path(__file__).resolve().parent / "csrc"
    return load(
        name="qatfm_kdtree",
        sources=[str(src / "bindings.cpp"), str(src / "kernels.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
    )


def _matrix(values, device):
    if isinstance(values, np.ndarray):
        values = np.ascontiguousarray(values)
    x = torch.as_tensor(values, dtype=torch.float32, device=device).detach().contiguous()
    if x.ndim != 2 or not all(x.shape) or not torch.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty [N, D] float32 matrix")
    return x


@torch.no_grad()
def cuda_bounds(features, sizes, data_dim, conditions, n_data, w0, device, max_depth, leaf_size):
    """Fit all roots of a class batch, or one joint/unconditional tree."""
    extension = load_extension()
    with torch.cuda.device(device):
        points = _matrix(features, device)
        if conditions is not None:
            c = _matrix(conditions, device)
            if len(c) != len(points):
                raise ValueError("Condition and data lengths differ")
            vx = points.var(dim=0, correction=0).sum().item()
            vc = c.var(dim=0, correction=0).sum().item()
            weight = w0 * (vx / vc) ** 0.5 if vc else w0
            points = torch.cat((points, c * weight), dim=1)
            if not torch.isfinite(points).all():
                raise ValueError("Non-finite weighted conditions")
        lower, upper = extension.build_bounds(
            points, sizes.tolist(), data_dim, n_data, max_depth, leaf_size
        )
    return lower.cpu(), upper.cpu()
