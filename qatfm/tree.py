"""Quantile AlignTree construction in standard-normal probability space.

A row always refers to the original target index. Working in CDF space
eliminates both normal-CDF evaluations at each split (Algorithms 1 and 3).
"""

import numpy as np
import torch


def _matrix(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    x = np.asarray(values)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty [N, D] matrix")
    return x


def _partition(x, order, sizes, data_dim, n_data, split, rng):
    """Process all nodes of one level using segmented reductions."""
    starts = sizes.cumsum() - sizes
    node = np.repeat(np.arange(len(sizes)), sizes)
    values = x[order].astype(np.float64, copy=False)
    means = np.add.reduceat(values, starts, axis=0) / sizes[:, None]
    deviations = values - means[node]
    np.square(deviations, out=deviations)
    scores = np.add.reduceat(deviations, starts, axis=0)
    scores[sizes < n_data, data_dim:] = -1
    # The common divisor in the coordinate variances cancels in argmax.
    axis = scores.argmax(axis=1)
    col = values[np.arange(len(order)), axis[node]]
    threshold = means[np.arange(len(sizes)), axis]
    if split == "median":
        sorted_cols = col[np.lexsort((col, node))]
        threshold = sorted_cols[starts + (sizes - 1) // 2]
    elif split == "random":
        low = np.minimum.reduceat(col, starts)
        high = np.maximum.reduceat(col, starts)
        threshold = rng.uniform(low, high)
    left = col <= threshold[node]
    counts = np.add.reduceat(left.astype(np.int64), starts)
    if split == "median":
        stuck = counts == sizes
        threshold[stuck] = means[stuck, axis[stuck]]
        left = col <= threshold[node]
        counts = np.add.reduceat(left.astype(np.int64), starts)
    variance = scores[np.arange(len(sizes)), axis] / sizes
    valid = (counts > 0) & (counts < sizes) & (variance > 1e-12)
    return node, axis, counts, left, valid


def _grow(x, lo, hi, sizes, order, n_data, split, rng, max_depth, leaf_size):
    d = lo.shape[1]
    for _ in range(max_depth):
        keep = sizes > leaf_size
        order = order[np.repeat(keep, sizes)]
        sizes = sizes[keep]
        if not len(sizes):
            break
        node, axis, counts, left, valid = _partition(x, order, sizes, d, n_data, split, rng)
        active = valid[node]
        # Only data splits refine the source region. The two children of
        # a condition split inherit exactly the same Gaussian rectangle.
        data = active & (axis[node] < d)
        rows, cols = order[data], axis[node[data]]
        lower = lo[rows, cols].astype(np.float64)
        upper = hi[rows, cols].astype(np.float64)
        fraction = (counts / sizes).astype(np.float32)
        boundary = lower + (upper - lower) * fraction[node[data]]
        go_left = left[data]
        hi[rows[go_left], cols[go_left]] = boundary[go_left]
        lo[rows[~go_left], cols[~go_left]] = boundary[~go_left]
        # All left children, then all right children. Both retain node order.
        order = np.concatenate((order[active & left], order[active & ~left]))
        sizes = np.concatenate((counts[valid], (sizes - counts)[valid]))


def tree_device(device, split, tree_backend):
    """Resolve only the construction device. Projection and training are independent."""
    device = torch.device(device)
    if tree_backend not in {"auto", "cpu", "cuda"}:
        raise ValueError("tree_backend must be auto, cpu or cuda")
    if tree_backend == "cuda" and split != "mean":
        raise ValueError("The CUDA tree requires split=mean. Use --tree-backend cpu for ablations.")
    if tree_backend == "cpu" or split != "mean":
        return torch.device("cpu")
    if device.type == "cuda":
        return device
    return torch.device("cuda" if tree_backend == "cuda" else "cpu")


def _class_batches(labels, n, width, cuda):
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    y = np.asarray(labels)
    if y.shape != (n,) or y.dtype.kind not in "iu":
        raise ValueError("Class labels must be an integer vector of length N")
    order = np.argsort(y, kind="stable")
    sizes = np.unique(y, return_counts=True)[1]
    # Keep every class intact and cap scratch space for high-dimensional latents.
    budget = 32_000_000 if cuda else 8_000_000
    ends = sizes.cumsum()
    start = 0
    while start < len(sizes):
        offset = int(ends[start] - sizes[start])
        limit = offset + max(1, budget // width)
        stop = max(start + 1, int(np.searchsorted(ends, limit, side="right")))
        yield order[offset : ends[stop - 1]], sizes[start:stop]
        start = stop


def build_bounds(
    features,
    *,
    labels=None,
    conditions=None,
    n_data=128,
    max_depth=None,
    leaf_size=1,
    w0=1.0,
    split="mean",
    seed=0,
    device=None,
    tree_backend="auto",
):
    """Return two [N, k] NumPy probability tables in the original row order.

    Labels start independent trees. Continuous conditions give a joint tree.
    A CUDA device (or CUDA input) selects the native mean-split builder.
    Set tree_backend="cpu" to use the NumPy reference on any device.
    """
    if labels is not None and conditions is not None:
        raise ValueError("Use either class labels or continuous conditions")
    if split not in {"mean", "median", "random"} or n_data < 0 or not np.isfinite(w0) or w0 < 0:
        raise ValueError("Invalid tree parameters")
    if device is None:
        device = features.device if isinstance(features, torch.Tensor) else "cpu"
    target = tree_device(device, split, tree_backend)
    cuda = target.type == "cuda"
    if cuda and isinstance(features, torch.Tensor):
        x = features.detach()
        if x.ndim != 2 or not all(x.shape):
            raise ValueError("Expected a nonempty [N, D] matrix")
    else:
        x = _matrix(features)
    n, d = x.shape
    max_depth = n if max_depth is None else max_depth
    if max_depth < 0 or leaf_size < 1:
        raise ValueError("Expected max_depth >= 0 and leaf_size >= 1")
    if cuda:
        from ._cuda import cuda_bounds

        options = (d, conditions, n_data, w0, target, max_depth, leaf_size)
        if labels is None:
            lo, hi = cuda_bounds(x, np.array([n]), *options)
        else:
            lo = torch.empty((n, d), dtype=torch.float32, device="cpu")
            hi = torch.empty_like(lo)
            for rows, sizes in _class_batches(labels, n, d, cuda=True):
                ids = torch.from_numpy(rows)
                lower, upper = cuda_bounds(x[rows], sizes, *options)
                lo.index_copy_(0, ids, lower)
                hi.index_copy_(0, ids, upper)
        lo, hi = lo.numpy(), hi.numpy()
    else:
        if conditions is not None:
            c = _matrix(conditions)
            if len(c) != n:
                raise ValueError("Condition and data lengths differ")
            vc = c.var(axis=0, dtype=np.float64).sum()
            vx = x.var(axis=0, dtype=np.float64).sum()
            w = w0 * np.sqrt(vx / vc) if vc else w0
            x = np.column_stack((x, c * w))
        lo, hi = np.zeros((n, d), np.float32), np.ones((n, d), np.float32)
        rng = np.random.default_rng(seed)
        options = (n_data, split, rng, max_depth, leaf_size)
        if labels is None:
            _grow(x, lo, hi, np.array([n]), np.arange(n), *options)
        else:
            for rows, sizes in _class_batches(labels, n, d, cuda=False):
                _grow(x, lo, hi, sizes, rows, *options)
    if not np.all(hi > lo):
        raise FloatingPointError("A leaf lost all probability mass")
    return lo, hi
