# QATCoupling

Fit once on the full dataset. For each batch, sample noise using the original row indices in `x`.

```python
import torch
from qatfm import QATCoupling

x = torch.randn(1024, 8, device="cuda")
qat = QATCoupling.fit(x, k=2)
x0 = qat.sample([7, 12, 7])  # [3, 8]
```

| Use case | Call |
| --- | --- |
| Vectors without PCA | `QATCoupling.fit(x)` |
| PCA with two components | `QATCoupling.fit(x, k=2)` |
| CIFAR-10 images `[N, 3, 32, 32]` | `QATCoupling.fit(x, patch_size=4, k=32)` |
| Class labels | `QATCoupling.fit(x, labels=class_ids)` |
| Continuous conditions | `QATCoupling.fit(x, conditions=embeddings)` |
| CUDA KD-tree | `QATCoupling.fit(x, device="cuda")` |

## `QATCoupling.fit`

Returns a `QATCoupling` with one Gaussian region per row of `x`. All arguments after `x` are keyword-only.

| Parameter | Default | Description |
| --- | --- | --- |
| `x` | Required | Training tensor `[N, ...]`, such as vectors `[N, D]` or images `[N, C, H, W]`. |
| `patch_size` | `1` | Pooling patch size. Values above 1 require NCHW input and must divide both `H` and `W`. |
| `k` | `None` | PCA components for the tree, from 1 to the feature count after pooling. Omit to skip PCA. |
| `labels` | `None` | Integer class IDs `[N]`. Builds a separate tree per class. |
| `conditions` | `None` | Continuous features `[N, M]` for joint splits. Use either `conditions` or `labels`. |
| `condition_k` | `None` | Number of PCA components for `conditions` only. |
| `device` | `None` | Preprocessing device. Defaults to `x.device`. |
| `tree_backend` | `"auto"` | Uses CUDA for mean splits on a CUDA device and CPU otherwise. Override with `"cpu"` or `"cuda"`. |
| `split` | `"mean"` | Split rule. `"median"` and `"random"` require the CPU tree. |
| `max_depth` | `None` | Maximum split depth. The root has depth 0. |
| `leaf_size` | `1` | Stop splitting a node once it has this many samples or fewer. |
| `n_data` | `128` | Nodes with fewer than this many samples split only on data coordinates. |
| `w0` | `1.0` | Scales continuous conditions after matching their total variance to the data. |
| `seed` | `0` | Random seed for `split="random"` only. |

## `QATCoupling.sample`

Returns fresh `float32` noise of shape `[B, *x.shape[1:]]`, even with pooling or PCA. Repeated indices draw independent samples from the same region.

| Parameter | Default | Description |
| --- | --- | --- |
| `indices` | Required | Original row indices `[B]` as a list or integer tensor (`int32`, `int64`). |
| `device` | `None` | Output device. Defaults to the device used by `fit`. |
| `generator` | `None` | Optional `torch.Generator` on the output device. |
