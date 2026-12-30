"""Flow matching with QAT or independent Gaussian noise."""

import torch


def match_noise(method, x, rows, coupling=None):
    if method == "ifm":
        return torch.randn_like(x)
    if method == "qat":
        return coupling.sample(rows, device=x.device)
    raise ValueError(f"Unknown coupling {method}")


def interpolate(noise, data, t):
    time = t.view(-1, *([1] * (data.ndim - 1)))
    return time * data + (1 - time) * noise, data - noise
