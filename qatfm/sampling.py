"""Checkpoint loading, ODE solvers and text-condition lookup."""

import re

import torch


def pixel_method(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    return state["method"]


def load_model(model, checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = state["ema"] if state["ema"] is not None else state["model"]
    model.load_state_dict(weights)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def solve(model, x, y, cfg, solver):
    if solver == "dopri5":
        from torchdiffeq import odeint

        def velocity(t, state):
            return model(t.expand(len(state)), state, y=y).float()

        tol = cfg["evaluation"]["tolerance"]
        return odeint(velocity, x, x.new_tensor([0.0, 1.0]), rtol=tol, atol=tol, method=solver)[-1]
    if not re.fullmatch(r"euler[1-9]\d*", solver):
        raise ValueError(f"Unsupported solver {solver}")
    steps = int(solver[5:])
    grid = torch.linspace(0, 1, steps + 1, device=x.device)
    for t, dt in zip(grid[:-1], grid.diff(), strict=True):
        x = x + dt * model(t.expand(len(x)), x, y=y).float()
    return x


def nearest_training_rows(queries, bank, generator):
    """Draw uniformly among all nearest original training captions."""
    distances = torch.cdist(
        queries.double(), bank.double(), compute_mode="donot_use_mm_for_euclid_dist"
    )
    ties = distances == distances.amin(1, keepdim=True)
    counts = ties.sum(1).cpu()
    candidates = ties.nonzero()[:, 1].cpu()
    positions = [torch.randint(n, (), generator=generator) for n in counts.tolist()]
    return candidates[counts.cumsum(0) - counts + torch.stack(positions)]
