"""Sample ImageNet-256 images and stream them to an ADM-compatible NPZ."""

import os
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.distributed as dist

from qatfm.config import parser, resolve
from qatfm.sampling import load_model

from .data import CONFIG
from .model import build_model
from .vae import WEIGHTS, load_vavae


@torch.inference_mode()
def sample(model, cfg, n, device, points):
    data, ev = cfg["data"], cfg["evaluation"]
    z = torch.randn(n, *data["shape"], device=device, dtype=torch.float32)
    y = torch.randint(data["num_classes"], (n,), device=device)
    labels = torch.cat([y, torch.full_like(y, data["num_classes"])])

    # LightningDiT counts both endpoints in its time grid.
    t = torch.linspace(0, 1, points)
    shift = ev["timestep_shift"]
    grid = (shift * t / (1 + (shift - 1) * t)).to(device)
    for time, dt in zip(grid[:-1], grid.diff(), strict=True):
        v = model.forward_with_cfg(
            torch.cat([z, z]),
            time.repeat(2 * n),
            labels,
            cfg_scale=ev["cfg_scale"],
            cfg_interval=True,
            cfg_interval_start=ev["cfg_interval_start"],
        )
        z = z + dt * v[:n]
    return z


def gather_images(pixels, rank, world):
    if world == 1:
        return pixels
    gathered = [torch.empty_like(pixels) for _ in range(world)] if rank == 0 else None
    dist.gather(pixels, gathered, dst=0)
    if rank == 0:
        # Image i on rank r has global index i * world + r.
        return torch.stack(gathered, dim=1).flatten(0, 1)


@torch.no_grad()
def main():
    p = parser(__doc__, workers=False, default_config=CONFIG)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--vae", type=Path, default=WEIGHTS)
    p.add_argument("--output", type=Path)
    p.add_argument("--grid-points", type=int, help="Euler grid size including both endpoints")
    p.add_argument("--samples", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    cfg = resolve(args)
    ev = cfg["evaluation"]
    count = ev["samples"] if args.samples is None else args.samples
    batch = ev["batch_size"] if args.batch_size is None else args.batch_size
    points = ev["grid_points"] if args.grid_points is None else args.grid_points
    if count < 1 or batch < 1:
        p.error("Use positive sample and batch sizes")
    if points < 2:
        p.error("Use at least two Euler grid points")
    output = args.output or args.checkpoint.with_suffix(f".euler{points}.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        p.error(f"Output already exists: {output}")
    device = args.device
    stats = torch.load(args.data / "latents_stats.pt", map_location=device, weights_only=True)
    mean = stats["mean"].view(1, -1, 1, 1).float()
    std = stats["std"].view(1, -1, 1, 1).float()
    model = load_model(build_model(cfg), args.checkpoint, device)
    vae = load_vavae(args.vae, device)
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    seed = ev["seed"] if args.seed is None else args.seed
    torch.manual_seed(seed * world + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    with ExitStack() as stack:
        if world > 1:
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
            stack.callback(dist.destroy_process_group)
        if rank == 0:
            archive = stack.enter_context(ZipFile(output, "x"))
            f = stack.enter_context(archive.open("arr_0.npy", "w", force_zip64=True))
            header = dict(descr="|u1", fortran_order=False, shape=(count, 256, 256, 3))
            np.lib.format.write_array_header_1_0(f, header)
        for start in range(0, count, batch * world):
            z = sample(model, cfg, batch, device, points)
            x = vae.decode(z * std + mean)
            pixels = (x * 127.5 + 128).clamp(0, 255).byte().permute(0, 2, 3, 1)
            images = gather_images(pixels.contiguous(), rank, world)
            if rank == 0:
                end = min(start + batch * world, count)
                f.write(images[: end - start].cpu().numpy().tobytes())
                print(f"{end}/{count} images", flush=True)
        if world > 1:
            dist.barrier()
    if rank == 0:
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
