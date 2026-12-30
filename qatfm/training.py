"""Single-process and torchrun training with the same global batch size."""

import copy
import json
import os
from datetime import datetime

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .config import configure_cuda, save_atomic
from .flow_matching import match_noise
from .prepare import load_coupling


def learning_rate(cfg, step):
    peak, warmup = cfg["lr"], cfg["warmup"]
    stride = cfg.get("scheduler_steps_per_update", 1)
    step *= stride
    if step < warmup:
        return peak * (step / warmup)
    if cfg["schedule"] == "linear":
        ratio = cfg["final_lr"] / peak
        total = (cfg["steps"] + 1) * stride
        progress = (step - warmup) / (total - warmup)
        return peak * (ratio + (1 - ratio) * (1 - progress))
    return peak


@torch.no_grad()
def update_ema(ema, model, decay, inplace):
    for avg, param in zip(ema.parameters(), model.parameters(), strict=True):
        if inplace:
            avg.mul_(decay).add_(param, alpha=1 - decay)
        else:
            avg.copy_(avg * decay + param * (1 - decay))


class EpochBatches:
    """Shuffle base indices globally, select flips once, then shard by rank."""

    def __init__(self, dataset, batch_size, world, rank, seed):
        self.n = len(dataset) // dataset.stride
        self.stride = dataset.stride
        self.batch = batch_size
        self.world = world
        self.rank = rank
        self.seed = seed
        self.epoch = self.offset = 0
        self.steps = self.n // (world * batch_size)
        if not self.steps:
            raise ValueError("Dataset is smaller than one global batch")

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        ids = torch.randperm(self.n, generator=rng)[: self.steps * self.world * self.batch]
        if self.stride == 2:
            ids = ids * 2 + torch.randint(2, ids.shape, generator=rng)
        rows = ids.view(self.steps, self.world, self.batch)[self.offset :, self.rank]
        for row in rows:
            yield row.tolist()


def batches(dataset, args, sampler, start):
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=args.device.type == "cuda",
        generator=torch.Generator().manual_seed(sampler.seed + sampler.rank),
    )
    sampler.epoch, sampler.offset = divmod(start, sampler.steps)
    while True:
        yield from loader
        sampler.epoch += 1
        sampler.offset = 0


def _checkpoint(folder, step, model, ema, optim, cfg, method, rank, world, device):
    states = [None] * world
    local = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        local["cuda"] = torch.cuda.get_rng_state(device)
    if world > 1:
        dist.all_gather_object(states, local)
    else:
        states[0] = local
    if rank == 0:
        path = folder / f"step_{step:07d}.pt"
        save_atomic(
            dict(
                step=step,
                config=cfg,
                method=method,
                rng=states,
                model=model.state_dict(),
                ema=ema.state_dict() if ema else None,
                optimizer=optim.state_dict(),
            ),
            path,
        )
        print(f"Saved {path}", flush=True)
    if world > 1:
        dist.barrier()


def train(cfg, args, dataset_cls, build_model, flow_loss):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl" if args.device.type == "cuda" else "gloo")
    try:
        _train(cfg, args, rank, world, dataset_cls, build_model, flow_loss)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _train(cfg, args, rank, world, dataset_cls, build_model, flow_loss):
    configure_cuda(cfg, args.device)
    tr = cfg["training"]
    global_batch = tr["batch_size"] * tr["world_size"]
    if global_batch % world:
        raise ValueError(f"Global batch {global_batch} must be divisible by WORLD_SIZE={world}")
    batch = global_batch // world
    torch.manual_seed(tr["seed"])
    dataset = dataset_cls(cfg, args.data)
    prior = load_coupling(dataset, cfg, args) if args.method == "qat" else None
    sampler = EpochBatches(dataset, batch, world, rank, tr["seed"])
    total = tr["steps"]
    model = build_model(cfg).to(args.device)
    ema = copy.deepcopy(model).eval().requires_grad_(False) if "ema_decay" in tr else None
    # U-Net step 0 updates Adam's moments at zero LR. DiT counts from 1.
    first = 0 if cfg["model"].get("name") == "unet" else 1
    optimizer_cls = torch.optim.AdamW if tr["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls(
        model.parameters(),
        lr=learning_rate(tr, first),
        weight_decay=0,
        betas=(0.9, tr.get("beta2", 0.999)),
    )
    start = first
    torch.manual_seed(tr["seed"] + rank)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != cfg or state["method"] != args.method or len(state["rng"]) != world:
            raise ValueError("Resume requires the same config, coupling method and world size")
        model.load_state_dict(state["model"])
        if ema:
            ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"] + 1
        rng = state["rng"][rank]
        torch.set_rng_state(rng["cpu"])
        if args.device.type == "cuda" and "cuda" in rng:
            torch.cuda.set_rng_state(rng["cuda"], args.device)
        del state
    if start > total:
        raise ValueError("Training already reached the requested step")
    net = model
    if world > 1:
        devices = [args.device.index] if args.device.type == "cuda" else None
        net = DistributedDataParallel(model, device_ids=devices)
    folder = None
    if rank == 0:
        if args.resume:
            folder = args.resume.parent
        else:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            folder = args.work_dir / args.method / timestamp
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"{folder} | {world} processes x {batch} | steps {start}..{total}", flush=True)
    stream = batches(dataset, args, sampler, start - first)
    use_amp = args.device.type == "cuda" and tr["precision"] == "bf16"
    inplace_ema = cfg["data"]["name"] in {"celeba64", "imagenet256"}
    for step in range(start, total + 1):
        x, y, rows = next(stream)
        x = x.to(args.device, non_blocking=True)
        if cfg["data"]["condition"] == "none":
            y = None
        else:
            y = y.to(args.device, non_blocking=True)
        noise = match_noise(args.method, x, rows, prior)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = flow_loss(net, x, noise, y)
        loss.backward()
        if "grad_clip" in tr:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), tr["grad_clip"], error_if_nonfinite=True
            )
        optimizer.step()
        optimizer.param_groups[0]["lr"] = learning_rate(tr, step + 1)
        if ema:
            update_ema(ema, model, tr["ema_decay"], inplace_ema)
        if step == start or step % 100 == 0 or step == total:
            value = loss.detach()
            if world > 1:
                dist.all_reduce(value)
                value /= world
            if rank == 0:
                record = json.dumps(dict(step=step, loss=value.item(), lr=lr), allow_nan=False)
                print(record, flush=True)
                with (folder / "train.jsonl").open("a") as f:
                    print(record, file=f)
        if step == total or (step and step % tr["save_every"] == 0):
            _checkpoint(
                folder,
                step,
                model,
                ema,
                optimizer,
                cfg,
                args.method,
                rank,
                world,
                args.device,
            )
