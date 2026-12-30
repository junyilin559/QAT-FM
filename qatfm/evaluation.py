"""Generate U-Net samples and retain the matching CelebA captions."""

import json

import torch
from PIL import Image

from .config import configure_cuda
from .data import CelebA, Targets
from .models import build_model
from .prepare import load_coupling
from .sampling import load_model, nearest_training_rows, pixel_method, solve


class Inputs:
    def __init__(self, cfg, args):
        self.data, self.args = cfg["data"], args
        self.prior = None
        if self.data["name"] != "celeba64":
            return
        self.rng = torch.Generator().manual_seed(args.seed + 12345)
        self.flip_rng = torch.Generator().manual_seed(args.seed + 271828)
        self.captions = CelebA(args.data, self.data["text_dim"], split=args.split)
        if args.split == "test":
            if args.samples is None:
                args.samples = len(self.captions)
            if args.samples > len(self.captions):
                raise ValueError("Test evaluation uses each caption at most once")
        if args.source == "conditional":
            train = Targets(cfg, args.data)
            self.prior = load_coupling(train, cfg, args)
            self.stride = train.stride
            if args.split == "test":
                self.bank = train.base.conditions.to(args.device, dtype=torch.float64)
                self.tie_rng = torch.Generator().manual_seed(args.seed + 314159)

    def batch(self, start, count):
        args, data = self.args, self.data
        device = args.device
        noise, y, names = None, None, []
        if data["condition"] == "class":
            y = torch.arange(start, start + count, device=device) % data["num_classes"]
        elif data["condition"] == "text":
            if args.split == "test":
                ids = torch.arange(start, start + count)
            else:
                ids = torch.randint(len(self.captions), (count,), generator=self.rng)
            y = self.captions.conditions[ids].to(device)
            names = [self.captions.files[i] for i in ids.tolist()]
            if self.prior is not None:
                # The neighbor selects the noise region. The model sees the original caption.
                rows = ids
                if args.split == "test":
                    rows = nearest_training_rows(y, self.bank, self.tie_rng)
                flip = torch.randint(self.stride, (count,), generator=self.flip_rng)
                noise = self.prior.sample(rows * self.stride + flip, device=device)
        if noise is None:
            noise = torch.randn(count, *data["shape"], device=device)
        return noise, y, names


@torch.inference_mode()
def generate(cfg, args):
    configure_cuda(cfg, args.device)
    ev = cfg["evaluation"]
    name = cfg["data"]["name"]
    if name != "celeba64" and (args.source != "gaussian" or args.split != "train"):
        raise ValueError("Conditional noise and test captions require CelebA-64")
    if args.source == "conditional" and pixel_method(args.checkpoint) == "ifm":
        raise ValueError("I-FM uses the Gaussian source")
    args.seed = args.seed if args.seed is not None else ev["seeds"][0]
    solver = args.solver or ev["solvers"][0]
    inputs = Inputs(cfg, args)
    n = args.samples if args.samples is not None else ev["samples"]
    batch = args.batch_size or ev["batch_size"]
    output = args.output or (
        args.work_dir
        / "eval"
        / args.checkpoint.parent.name
        / args.checkpoint.stem
        / f"{solver}_{args.source}_{args.split}_seed{args.seed}_{n}"
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    model = load_model(build_model(cfg), args.checkpoint, args.device)
    torch.manual_seed(args.seed)
    images = output / "images"
    images.mkdir(parents=True, exist_ok=True)
    captions = []
    for start in range(0, n, batch):
        count = min(batch, n - start)
        z, y, names = inputs.batch(start, count)
        x = solve(model, z, y, cfg, solver)
        if not torch.isfinite(x).all():
            raise FloatingPointError("Non-finite solver output")
        pixels = (x * 127.5 + 128).clamp(0, 255).permute(0, 2, 3, 1).to("cpu", torch.uint8)
        for i, img in enumerate(pixels.numpy(), start):
            Image.fromarray(img).save(images / f"{i:06d}.png")
        captions.extend(names)
        if start % (10 * batch) == 0 or start + count == n:
            print(f"{start + count}/{n} samples", flush=True)
    if captions:
        (output / "conditions.json").write_text(json.dumps(captions))
    info = dict(
        dataset=name,
        solver=solver,
        seed=args.seed,
        count=n,
        source=args.source,
        split=args.split,
        checkpoint=args.checkpoint.name,
    )
    (output / "generation.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Saved {output}")
    return output
