"""Shared command-line options, validation and artifact I/O."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parser(description, *, workers=True, tree=False, default_config="configs/cifar10.yaml"):
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--config", type=Path, default=Path(default_config))
    p.add_argument("--data", type=Path, help="Dataset root")
    p.add_argument("--work-dir", type=Path, help="Directory for the coupling and run artifacts")
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    if tree:
        p.add_argument(
            "--tree-backend",
            choices=("auto", "cuda", "cpu"),
            default="auto",
            help="KD-tree builder. Auto uses CUDA for mean splits on a CUDA device.",
        )
    if workers:
        p.add_argument("--workers", type=int, default=4)
    return p


def training_parser(description, *, default_config="configs/cifar10.yaml"):
    p = parser(description, default_config=default_config)
    p.add_argument("--method", choices=("qat", "ifm"), default="qat")
    p.add_argument("--resume", type=Path, help="Resume a training checkpoint")
    return p


def resolve(args):
    cfg = load_config(args.config)
    args.data = args.data or Path("data") / cfg["data"]["name"]
    args.work_dir = args.work_dir or Path("runs") / args.config.stem
    args.device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.device.type == "cuda":
        args.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(args.device)
    return cfg


def configure_cuda(cfg, device):
    if device.type == "cuda" and cfg["data"]["name"] == "celeba64":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def save_atomic(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(obj, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
