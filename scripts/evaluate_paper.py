"""Run a pixel-space evaluation matrix with separate folders for every seed."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

from qatfm.config import load_config
from qatfm.sampling import pixel_method


def summarize(records):
    metrics = {}
    for key in ("fid", "clip"):
        if key in records[0]:
            values = [r[key] for r in records]
            metrics[key] = {"mean": float(np.mean(values)), "values": values}
            if len(values) > 1:
                metrics[key]["std"] = float(np.std(values, ddof=1))
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--work-dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--inception", type=Path)
    p.add_argument("--clip-model")
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--dry-run", action="store_true", help="Preview commands without creating files")
    args = p.parse_args()
    cfg = load_config(args.config)
    if cfg["model"]["name"] != "unet":
        p.error("Use a CIFAR-10, ImageNet-32 or CelebA-64 configuration")
    name, ev = cfg["data"]["name"], cfg["evaluation"]
    method = pixel_method(args.checkpoint)
    sources = ["gaussian"] if method == "ifm" else ev.get("sources", ["gaussian"])
    if name != "celeba64" and (args.split == "test" or args.clip_model):
        p.error("Only CelebA uses --split test or --clip-model")
    work = args.work_dir or Path("runs") / args.config.stem
    ref = args.reference
    summary = {}
    common = ["--config", args.config, "--data", args.data, "--work-dir", work]

    def run(command):
        cmd = [sys.executable, *map(str, command)]
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    if not args.dry_run:
        args.output.mkdir(parents=True, exist_ok=False)
    for source in sources:
        for solver in ev["solvers"]:
            records = []
            for seed in ev["seeds"]:
                folder = args.output / f"{source}_{solver}_seed{seed}"
                run(
                    [
                        "eval.py",
                        *common,
                        "--checkpoint",
                        args.checkpoint,
                        "--solver",
                        solver,
                        "--seed",
                        seed,
                        "--source",
                        source,
                        "--split",
                        args.split,
                        "--output",
                        folder,
                    ]
                )
                metric = ["metrics.py", *common, "--input", folder]
                for arg, path in [
                    ("--inception", args.inception),
                    ("--reference", ref),
                    ("--clip-model", args.clip_model),
                ]:
                    if path:
                        metric.extend([arg, path])
                run(metric)
                if not ref and name != "cifar10":
                    ref = work / f"{name}_{args.split}_{ev['fid_mode']}.npz"
                if not args.dry_run:
                    records.append(json.loads((folder / "metrics.json").read_text()))
            if records:
                summary[f"{source}_{solver}"] = dict(seeds=ev["seeds"], metrics=summarize(records))
                (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
