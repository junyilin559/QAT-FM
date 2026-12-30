"""Compute FID and, for CelebA-64, the paired CLIP score."""

import json
from pathlib import Path

from qatfm.captions import clip_score
from qatfm.config import parser, resolve
from qatfm.metrics import Images, compute_fid


def main():
    p = parser(__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--inception", type=Path, help="Local Clean-FID model directory")
    p.add_argument("--reference", type=Path, help="Reference NPZ with mu and sigma")
    p.add_argument("--clip-model", default="google/siglip2-base-patch16-224")
    p.add_argument("--metrics", nargs="+", choices=("fid", "clip"))
    args = p.parse_args()
    cfg = resolve(args)
    name = cfg["data"]["name"]
    info = json.loads((args.input / "generation.json").read_text())
    if info["dataset"] != name:
        p.error("Use the same config as eval.py")
    metrics = args.metrics or (["fid", "clip"] if name == "celeba64" else ["fid"])
    if "clip" in metrics and name != "celeba64":
        p.error("CLIP requires CelebA-64 captions")
    scores = {}
    if "fid" in metrics:
        images = Images(args.input / "images", info["count"])
        scores["fid"] = compute_fid(images, cfg, args, info["split"])
    if "clip" in metrics:
        scores["clip"] = clip_score(args.input, args.data, args.clip_model, args.device)
    result = json.dumps(scores, indent=2, allow_nan=False)
    (args.input / "metrics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
