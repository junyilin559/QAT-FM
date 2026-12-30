"""Generate samples. Run metrics.py on the resulting directory to score them."""

from pathlib import Path

from qatfm.config import parser, resolve
from qatfm.evaluation import generate


def main():
    p = parser(__doc__, workers=False)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--solver", help="euler2, euler100 or dopri5")
    p.add_argument("--seed", type=int)
    p.add_argument("--samples", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--source", choices=("gaussian", "conditional"), default="gaussian")
    p.add_argument("--split", choices=("train", "test"), default="train")
    args = p.parse_args()
    generate(resolve(args), args)


if __name__ == "__main__":
    main()
