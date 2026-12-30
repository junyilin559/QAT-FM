"""Prepare QAT/CQAT tables for a paper configuration."""

from qatfm.config import parser, resolve
from qatfm.data import Targets
from qatfm.prepare import prepare


def main():
    args = parser(__doc__, tree=True).parse_args()
    cfg = resolve(args)
    prepare(Targets(cfg, args.data), cfg, args)


if __name__ == "__main__":
    main()
