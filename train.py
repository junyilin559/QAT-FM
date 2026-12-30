"""Train the shared U-Net with QAT-FM or I-FM."""

from qatfm.config import resolve, training_parser
from qatfm.data import Targets
from qatfm.models import build_model, flow_loss
from qatfm.training import train


def main():
    args = training_parser(__doc__).parse_args()
    cfg = resolve(args)
    train(cfg, args, Targets, build_model, flow_loss)


if __name__ == "__main__":
    main()
