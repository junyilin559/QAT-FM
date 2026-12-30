"""Train LightningDiT on VA-VAE latents."""

from qatfm.config import resolve, training_parser
from qatfm.training import train

from .data import CONFIG, Latents
from .model import build_model, flow_loss


def main():
    args = training_parser(__doc__, default_config=CONFIG).parse_args()
    cfg = resolve(args)
    train(cfg, args, Latents, build_model, flow_loss)


if __name__ == "__main__":
    main()
