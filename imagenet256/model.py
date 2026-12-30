"""LightningDiT with logit-normal time sampling and a cosine velocity loss."""

import torch
import torch.nn.functional as F

from qatfm.flow_matching import interpolate


def build_model(cfg):
    from models.lightningdit import LightningDiT_models

    data = cfg["data"]
    options = cfg["model"].copy()
    model = LightningDiT_models[options.pop("variant")]
    return model(
        input_size=data["shape"][-1],
        in_channels=data["shape"][0],
        num_classes=data["num_classes"],
        **options,
    )


def flow_loss(model, x, noise, y):
    t = torch.randn(len(x), device=x.device).sigmoid()
    xt, velocity = interpolate(noise, x, t)
    pred = model(xt, t, y=y).float()
    cosine = F.cosine_similarity(pred.flatten(1), velocity.flatten(1))
    mse = (pred - velocity).square().flatten(1).mean(1)
    return mse.mean() + (1 - cosine).mean()
