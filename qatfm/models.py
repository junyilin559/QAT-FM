"""Shared TorchCFM U-Net for CIFAR-10, ImageNet-32 and CelebA-64."""

import torch
from torch import nn
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
from torchcfm.models.unet.nn import timestep_embedding
from torchcfm.models.unet.unet import UNetModelWrapper


class TextUNet(UNetModelWrapper):
    """Add the full caption embedding to the time embedding."""

    def __init__(self, text_dim, **kwargs):
        super().__init__(class_cond=False, **kwargs)
        self.label_emb = nn.Linear(text_dim, self.model_channels * 4)

    def forward(self, t, x, y):
        t = t.expand(len(x))
        emb = self.time_embed(timestep_embedding(t, self.model_channels)) + self.label_emb(y)
        h, skips = x, []
        for block in self.input_blocks:
            h = block(h, emb)
            skips.append(h)
        h = self.middle_block(h, emb)
        for block in self.output_blocks:
            h = block(torch.cat((h, skips.pop()), dim=1), emb)
        return self.out(h.to(x.dtype))


def build_model(cfg):
    data = cfg["data"]
    options = cfg["model"].copy()
    if options.pop("name") != "unet":
        raise ValueError("Select a U-Net configuration from configs/")
    options["dim"] = tuple(data["shape"])
    if data["condition"] == "text":
        return TextUNet(data["text_dim"], **options)
    return UNetModelWrapper(
        class_cond=data["condition"] == "class",
        num_classes=data.get("num_classes"),
        **options,
    )


matcher = ConditionalFlowMatcher(sigma=0)


def flow_loss(model, x, noise, y):
    t, xt, velocity = matcher.sample_location_and_conditional_flow(noise, x)
    return (model(t, xt, y=y) - velocity).square().mean()
