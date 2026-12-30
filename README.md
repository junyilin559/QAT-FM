<h1 align="center">Beyond Straightness: Non-Crossing Flow Matching via Quantile AlignTree Coupling (QAT-FM)</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2609.03443"><img src="https://img.shields.io/badge/arXiv-2609.03443-b31b1b.svg?style=for-the-badge" alt="arXiv 2609.03443"></a>
  <a href="https://openreview.net/forum?id=YmLA7r8Hne"><img src="https://img.shields.io/badge/OpenReview-Forum-blue.svg?style=for-the-badge" alt="OpenReview Forum"></a>
  <a href="https://huggingface.co/JYL559/QAT-FM"><img src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E.svg?style=for-the-badge" alt="Hugging Face Models"></a>
</p>

<p align="center">
  <img src="docs/overview.png" width="100%" alt="Quantile AlignTree coupling and sampling. The data tree partitions the Gaussian source by quantile alignment, and each training example draws noise from its corresponding region.">
</p>

<p align="center">
  <img src="docs/checkerboard.gif" width="100%" alt="I-FM, OT-FM, SD-FM and QAT-FM start from the same 200,000 Gaussian samples. The left panels show flow trajectories over 200 steps. The right panels compare results at NFE=1.">
</p>

**QAT-FM** builds a tree once to assign each training example a region of Gaussian noise. Each time the example appears during training, QAT-FM draws fresh noise from that region.

## <img src="https://cdn.jsdelivr.net/npm/@fluentui/svg-icons@1.1.348/icons/send_24_color.svg" width="30" align="absmiddle" alt=""> Quick start

We recommend **Python 3.10+** and **CUDA 12.x**. Run these commands from the repository root.

```bash
conda env create -f environment.yml
conda activate qatfm
python -m scripts.setup_env
```

## <img src="https://cdn.jsdelivr.net/npm/@fluentui/svg-icons@1.1.348/icons/org_24_color.svg" width="30" align="absmiddle" alt=""> Method

QAT supports any tree that partitions data using axis-aligned splits. In this project, we primarily use KD-trees. For a data split, a child with 60% of the examples receives 60% of the parent's Gaussian mass. For a split on a continuous condition, both children keep the parent's Gaussian region.

### Use QAT in a training loop

```python
import torch
from qatfm import QATCoupling
from qatfm.flow_matching import interpolate

x = torch.randn(1024, 8, device="cuda")  # Your training data [N, D]
qat = QATCoupling.fit(x, k=2)  # Omit k to skip PCA

for idx in torch.randperm(len(x), device=x.device).split(64):
    x0 = qat.sample(idx)
    t = torch.rand(len(idx), device=x.device)
    xt, velocity = interpolate(x0, x[idx], t)
```

For more details, see [QAT parameters and examples](docs/qat.md).

## <img src="https://api.iconify.design/iconaut/neural-network-duo.svg?color=%233b82f6" width="30" align="absmiddle" alt=""> Training and evaluation

Before training, [prepare your data](docs/data.md) and select the settings for your dataset from the table below.

| Dataset | Conditioning | `DATASET` | `GPUS` | `STEP` | Checkpoints |
| --- | --- | --- | ---: | ---: | --- |
| CIFAR-10 | None | `cifar10` | 1 | `0100000` | [QAT-FM](https://huggingface.co/JYL559/QAT-FM/resolve/main/qatfm/cifar10-100k.pt) / [I-FM](https://huggingface.co/JYL559/QAT-FM/resolve/main/ifm/cifar10-100k.pt) |
| ImageNet-32 | Class | `imagenet32` | 4 | `0200000` | [QAT-FM](https://huggingface.co/JYL559/QAT-FM/resolve/main/qatfm/imagenet32-200k.pt) / [I-FM](https://huggingface.co/JYL559/QAT-FM/resolve/main/ifm/imagenet32-200k.pt) |
| CelebA-64 | Text | `celeba64` | 4 | `0100000` | [QAT-FM](https://huggingface.co/JYL559/QAT-FM/resolve/main/qatfm/celeba64-100k.pt) / [I-FM](https://huggingface.co/JYL559/QAT-FM/resolve/main/ifm/celeba64-100k.pt) |

```bash
DATASET=cifar10 GPUS=1 STEP=0100000
CFG=configs/$DATASET.yaml

# Build QAT once with CUDA KD-trees
python prepare.py --config "$CFG" --device cuda

# Train the U-Net in runs/$DATASET/qat/<timestamp>/
torchrun --standalone --nproc_per_node="$GPUS" train.py --config "$CFG"

# Generate 50,000 samples from the latest checkpoint at this step
CKPT=$(ls -t runs/"$DATASET"/qat/*/step_"$STEP".pt | head -n 1)
OUT=$(dirname "$CKPT")/euler2
python eval.py --config "$CFG" --checkpoint "$CKPT" --solver euler2 --output "$OUT"

# Compute FID (and CLIP for CelebA-64)
python metrics.py --config "$CFG" --input "$OUT"
```

For training and evaluating QAT-FM with LightningDiT-XL, please see the [ImageNet-256 guide](imagenet256/README.md).

## <img src="https://cdn.jsdelivr.net/npm/@fluentui/svg-icons@1.1.348/icons/book_open_24_color.svg" width="30" align="absmiddle" alt=""> Citation

If you found QAT-FM useful, please cite the following.

```bibtex
@inproceedings{lin2027qatfm,
  title     = {Beyond Straightness: Non-Crossing Flow Matching via Quantile {AlignTree} Coupling},
  author    = {Junyi Lin and Mengyu Li and Jingxuan Hu and Kejun He and Cheng Meng},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=YmLA7r8Hne}
}
```

## <img src="https://cdn.jsdelivr.net/npm/@fluentui/svg-icons@1.1.348/icons/heart_24_color.svg" width="30" align="absmiddle" alt=""> Acknowledgments

This project is built on [TorchCFM](https://github.com/atong01/conditional-flow-matching), [cudaKDTree](https://github.com/ingowald/cudaKDTree), [LightningDiT](https://github.com/hustvl/LightningDiT), and [C2OT](https://github.com/hkchengrex/C2OT). We thank the authors for their contributions.
