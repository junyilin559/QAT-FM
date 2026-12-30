# QAT-FM on ImageNet-256

## Setup

After [Quick start](../README.md), run this from the repository root in your training shell.

```bash
source imagenet256/setup.sh
```

## Data preparation

Organize the [ImageNet-1K training images](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php) by class and place the [VA-VAE f16d32 weights](https://huggingface.co/hustvl/vavae-imagenet256-f16d32-dinov2/blob/main/vavae-imagenet256-f16d32-dinov2.pt) in `checkpoints/`.

```text
QAT-FM/
├── data/imagenet/train/
│   ├── n01440764/
│   │   ├── n01440764_18.JPEG
│   │   └── ...
│   ├── n01443537/
│   │   └── ...
│   └── ...
└── checkpoints/
    └── vavae-imagenet256-f16d32-dinov2.pt
```

Encode each 256 × 256 center crop and its horizontal flip.

```bash
python -m imagenet256.encode --images data/imagenet/train --output data/imagenet256
```

Each shard contains latents and class labels. `latents_stats.pt` stores the per-channel mean and standard deviation.

```text
data/imagenet256/
├── shard_000001024.safetensors
├── shard_000002048.safetensors
├── ...
└── latents_stats.pt
```

## Build QAT

```bash
python -m imagenet256.prepare --data data/imagenet256 --device cuda --tree-backend cuda
```

`prepare.py` projects the normalized latents onto 256 shared PCA components, then builds one CUDA KD-tree per class. Training reuses `runs/imagenet256/coupling.pt`.

## Training

We train LightningDiT-XL for 80,000 steps on 8 GPUs with a global batch size of 1,024.

```bash
torchrun --standalone --nproc_per_node=8 -m imagenet256.train
```

## Sampling

**Checkpoints**  [QAT-FM](https://huggingface.co/JYL559/QAT-FM/resolve/main/qatfm/imagenet256-80k.pt) / [I-FM](https://huggingface.co/JYL559/QAT-FM/resolve/main/ifm/imagenet256-80k.pt)

```bash
# Sample from the latest 80k checkpoint
CKPT=$(ls -t runs/imagenet256/qat/*/step_0080000.pt | head -n 1)
OUT=$(dirname "$CKPT")/euler250.npz
torchrun --standalone --nproc_per_node=8 -m imagenet256.sample --checkpoint "$CKPT" \
  --grid-points 250 --output "$OUT"
```

The EMA model generates 50,000 images. Set `--grid-points` to 10, 50 or 250, including both endpoints.

## FID

For the [OpenAI ADM evaluator](https://github.com/openai/guided-diffusion/tree/main/evaluations), save the [reference batch](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz) as `data/VIRTUAL_imagenet256_labeled.npz`.

<details>
<summary>Install the FID evaluator (Python 3.10)</summary>

```bash
git clone https://github.com/openai/guided-diffusion.git third_party/guided-diffusion
python -m venv .venv-fid
.venv-fid/bin/python -m pip install tensorflow-cpu==2.15.1 scipy==1.13.1 requests tqdm
```

</details>

```bash
PYTHONPATH="$PWD/third_party/guided-diffusion/evaluations" \
  .venv-fid/bin/python imagenet256/fid.py --samples "$OUT"
```

The FID score is saved as `euler250.json` in the same run directory.
