# Data preparation

Run all commands from the repository root. Use `--data` to override the dataset directory.

## CIFAR-10

Extract the [CIFAR-10 Python version](https://www.cs.toronto.edu/~kriz/cifar.html) under `data/cifar10/`.

```text
data/cifar10/cifar-10-batches-py/
├── batches.meta
├── data_batch_1
├── ...
├── data_batch_5
└── test_batch
```

## ImageNet-32

Extract the ten [downsampled ImageNet](https://www.image-net.org/download) training batches at 32 × 32 into `data/imagenet32/`. The loader converts one-based labels to zero-based class IDs.

```text
data/imagenet32/
├── train_data_batch_1
├── ...
└── train_data_batch_10
```

For images already organized by class, use `data/imagenet32/train/<class_id>/*.JPEG`.

## CelebA-64

Use the aligned images and official partition file from [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and the `overall_caption` field from [CelebA-Dialog](https://mmlab.ie.cuhk.edu.hk/projects/CelebA/CelebA_Dialog.html).

```text
data/celeba64/
├── img_align_celeba/
│   ├── 000001.jpg
│   └── ...
├── list_eval_partition.txt
└── captions.json
```

Encode the training captions with [DFN5B](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14). The script saves `celeba_text_embeddings_train.pt` alongside `captions.json`.

```bash
python -m scripts.encode_celeba --data data/celeba64 --split train
```

For held-out captions, repeat with `--split test` and pass `--split test` to `eval.py`. Use `--source conditional` for QAT sampling conditioned on the caption.

## ImageNet-256

Extract the ImageNet-1K training images into one directory per class.

```text
data/imagenet/train/
├── n01440764/
│   ├── n01440764_18.JPEG
│   └── ...
├── n01443537/
│   └── ...
└── ...
```

See the [ImageNet-256 guide](../imagenet256/README.md) for VA-VAE encoding and QAT construction.
