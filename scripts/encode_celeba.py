"""Prepare filename-keyed DFN5B caption embeddings for train or test."""

import argparse
from pathlib import Path

import torch

from qatfm.captions import read_captions
from qatfm.config import save_atomic


@torch.inference_mode()
def main():
    import open_clip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--model", default="hf-hub:apple/DFN5B-CLIP-ViT-H-14")
    args = parser.parse_args()
    captions = read_captions(args.data / "captions.json")
    partition = "0" if args.split == "train" else "2"
    pairs = (args.data / "list_eval_partition.txt").read_text().splitlines()
    files = sorted(
        name for name, sid in map(str.split, pairs) if sid == partition and name in captions
    )
    if not files:
        raise ValueError("No matching captions. Check filenames and split.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = open_clip.create_model_from_pretrained(args.model)
    model.visual = torch.nn.Identity()  # Only the text encoder is needed.
    model = model.to(device).eval()
    encode = torch.compile(model.encode_text) if device == "cuda" else model.encode_text
    tokenize = open_clip.get_tokenizer("ViT-H-14")
    embeddings = {}
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    for i in range(0, len(files), args.batch_size):
        names = files[i : i + args.batch_size]
        tokens = tokenize([captions[name].strip() for name in names]).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
            features = encode(tokens, normalize=True).float().cpu()
        embeddings.update(zip(names, features, strict=True))
    path = args.data / f"celeba_text_embeddings_{args.split}.pt"
    save_atomic(embeddings, path)
    print(f"Saved {len(files):,} DFN embeddings to {path}")


if __name__ == "__main__":
    main()
