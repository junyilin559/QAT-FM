"""CelebA-Dialog overall captions and matched SigLIP-2 scoring."""

import json
from pathlib import Path

import torch


def read_captions(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(records, dict):
        items = records.items()
    else:
        fields = ("image_id", "image", "file_name", "filename", "img", "id")
        items = ((next(row[k] for k in fields if k in row), row) for row in records)
    result = {}
    for name, value in items:
        caption = value.get("overall_caption") if isinstance(value, dict) else value
        if isinstance(caption, str) and caption.strip():
            stem = Path(str(name)).stem
            key = stem.zfill(6) if stem.isdecimal() else stem
            result[key + ".jpg"] = caption
    return result


@torch.inference_mode()
def clip_score(folder, data, checkpoint, device, batch=64):
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint)
    model = AutoModel.from_pretrained(checkpoint).to(device).eval()
    names = json.loads((folder / "conditions.json").read_text())
    captions = read_captions(data / "captions.json")
    scores = []
    for offset in range(0, len(names), batch):
        texts = [captions[name] for name in names[offset : offset + batch]]
        images = []
        for j in range(len(texts)):
            with Image.open(folder / "images" / f"{offset + j:06d}.png") as img:
                images.append(img.convert("RGB"))
        inputs = processor(
            images=images,
            text=texts,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(device)
        out = model(**inputs)
        scores.append(
            torch.cosine_similarity(out.image_embeds.float(), out.text_embeds.float()).cpu()
        )
    return torch.cat(scores).double().mean().item()
