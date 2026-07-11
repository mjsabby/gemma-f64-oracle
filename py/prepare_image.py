#!/usr/bin/env python
"""Run the canonical HF processor on an image + prompt and dump the oracle's
multimodal input contract: ids.txt, meta.json (mm_token_type_ids, per-image
patch counts), pixel_values.bin (f32), image_position_ids.bin (i64)."""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import resolve_model  # noqa: E402


def synthetic_image(seed, size=256):
    from PIL import Image

    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, size)
    grad = np.outer(x, 1 - x)
    img = np.stack([
        255 * grad,
        255 * np.abs(np.sin(6.28 * grad + rng.uniform(0, 1))),
        rng.integers(0, 255, (size, size)).astype(np.float64) * 0.3 + 120 * grad,
    ], axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--image", default=None, help="path; default = seeded synthetic image")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--prompt", default="Describe this image in one sentence.")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    from transformers import AutoProcessor
    from PIL import Image

    snap = resolve_model(a.model)
    proc = AutoProcessor.from_pretrained(snap, local_files_only=True)
    img = Image.open(a.image).convert("RGB") if a.image else synthetic_image(a.seed)

    messages = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": a.prompt},
    ]}]
    enc = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                   return_dict=True, return_tensors="pt")
    print("processor outputs:", {k: tuple(v.shape) if isinstance(v, torch.Tensor) else type(v)
                                 for k, v in enc.items()})

    ids = enc["input_ids"][0].tolist()
    tt_key = "mm_token_type_ids" if "mm_token_type_ids" in enc else "token_type_ids"
    mm_types = enc[tt_key][0].tolist()
    pv = enc["pixel_values"]          # (num_images, patches, patch_dim)
    pp = enc["image_position_ids"]    # (num_images, patches, 2)
    if pv.dim() == 2:
        pv, pp = pv.unsqueeze(0), pp.unsqueeze(0)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ids.txt"), "w") as f:
        f.write(",".join(map(str, ids)) + "\n")
    pv.to(torch.float32).numpy().tofile(os.path.join(a.out, "pixel_values.bin"))
    pp.to(torch.int64).numpy().tofile(os.path.join(a.out, "image_position_ids.bin"))
    meta = dict(
        model=os.path.abspath(snap), ids=ids, mm_token_type_ids=mm_types,
        images=[dict(n_patches=int(pv.shape[1]), patch_dim=int(pv.shape[2]))
                for _ in range(pv.shape[0])],
    )
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f)
    n_img_tokens = sum(1 for t in mm_types if t in (1, 2))
    print(f"wrote {a.out}: T={len(ids)}, images={pv.shape[0]}, patches={pv.shape[1]}, "
          f"patch_dim={pv.shape[2]}, image token positions={n_img_tokens}")


if __name__ == "__main__":
    main()
