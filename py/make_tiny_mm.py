#!/usr/bin/env python
"""Synthetic multimodal inputs for the tiny vision model: a 4x4 patch grid image,
prompt ids with <boi><image x4><eoi>, dumped in the prepare_image.py format."""
import json
import os
import sys

import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "out/tiny_mm"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 99
rng = np.random.default_rng(seed)

P, patch_dim = 16, 3 * 2 * 2
pixels = rng.random((P, patch_dim), dtype=np.float32)
pos = np.stack(np.meshgrid(np.arange(4), np.arange(4), indexing="xy"), axis=-1)
pos = pos.reshape(P, 2).astype(np.int64)  # (x, y) per patch, row-major

# ids: bos, 6 text, boi, image x4 (16 patches pooled 2x2 -> 4 soft tokens), eoi, 8 text
ids = [2, 17, 301, 42, 499 - 400, 7, 123] + [499] + [500] * 4 + [498] + \
      [86, 240, 11, 375, 63, 290, 158, 33]
mm_types = [1 if t == 500 else 0 for t in ids]

os.makedirs(out, exist_ok=True)
pixels.tofile(os.path.join(out, "pixel_values.bin"))
pos.tofile(os.path.join(out, "image_position_ids.bin"))
with open(os.path.join(out, "ids.txt"), "w") as f:
    f.write(",".join(map(str, ids)) + "\n")
json.dump(dict(ids=ids, mm_token_type_ids=mm_types,
               images=[dict(n_patches=P, patch_dim=patch_dim)]),
          open(os.path.join(out, "meta.json"), "w"))
print(f"wrote {out}: T={len(ids)}, {P} patches, 4 image slots")
