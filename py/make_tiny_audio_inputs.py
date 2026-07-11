#!/usr/bin/env python
"""Synthetic audio inputs for the tiny conformer: 20 mel frames (18 valid),
prompt ids with 5 audio soft-token slots, dumped in the oracle contract."""
import json
import os
import sys

import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else "out/tiny_audio_in"
rng = np.random.default_rng(1717)
F, MEL, VALID = 20, 8, 18
feats = rng.standard_normal((F, MEL)).astype(np.float32) * 0.5
feats[VALID:] = 0.0
# 18 valid frames -> ceil(18/2)=9 -> ceil(9/2)=5 soft tokens
ids = [2, 17, 301, 42] + [496] * 5 + [86, 240, 11, 375, 63, 290]
mm_types = [3 if t == 496 else 0 for t in ids]
os.makedirs(out, exist_ok=True)
feats.tofile(os.path.join(out, "input_features.bin"))
with open(os.path.join(out, "ids.txt"), "w") as f:
    f.write(",".join(map(str, ids)) + "\n")
json.dump(dict(ids=ids, mm_token_type_ids=mm_types,
               audios=[dict(frames=F, dim=MEL, valid_frames=VALID)]),
          open(os.path.join(out, "meta.json"), "w"))
print(f"wrote {out}: T={len(ids)}, {F} frames ({VALID} valid) -> 5 audio slots")
