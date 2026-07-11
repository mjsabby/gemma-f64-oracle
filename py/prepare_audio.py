#!/usr/bin/env python
"""Run the canonical HF processor on a (synthetic) waveform + prompt and dump the
oracle's audio input contract: ids.txt, meta.json, input_features.bin (f32)."""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import resolve_model  # noqa: E402


def synthetic_wave(seed, seconds=2.0, sr=16000):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    wave = (0.4 * np.sin(2 * np.pi * 220 * t) +
            0.3 * np.sin(2 * np.pi * 553 * t + 0.7) +
            0.1 * np.sin(2 * np.pi * 1310 * t) +
            0.05 * rng.standard_normal(t.shape))
    return wave.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--prompt", default="Transcribe this audio clip.")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    from transformers import AutoProcessor

    snap = resolve_model(a.model)
    proc = AutoProcessor.from_pretrained(snap, local_files_only=True)
    wave = synthetic_wave(a.seed, a.seconds)

    messages = [{"role": "user", "content": [
        {"type": "audio", "audio": wave},
        {"type": "text", "text": a.prompt},
    ]}]
    enc = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                   return_dict=True, return_tensors="pt")
    print("processor outputs:", {k: tuple(v.shape) if isinstance(v, torch.Tensor) else type(v)
                                 for k, v in enc.items()})
    ids = enc["input_ids"][0].tolist()
    tt_key = "mm_token_type_ids" if "mm_token_type_ids" in enc else "token_type_ids"
    mm_types = enc[tt_key][0].tolist()
    af = enc["input_features"]
    if af.dim() == 2:
        af = af.unsqueeze(0)
    amask = enc.get("input_features_mask")
    valid = [int(amask[i].sum()) if amask is not None else af.shape[1]
             for i in range(af.shape[0])]

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ids.txt"), "w") as f:
        f.write(",".join(map(str, ids)) + "\n")
    af.to(torch.float32).numpy().tofile(os.path.join(a.out, "input_features.bin"))
    meta = dict(model=os.path.abspath(snap), ids=ids, mm_token_type_ids=mm_types,
                audios=[dict(frames=int(af.shape[1]), dim=int(af.shape[2]),
                             valid_frames=valid[i]) for i in range(af.shape[0])])
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f)
    n_audio = sum(1 for t in mm_types if t == 3)
    print(f"wrote {a.out}: T={len(ids)}, frames={af.shape[1]} (valid {valid}), "
          f"dim={af.shape[2]}, audio token positions={n_audio}")


if __name__ == "__main__":
    main()
