#!/usr/bin/env python
"""Measure MTP assisted-decoding acceptance rate and throughput (bf16, greedy).

Acceptance is instrumented via AssistedCandidateGenerator.update_candidate_strategy
(called once per round with n_matches); tokens emitted per round = n_matches + 1.
Throughput compares greedy generate() with and without assistant_model on this CPU.
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import resolve_model  # noqa: E402

import transformers  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402
from transformers.generation import candidate_generator as CG  # noqa: E402


def load(repo):
    snap = resolve_model(repo)
    cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
    cls = getattr(transformers, cfg.architectures[0])
    model = cls.from_pretrained(snap, dtype=torch.bfloat16, local_files_only=True)
    model.eval()
    return snap, model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True)
    p.add_argument("--assistant", required=True)
    p.add_argument("--prompt", action="append", default=None,
                   help="repeatable; defaults to three diverse prompts")
    p.add_argument("--new-tokens", type=int, default=48)
    p.add_argument("--set-k", type=int, default=None,
                   help="override assistant num_assistant_tokens")
    a = p.parse_args()
    if not a.prompt:
        a.prompt = [
            "Explain, step by step, why the sky appears blue during the day and red at sunset.",
            "Write a short story about a lighthouse keeper who finds a message in a bottle.",
            "Summarize the causes of the French Revolution in three paragraphs.",
        ]

    rounds = []  # (drafted, n_matches)
    orig_update = CG.AssistedCandidateGenerator.update_candidate_strategy
    orig_get = CG.SinglePositionMultiTokenCandidateGenerator.get_candidates
    state = {"drafted": 0}

    def wrap_get(self, input_ids, *args, **kw):
        out_ids, out_logits = orig_get(self, input_ids, *args, **kw)
        state["drafted"] = int(out_ids.shape[1] - input_ids.shape[1])
        return out_ids, out_logits

    def wrap_update(self, input_ids, scores, num_matches):
        if state["drafted"] > 0:
            rounds.append((state["drafted"], int(num_matches)))
        return orig_update(self, input_ids, scores, num_matches)

    CG.SinglePositionMultiTokenCandidateGenerator.get_candidates = wrap_get
    CG.AssistedCandidateGenerator.update_candidate_strategy = wrap_update

    bsnap, backbone = load(a.backbone)
    asnap, assistant = load(a.assistant)
    if a.set_k is not None:
        assistant.generation_config.num_assistant_tokens = a.set_k
    tok = AutoTokenizer.from_pretrained(bsnap, local_files_only=True)

    t_base = t_ass = 0.0
    n_base = n_ass = 0
    outputs_equal = True
    warm = False
    for prompt in a.prompt:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       add_generation_prompt=True, tokenize=False)
        ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], dtype=torch.long)
        common = dict(do_sample=False, max_new_tokens=a.new_tokens,
                      pad_token_id=tok.pad_token_id or 0)
        if not warm:
            with torch.inference_mode():
                backbone.generate(ids, max_new_tokens=2, do_sample=False,
                                  pad_token_id=common["pad_token_id"])
            warm = True
        t0 = time.perf_counter()
        with torch.inference_mode():
            base_out = backbone.generate(ids, **common)
        t_base += time.perf_counter() - t0
        n_base += base_out.shape[1] - ids.shape[1]
        t0 = time.perf_counter()
        with torch.inference_mode():
            ass_out = backbone.generate(ids, assistant_model=assistant, **common)
        t_ass += time.perf_counter() - t0
        n_ass += ass_out.shape[1] - ids.shape[1]
        n = min(base_out.shape[1], ass_out.shape[1])
        outputs_equal = outputs_equal and bool(torch.equal(base_out[0, :n], ass_out[0, :n]))

    drafted = sum(d for d, _ in rounds)
    matched = sum(m for _, m in rounds)
    # per-step acceptance: rounds ending in a rejection (m < drafted) are trials
    rejections = sum(1 for d, m in rounds if m < d)
    res = dict(
        backbone=a.backbone, assistant=a.assistant, k=a.set_k, prompts=len(a.prompt),
        rounds=len(rounds), drafted=drafted, matched=matched,
        accept_rate=matched / drafted if drafted else None,
        per_step_accept=matched / max(1, matched + rejections),
        mean_accepted_per_round=matched / len(rounds) if rounds else None,
        tokens_per_backbone_call=(matched + len(rounds)) / len(rounds) if rounds else None,
        per_round=[[d, m] for d, m in rounds],
        baseline_tok_s=n_base / t_base, assisted_tok_s=n_ass / t_ass,
        speedup=(n_ass / t_ass) / (n_base / t_base),
        n_base=n_base, n_ass=n_ass, greedy_outputs_equal=outputs_equal,
    )
    print("RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
