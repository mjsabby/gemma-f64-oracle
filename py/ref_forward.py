#!/usr/bin/env python
"""HF-transformers float64 reference forward for Gemma4 (text path).

Modes:
  --load full      : from_pretrained in f64 (tiny models; 31B would need 248 GB).
  --load streamed  : model skeleton on meta, HF's own modules executed with weights
                     materialized layer-by-layer in f64 (peak RAM ~ embed + 1 layer).

  --pure           : lift HF's three hard-coded f32 casts to f64 (RMSNorm internals,
                     RoPE tables/trig, eager softmax). Precision-only patch; formulas,
                     order of operations and everything else stay HF's own code.

Dumps logits.bin (f64 [T,V]) + meta.json (+ hidden_XX.bin per decoder layer with
--dump-hidden) into --out DIR.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_ids, resolve_model, write_f64, write_meta  # noqa: E402

import transformers  # noqa: E402
from transformers import AutoConfig, Gemma4ForConditionalGeneration  # noqa: E402
from transformers.models.gemma4 import modeling_gemma4 as MG  # noqa: E402
from transformers.models.gemma4_unified import modeling_gemma4_unified as MGU  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402


def model_class(cfg):
    arch = getattr(cfg, "architectures", None)
    if arch:
        return getattr(transformers, arch[0])
    return Gemma4ForConditionalGeneration


# ---------------------------------------------------------------- pure-f64 patch

def pure_inv_freq(text_config, layer_type):
    """inv_freq recomputed in f64 — exact same formulas as
    Gemma4TextRotaryEmbedding.compute_default_rope_parameters /
    modeling_rope_utils._compute_proportional_rope_parameters."""
    rp = text_config.rope_parameters[layer_type]
    theta = float(rp["rope_theta"])
    if rp["rope_type"] == "default":
        dim = text_config.head_dim
        return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    if rp["rope_type"] == "proportional":
        dim = text_config.global_head_dim  # head_dim_key="global_head_dim" for full_attention
        prop = float(rp.get("partial_rotary_factor", 1.0))
        factor = float(rp.get("factor", 1.0))
        rope_angles = int(prop * dim // 2)
        inv = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float64) / dim))
        nope = dim // 2 - rope_angles
        if nope > 0:
            inv = torch.cat([inv, torch.zeros(nope, dtype=torch.float64)])
        return inv / factor
    raise ValueError(f"unsupported rope_type {rp['rope_type']}")


def apply_pure_f64_patches(text_config):
    # (1) RMSNorm without the .float()/.type_as() round-trip (L197-215)
    def rms_forward(self, hidden_states):
        mean_squared = hidden_states.pow(2).mean(-1, keepdim=True) + self.eps
        out = hidden_states * torch.pow(mean_squared, -0.5)
        if self.with_scale:
            out = out * self.weight
        return out

    MG.Gemma4RMSNorm.forward = rms_forward
    MGU.Gemma4UnifiedRMSNorm.forward = rms_forward

    # (4) MoE router without the forced-f32 softmax (L1352-1373)
    def router_pure(self, hidden_states):
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size
        expert_scores = self.proj(hidden_states)
        router_probabilities = torch.nn.functional.softmax(expert_scores, dim=-1)
        top_k_weights, top_k_index = torch.topk(
            router_probabilities, k=self.config.top_k_experts, dim=-1
        )
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
        return router_probabilities, top_k_weights, top_k_index

    MG.Gemma4TextRouter.forward = router_pure

    # (2) rope in f64: f64 inv_freq (recomputed from formulas) + f64 trig (L1164-1180)
    f64_inv_freq = {lt: pure_inv_freq(text_config, lt) for lt in set(text_config.layer_types)}

    def rope_forward(self, x, position_ids, layer_type=None):
        inv_freq = f64_inv_freq[layer_type].to(x.device)
        attention_scaling = getattr(self, f"{layer_type}_attention_scaling")
        inv_freq_expanded = inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].to(torch.float64)
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * attention_scaling
        sin = emb.sin() * attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    MG.Gemma4TextRotaryEmbedding.forward = rope_forward
    MGU.Gemma4UnifiedTextRotaryEmbedding.forward = rope_forward

    # (3) eager attention with dtype-preserving softmax (L827-858, softmax at L854)
    def eager_pure(module, query, key, value, attention_mask, dropout=0.0,
                   scaling=None, softcap=None, **kwargs):
        if scaling is None:
            scaling = module.head_dim ** -0.5
        key_states = MG.repeat_kv(key, module.num_key_value_groups)
        value_states = MG.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if softcap is not None:
            attn_weights = torch.tanh(attn_weights / softcap) * softcap
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights

    MG.eager_attention_forward = eager_pure
    MGU.eager_attention_forward = eager_pure
    try:
        if "eager" in ALL_ATTENTION_FUNCTIONS:
            try:
                ALL_ATTENTION_FUNCTIONS.register("eager", eager_pure)
            except Exception:
                ALL_ATTENTION_FUNCTIONS["eager"] = eager_pure
    except TypeError:
        pass
    resolved = ALL_ATTENTION_FUNCTIONS.get_interface("eager", MG.eager_attention_forward)
    assert resolved is eager_pure, "failed to route eager attention to the pure-f64 version"


# ---------------------------------------------------------------- streamed loader

class StreamedWeights:
    def __init__(self, snap):
        from safetensors import safe_open

        index_path = os.path.join(snap, "model.safetensors.index.json")
        self.handles = {}
        self.where = {}
        if os.path.exists(index_path):
            wm = json.load(open(index_path))["weight_map"]
            for name, fname in wm.items():
                self.where[name] = fname
            files = sorted(set(wm.values()))
        else:
            files = ["model.safetensors"]
        for fname in files:
            self.handles[fname] = safe_open(os.path.join(snap, fname), framework="pt", device="cpu")
            if not self.where:
                for name in self.handles[fname].keys():
                    self.where[name] = fname
        if not os.path.exists(index_path):
            # single-file: build the map now
            for fname, h in self.handles.items():
                for name in h.keys():
                    self.where[name] = fname

    def has(self, name):
        return name in self.where

    def get(self, name):
        return self.handles[self.where[name]].get_tensor(name)


def materialize(module, prefix, weights, dtype=torch.float64):
    module.to_empty(device="cpu")
    sd = {}
    for name, _ in module.named_parameters():
        full = prefix + name
        assert weights.has(full), f"checkpoint missing parameter {full}"
        sd[name] = weights.get(full).to(dtype)
    for name, _ in module.named_buffers():
        full = prefix + name
        if weights.has(full):
            sd[name] = weights.get(full).to(dtype)
    missing, unexpected = module.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected keys {unexpected}"
    param_names = {n for n, _ in module.named_parameters()}
    for m in missing:
        assert m not in param_names, f"parameter {m} not materialized"


def build_streamed(snap, cfg, dump_hidden):
    weights = StreamedWeights(snap)

    torch.set_default_dtype(torch.float64)
    with torch.device("meta"):
        model = model_class(cfg)(cfg)
    # config.json may carry dtype=bfloat16, which from_config honors even on meta;
    # force the whole skeleton to f64 so to_empty + load keep full precision
    model = model.to(torch.float64)
    model.eval()

    lm = model.model.language_model

    # non-persistent buffers were created on meta: rebuild on cpu.
    # rotary_emb: fresh module gives exactly the init-time (f32) inv_freq buffers.
    lm.rotary_emb = lm.rotary_emb.__class__(cfg.text_config)
    # embed_scale: recreated in f64, matching what from_pretrained(dtype=f64) produces.
    scale = torch.tensor(cfg.text_config.hidden_size ** 0.5, dtype=torch.float64)

    materialize(lm.embed_tokens, "model.language_model.embed_tokens.", weights)
    lm.embed_tokens.embed_scale = scale
    materialize(lm.norm, "model.language_model.norm.", weights)
    for name in ("embed_tokens_per_layer", "per_layer_model_projection",
                 "per_layer_projection_norm"):
        mod = getattr(lm, name, None)
        if mod is not None:
            materialize(mod, f"model.language_model.{name}.", weights)
            if hasattr(mod, "embed_scale"):  # non-persistent buffer, meta after init
                mod.embed_scale = torch.tensor(
                    cfg.get_text_config().hidden_size_per_layer_input ** 0.5,
                    dtype=torch.float64)
    model.lm_head.weight = lm.embed_tokens.weight  # re-tie after materialization

    for i, layer in enumerate(lm.layers):
        prefix = f"model.language_model.layers.{i}."

        def pre_hook(module, args, kwargs, prefix=prefix):
            materialize(module, prefix, weights)
            return None

        def post_hook(module, args, kwargs, output, i=i):
            module.to("meta")
            return None

        layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
        layer.register_forward_hook(post_hook, with_kwargs=True)

    return model


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="snapshot dir or repo id (local HF cache)")
    p.add_argument("--ids", required=True, help="comma/space separated token ids, or a file")
    p.add_argument("--out", required=True)
    p.add_argument("--load", choices=["full", "streamed"], default="full")
    p.add_argument("--pure", action="store_true", help="lift HF's f32 casts to f64")
    p.add_argument("--dump-hidden", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()

    if a.threads:
        torch.set_num_threads(a.threads)

    snap = resolve_model(a.model)
    ids = parse_ids(a.ids)
    os.makedirs(a.out, exist_ok=True)

    cfg = AutoConfig.from_pretrained(snap, local_files_only=True)
    tc = cfg.get_text_config()
    # refuse configs using features outside the verified oracle contract
    assert tc.use_bidirectional_attention != "all", "non-causal text attention not supported"
    cfg._attn_implementation = "eager"
    tc._attn_implementation = "eager"
    # force the reference eager experts path (grouped_mm backends reject f64)
    cfg._experts_implementation = "eager"
    tc._experts_implementation = "eager"

    if a.pure:
        apply_pure_f64_patches(tc)

    if a.load == "full":
        model = model_class(cfg).from_pretrained(
            snap, dtype=torch.float64, attn_implementation="eager",
            experts_implementation="eager", local_files_only=True
        )
        model.eval()
    else:
        model = build_streamed(snap, cfg, a.dump_hidden)

    lm = model.model.language_model
    es = lm.embed_tokens.embed_scale
    print(f"embed_scale dtype={es.dtype} value={float(es):.17g} "
          f"(exact f64 sqrt={math.sqrt(tc.hidden_size):.17g})", flush=True)
    assert es.dtype == torch.float64
    assert lm.layers[0].self_attn.config._attn_implementation == "eager"
    for _, prm in lm.named_parameters():
        assert prm.dtype == torch.float64 or prm.is_meta, prm.dtype

    input_ids = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False, output_hidden_states=a.dump_hidden)

    logits = out.logits[0].to(torch.float64).numpy()
    shape = write_f64(os.path.join(a.out, "logits.bin"), logits)
    print(f"logits shape {shape}", flush=True)

    n_hidden = 0
    if a.dump_hidden:
        hs = out.hidden_states
        n_hidden = len(hs)
        print(f"captured {n_hidden} hidden-state tensors, each {list(hs[0].shape)}", flush=True)
        for i, h in enumerate(hs):
            write_f64(os.path.join(a.out, f"hidden_{i:02d}.bin"), h[0].to(torch.float64).numpy())

    top = np.argsort(logits[-1])[::-1][:5]
    print("last-position top5:", [(int(t), round(float(logits[-1, t]), 6)) for t in top])

    write_meta(a.out, dict(
        kind="hf_reference", model=os.path.abspath(snap), ids=ids, T=len(ids),
        V=int(logits.shape[-1]), load=a.load, pure=a.pure, n_hidden=n_hidden,
        torch=torch.__version__,
    ))


if __name__ == "__main__":
    main()
