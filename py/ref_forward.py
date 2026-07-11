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

    # (5) vision: pooler/standardize f32 lifts + f64 vision rope (L624-688, L707-783, L2076-2080)
    def pool_pure(self, hidden_states, pixel_position_ids, length):
        input_seq_len = hidden_states.shape[1]
        k = int((input_seq_len // length) ** 0.5)
        if k * k * length != input_seq_len:
            raise ValueError("bad pooling ratio")
        clamped = pixel_position_ids.clamp(min=0)
        max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kernel_idxs = torch.div(clamped, k, rounding_mode="floor")
        kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]
        weights = torch.nn.functional.one_hot(kernel_idxs.long(), length).to(hidden_states.dtype) / (k * k)
        output = weights.transpose(1, 2) @ hidden_states
        mask = torch.logical_not((weights == 0).all(dim=1))
        return output, mask

    def pooler_forward_pure(self, hidden_states, pixel_position_ids, padding_positions,
                            output_length=None):
        hidden_states = hidden_states.masked_fill(padding_positions.unsqueeze(-1), 0.0)
        if hidden_states.shape[1] != output_length:
            hidden_states, padding_positions = pool_pure(self, hidden_states,
                                                         pixel_position_ids, output_length)
        return hidden_states * self.root_hidden_size, padding_positions

    MG.Gemma4VisionPooler.forward = pooler_forward_pure

    def vision_model_forward_pure(self, pixel_values, pixel_position_ids, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast as _Out
        pooling_kernel_size = self.config.pooling_kernel_size
        output_length = pixel_values.shape[-2] // (pooling_kernel_size * pooling_kernel_size)
        padding_positions = (pixel_position_ids == -1).all(dim=-1)
        inputs_embeds = self.patch_embedder(pixel_values, pixel_position_ids, padding_positions)
        output = self.encoder(inputs_embeds=inputs_embeds, attention_mask=~padding_positions,
                              pixel_position_ids=pixel_position_ids, **kwargs)
        hidden_states, pooler_mask = self.pooler(
            hidden_states=output.last_hidden_state, pixel_position_ids=pixel_position_ids,
            padding_positions=padding_positions, output_length=output_length)
        hidden_states = hidden_states[pooler_mask]
        if self.config.standardize:
            hidden_states = (hidden_states - self.std_bias) * self.std_scale
        return _Out(last_hidden_state=hidden_states)

    MG.Gemma4VisionModel.forward = vision_model_forward_pure

    def vision_rope_pure(self, x, position_ids):
        dim = getattr(self.config, "head_dim", None) or \
            self.config.hidden_size // self.config.num_attention_heads
        spatial = dim // 2
        theta = float(self.config.rope_parameters["rope_theta"])
        inv = 1.0 / (theta ** (torch.arange(0, spatial, 2, dtype=torch.float64) / spatial))
        inv = inv[None, :, None].expand(position_ids.shape[0], -1, 1)
        all_cos, all_sin = [], []
        for i in range(2):
            pos = position_ids[:, :, i][:, None, :].to(torch.float64)
            freqs = (inv @ pos).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            all_cos.append(emb.cos() * self.attention_scaling)
            all_sin.append(emb.sin() * self.attention_scaling)
        return (torch.cat(all_cos, dim=-1).to(x.dtype), torch.cat(all_sin, dim=-1).to(x.dtype))

    MG.Gemma4VisionRotaryEmbedding.forward = vision_rope_pure

    # (6) audio: dtype-preserving chunked attention + f64 rel-pos encoding
    def audio_attn_pure(self, hidden_states, position_embeddings, attention_mask=None):
        import torch.nn.functional as F
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, self.num_heads, self.head_dim)
        query_states = self.q_proj(hidden_states).view(hidden_shape)
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape)
        query_states = query_states * self.q_scale * F.softplus(self.per_dim_scale)
        key_states = key_states * self.k_scale
        query_states = self._convert_to_block(query_states)
        key_states = self._extract_block_context(key_states)
        value_states = self._extract_block_context(value_states)
        num_blocks = query_states.shape[1]
        relative_key_states = self.relative_k_proj(position_embeddings)
        relative_key_states = relative_key_states.view(-1, self.num_heads, self.head_dim)
        relative_key_states = relative_key_states.to(dtype=query_states.dtype)
        queries = query_states.permute(0, 3, 1, 2, 4)
        matrix_ac = queries @ key_states.permute(0, 3, 1, 4, 2)
        queries_flat = queries.reshape(batch_size, self.num_heads, -1, self.head_dim)
        matrix_bd = queries_flat @ relative_key_states.permute(1, 2, 0)
        matrix_bd = matrix_bd.reshape(batch_size, self.num_heads, num_blocks, self.config.attention_chunk_size, -1)
        matrix_bd = self._rel_shift(matrix_bd)
        attn_weights = matrix_ac + matrix_bd
        attn_weights = torch.tanh(attn_weights / self.softcap) * self.softcap
        if attention_mask is not None:
            attn_weights = attn_weights.masked_fill(
                attention_mask.logical_not(), self.config.attention_invalid_logits_value)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = attn_weights @ value_states.permute(0, 3, 1, 2, 4)
        attn_output = attn_output.permute(0, 2, 3, 1, 4).reshape(
            batch_size, num_blocks * self.config.attention_chunk_size, -1)
        attn_output = attn_output[:, :seq_length].contiguous()
        attn_output = self.post(attn_output)
        return attn_output, attn_weights

    MG.Gemma4AudioAttention.forward = audio_attn_pure

    def audio_relpos_pure(self, hidden_states):
        import math as _m
        num_timescales = self.hidden_size // 2
        inc = _m.log(10000.0) / max(num_timescales - 1, 1)
        inv = torch.exp(torch.arange(num_timescales, dtype=torch.float64) * -inc)
        position_ids = torch.arange(self.context_size // 2, -1, -1, dtype=torch.float64)[..., None]
        scaled_time = position_ids * inv[None, :]
        pos_embed = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1)
        return pos_embed.unsqueeze(0)[0].to(dtype=hidden_states.dtype)

    MG.Gemma4AudioRelPositionalEncoding.forward = audio_relpos_pure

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
    for name in ("audio_tower", "embed_audio"):
        mod = getattr(model.model, name, None)
        if mod is not None:
            materialize(mod, f"model.{name}.", weights)
            if name == "audio_tower":
                # non-persistent buffers are garbage after to_empty: rebuild the
                # rel-pos encoding (f32 inv_timescales, as at init) and each
                # attention's softcap scalar
                mod.rel_pos_enc = mod.rel_pos_enc.__class__(mod.config)
                for lyr in mod.layers:
                    lyr.self_attn.softcap = torch.tensor(
                        lyr.self_attn.attention_logits_soft_cap, dtype=torch.float64)
    for name in ("vision_tower", "embed_vision"):
        mod = getattr(model.model, name, None)
        if mod is None:
            continue
        if cfg.model_type == "gemma4_unified" and name == "embed_vision":
            # checkpoint names differ (conversion_mapping.py: gemma4_unified renames)
            mod.to_empty(device="cpu")
            sd = {}
            for pname, _ in mod.named_parameters():
                if pname.startswith("multimodal_embedder."):
                    full = "model.embed_vision." + pname.replace("multimodal_embedder.", "")
                else:
                    full = "model.vision_embedder." + pname
                assert weights.has(full), f"checkpoint missing {full}"
                sd[pname] = weights.get(full).to(torch.float64)
            missing, unexpected = mod.load_state_dict(sd, strict=False)
            assert not unexpected
        else:
            materialize(mod, f"model.{name}.", weights)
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
    p.add_argument("--mtp-assistant", default=None,
                   help="assistant repo/dir; runs the MTP draft loop after prefill")
    p.add_argument("--mm-inputs", default=None,
                   help="dir from prepare_image.py; enables the vision path")
    p.add_argument("--audio-inputs", default=None,
                   help="dir with input_features.bin + meta.json; enables audio")
    p.add_argument("--draft", type=int, default=8)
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

    # HF quirk: Gemma4AudioModel does masked_fill(mask.logical_not(), -1e9), which
    # expects a BOOLEAN mask; with attn_implementation="eager" the mask creator
    # returns a float 0/-inf mask and the semantics invert. Pin the audio tower to
    # sdpa-style (boolean) mask creation — its custom attention forward is unchanged.
    at = getattr(model.model, "audio_tower", None)
    if at is not None:
        at.config._attn_implementation = "sdpa"

    lm = model.model.language_model
    es = lm.embed_tokens.embed_scale
    print(f"embed_scale dtype={es.dtype} value={float(es):.17g} "
          f"(exact f64 sqrt={math.sqrt(tc.hidden_size):.17g})", flush=True)
    assert es.dtype == torch.float64
    assert lm.layers[0].self_attn.config._attn_implementation == "eager"
    for _, prm in lm.named_parameters():
        assert prm.dtype == torch.float64 or prm.is_meta, prm.dtype

    input_ids = torch.tensor([ids], dtype=torch.long)
    mtp = a.mtp_assistant is not None
    mm_kwargs = {}
    if a.mm_inputs:
        mmeta = json.load(open(os.path.join(a.mm_inputs, "meta.json")))
        assert mmeta["ids"] == ids, "mm-inputs dir was prepared for different ids"
        n_img = len(mmeta["images"])
        P = mmeta["images"][0]["n_patches"]
        pd = mmeta["images"][0]["patch_dim"]
        pv = np.fromfile(os.path.join(a.mm_inputs, "pixel_values.bin"), dtype=np.float32)
        pp = np.fromfile(os.path.join(a.mm_inputs, "image_position_ids.bin"), dtype=np.int64)
        mm_kwargs = dict(
            pixel_values=torch.tensor(pv.reshape(n_img, P, pd)).to(torch.float64),
            image_position_ids=torch.tensor(pp.reshape(n_img, P, 2)),
            mm_token_type_ids=torch.tensor([mmeta["mm_token_type_ids"]], dtype=torch.long),
        )
    if a.audio_inputs:
        ameta = json.load(open(os.path.join(a.audio_inputs, "meta.json")))
        assert ameta["ids"] == ids, "audio-inputs dir was prepared for different ids"
        cl = ameta["audios"][0]
        af = np.fromfile(os.path.join(a.audio_inputs, "input_features.bin"), dtype=np.float32)
        af = af.reshape(len(ameta["audios"]), cl["frames"], cl["dim"])
        amask = torch.zeros(len(ameta["audios"]), cl["frames"], dtype=torch.bool)
        for i, c2 in enumerate(ameta["audios"]):
            amask[i, :c2["valid_frames"]] = True
        mm_kwargs["input_features"] = torch.tensor(af).to(torch.float64)
        mm_kwargs["input_features_mask"] = amask
        if "mm_token_type_ids" not in mm_kwargs:
            mm_kwargs["mm_token_type_ids"] = torch.tensor([ameta["mm_token_type_ids"]],
                                                          dtype=torch.long)
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False,
                    output_hidden_states=a.dump_hidden or mtp,
                    return_shared_kv_states=mtp, **mm_kwargs)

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

    if mtp:
        # mirror MTPCandidateGenerator.get_candidates (candidate_generator.py ~L1378-1420)
        asnap = resolve_model(a.mtp_assistant)
        acfg = AutoConfig.from_pretrained(asnap, local_files_only=True)
        acfg._attn_implementation = "eager"
        amodel = model_class(acfg).from_pretrained(
            asnap, dtype=torch.float64, attn_implementation="eager", local_files_only=True)
        amodel.eval()
        skv = out.shared_kv_states
        T_ = len(ids)
        skv = {k: (v[0][:, :, :T_, :], v[1][:, :, :T_, :]) for k, v in skv.items()}
        last_hidden = out.hidden_states[-1][:, -1:, :]
        emb_module = model.get_input_embeddings()
        tok = input_ids[:, -1:]
        pos = torch.tensor([[T_ - 1]], dtype=torch.long)
        dl, dt = [], []
        with torch.inference_mode():
            for _ in range(a.draft):
                e = emb_module(tok)
                ie = torch.cat([e, last_hidden], dim=-1)
                aout = amodel(inputs_embeds=ie, attention_mask=None, position_ids=pos,
                              shared_kv_states=skv, use_cache=False)
                tok = aout.logits.argmax(dim=-1)
                last_hidden = aout.last_hidden_state
                dl.append(aout.logits)
                dt.append(int(tok[0, 0]))
        draft_logits = torch.cat(dl, dim=1)[0].to(torch.float64).numpy()
        mdir = os.path.join(a.out, "mtp")
        os.makedirs(mdir, exist_ok=True)
        write_f64(os.path.join(mdir, "logits.bin"), draft_logits)
        write_meta_dir = dict(kind="hf_reference_mtp", assistant=os.path.abspath(asnap),
                              ids=ids, T=a.draft, V=int(draft_logits.shape[-1]),
                              draft_tokens=dt, pure=a.pure, n_hidden=0)
        with open(os.path.join(mdir, "meta.json"), "w") as f:
            json.dump(write_meta_dir, f, indent=1)
        print("mtp drafted tokens:", dt, flush=True)

    top = np.argsort(logits[-1])[::-1][:5]
    print("last-position top5:", [(int(t), round(float(logits[-1, t]), 6)) for t in top])

    write_meta(a.out, dict(
        kind="hf_reference", model=os.path.abspath(snap), ids=ids, T=len(ids),
        V=int(logits.shape[-1]), load=a.load, pure=a.pure, n_hidden=n_hidden,
        torch=torch.__version__,
    ))


if __name__ == "__main__":
    main()
